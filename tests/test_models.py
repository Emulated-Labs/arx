"""Task model repositories: parsing [[models]], choosing files, finding what a box still lacks,
checking its disk, and giving a run's containers and its grading containers the repositories
their task declares, and nothing else of the cache every task shares."""

import importlib
import io
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import modal
import pytest

from arx import judges, models
from arx.box import LocalBox, check_free_space
from arx.compose import RunPlan, compose_project
from arx.judge import docker_grader
from arx.judges import modal_app_name
from arx.settings import Settings
from arx.task import ModelRepo, load_task
from tests.test_task_and_compose import FIXTURE, make_plan

MODELS_TABLE = """
[[models]]
repo = "Qwen/Qwen3-4B"
revision = "1cfa9a7208912126459214e8b04321603b3df60c"

[[models]]
repo = "mwhanna/qwen3-4b-transcoders"
include = ["config.yaml", "layer_*.safetensors"]
"""

ONE_MODEL_TABLE = """
[[models]]
repo = "Qwen/Qwen3-4B-Base"
revision = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
"""

BOX_CACHE = "/srv/arx/models/hf"

REPO_LISTING = {
    "siblings": [
        {"rfilename": "config.yaml", "size": 127},
        {"rfilename": "layer_0.safetensors", "size": 1_000_000_000},
        {"rfilename": "layer_1.safetensors", "size": 1_000_000_000},
        {"rfilename": "features/layer_0.bin", "size": 5_000_000_000},
    ]
}


def task_with_models(tmp_path: Path, table: str = MODELS_TABLE) -> Path:
    directory = tmp_path / "task"
    shutil.copytree(FIXTURE, directory)
    config = directory / "task.toml"
    config.write_text(config.read_text() + table)
    return directory


def plan_with_models(tmp_path: Path, table: str = MODELS_TABLE) -> RunPlan:
    """A box run of the fixture task with these [[models]], on a box whose cache is BOX_CACHE."""
    task = load_task(task_with_models(tmp_path, table))
    return replace(make_plan(), task=task, models_dir=BOX_CACHE)


def mount_of(folder: str) -> str:
    """Docker's mount of one repository's folder of the box's cache, at its place in a container."""
    return f"{BOX_CACHE}/hub/{folder}:/arx/models/hf/hub/{folder}:ro"


def models_mounts(volumes: list[str]) -> list[str]:
    """The mounts that come from the box's model cache or land under /arx/models."""
    return [volume for volume in volumes if "/arx/models" in volume]


def deploy_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: str) -> dict[str, str]:
    """The settings ensure_modal_judge deploys a Modal copy of the fixture task with, its
    [[models]] being `table`. Modal is never called, and the models count as fetched."""
    monkeypatch.setenv("ARX_HOME", str(tmp_path / "arx-home"))
    task_dir = task_with_models(tmp_path, table)
    config = task_dir / "task.toml"
    config.write_text(config.read_text().replace('location = "box"', 'location = "modal"'))
    deployed: list[dict[str, str]] = []

    def fake_modal(settings: Settings, *args: str, extra_env: dict[str, str] | None = None) -> str:
        if args[0] == "deploy":
            deployed.append(extra_env or {})
        return "[]"

    monkeypatch.setattr(judges, "_modal", fake_modal)
    monkeypatch.setattr(judges, "_web_url", lambda app_name, settings: "https://judge")
    monkeypatch.setattr(judges, "ensure_modal_models", lambda task, settings: None)
    judges.ensure_modal_judge(load_task(task_dir), Settings())
    return deployed[0]


def import_modal_app(
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, str],
) -> tuple[ModuleType, list[tuple[bool | None, str | None]]]:
    """The judge's Modal module as a deploy with `settings` imports it, and what it asked of
    Modal for each volume it mounts with options: (read_only, sub_path), in the order asked."""
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    asked: list[tuple[bool | None, str | None]] = []
    with_mount_options = modal.Volume.with_mount_options

    def recorded(
        volume: modal.Volume,
        *,
        read_only: bool | None = None,
        sub_path: str | None = None,
    ) -> modal.Volume:
        asked.append((read_only, sub_path))
        return with_mount_options(volume, read_only=read_only, sub_path=sub_path)

    monkeypatch.setattr(modal.Volume, "with_mount_options", recorded)
    monkeypatch.delitem(sys.modules, "arx.judge.modal_app", raising=False)
    modal_app = importlib.import_module("arx.judge.modal_app")

    # The module keeps the settings it was imported with, so the next test imports its own.
    sys.modules.pop("arx.judge.modal_app")
    return modal_app, asked


def fake_hub(monkeypatch: pytest.MonkeyPatch, listing: dict) -> list[str]:
    """Answer Hugging Face API requests with `listing`; returns the URLs asked for. This machine's
    token is kept out, so no check of it (whoami) is asked first on a machine that has one."""
    monkeypatch.setattr(models, "hf_token", lambda: None)
    asked: list[str] = []

    def urlopen(request: object, timeout: float = 0) -> io.BytesIO:
        asked.append(request.full_url)
        return io.BytesIO(json.dumps(listing).encode())

    monkeypatch.setattr(models.urllib.request, "urlopen", urlopen)
    return asked


def test_models_table_is_read_with_revision_and_include(tmp_path: Path) -> None:
    task = load_task(task_with_models(tmp_path))

    assert task.models == (
        ModelRepo("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
        ModelRepo("mwhanna/qwen3-4b-transcoders", None, ("config.yaml", "layer_*.safetensors")),
    )
    assert load_task(FIXTURE).models == ()


def test_a_models_entry_without_org_and_name_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="org/name"):
        load_task(task_with_models(tmp_path, '\n[[models]]\nrepo = "gpt2"\n'))


def test_include_patterns_select_files_like_huggingface_hub() -> None:
    assert models.matches("layer_3.safetensors", ("layer_*.safetensors",))
    assert not models.matches("features/layer_3.bin", ("layer_*.safetensors",))
    assert models.matches("features/layer_3.bin", ("features/",))
    assert models.matches("anything.bin", ())


def test_markers_tell_revisions_and_file_selections_apart() -> None:
    whole = ModelRepo("org/name")
    pinned = ModelRepo("org/name", "abc")
    some_files = ModelRepo("org/name", "abc", ("*.json",))

    names = {models.marker_name(repo) for repo in (whole, pinned, some_files)}

    assert len(names) == 3
    assert models.marker_name(pinned).startswith("org--name@abc-")


def test_a_token_the_hub_refuses_is_left_out_of_a_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    """An expired token fails every request it is sent with, a public repository's included, so a
    fetch goes without it. A token the hub accepts, or could not be asked about, is kept."""
    answers = {"hf_expired": 401, "hf_good": 200, "hf_hub_is_down": 503}
    asked: list[str] = []

    def urlopen(request: object, timeout: float = 0) -> io.BytesIO:
        token = request.get_header("Authorization").removeprefix("Bearer ")
        asked.append(token)
        if answers[token] != 200:
            raise models.urllib.error.HTTPError(request.full_url, answers[token], "", None, None)
        return io.BytesIO(b"{}")

    monkeypatch.setattr(models.urllib.request, "urlopen", urlopen)
    models.hub_refuses.cache_clear()

    monkeypatch.setenv("HF_TOKEN", "hf_expired")
    assert models.fetch_token() is None
    assert models.fetch_token() is None
    monkeypatch.setenv("HF_TOKEN", "hf_good")
    assert models.fetch_token() == "hf_good"
    monkeypatch.setenv("HF_TOKEN", "hf_hub_is_down")
    assert models.fetch_token() == "hf_hub_is_down"

    # Each token is asked about once.
    assert asked == ["hf_expired", "hf_good", "hf_hub_is_down"]
    models.hub_refuses.cache_clear()


def test_repo_files_keep_only_included_files_and_size_the_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = fake_hub(monkeypatch, REPO_LISTING)
    repo = ModelRepo("mwhanna/qwen3-4b-transcoders", "94d1", ("config.yaml", "layer_*.safetensors"))

    files = models.repo_files(repo)

    assert [file.path for file in files] == [
        "config.yaml",
        "layer_0.safetensors",
        "layer_1.safetensors",
    ]
    assert asked[0].endswith("/mwhanna/qwen3-4b-transcoders/revision/94d1?blobs=true")

    plain = load_task(FIXTURE)
    no_storage = replace(plain.environment, storage_mb=None)
    task = replace(plain, models=(repo,), environment=no_storage)
    assert models.disk_needed_gb(task) == 3 + models.IMAGES_GB + models.MARGIN_GB
    roomy = replace(task, environment=replace(task.environment, storage_mb=300_000))
    assert models.disk_needed_gb(roomy) == 3 + models.IMAGES_GB + 300
    bare = replace(plain, environment=replace(plain.environment, storage_mb=None))
    assert models.disk_needed_gb(bare) == 0


def test_a_box_fetches_only_what_it_lacks_and_counts_partial_downloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARX_HOME", str(tmp_path / "home"))
    fake_hub(monkeypatch, REPO_LISTING)
    box = LocalBox()
    fetched = ModelRepo("org/fetched")
    partial = ModelRepo("org/partial", include=("layer_0.safetensors",))
    task = replace(load_task(FIXTURE), models=(fetched, partial))

    markers = Path(models.box_models_root(box)) / "fetched"
    markers.mkdir(parents=True)
    (markers / f"{models.marker_name(fetched)}.json").write_text("{}")
    blobs = Path(models.box_home(box)) / "hub" / "models--org--partial" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "part.incomplete").write_bytes(b"x" * 400_000)

    missing = models.missing_on_box(box, task)
    still_needed = models.bytes_to_fetch(box, missing)

    assert missing == [partial]
    assert 1_000_000_000 - 500_000 < still_needed < 1_000_000_000 - 300_000


def test_a_box_without_room_for_the_models_stops_before_downloading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARX_HOME", str(tmp_path))
    box = LocalBox()
    Path(box.root).mkdir(parents=True)

    check_free_space(box, 1)
    with pytest.raises(RuntimeError, match="needs .* GB more for its models"):
        check_free_space(box, 10**15)


def test_main_and_the_grader_are_given_only_the_declared_repositories(tmp_path: Path) -> None:
    """A box's cache holds the models of every task that ran there. A run's containers get the
    folders of the repositories their own task declares, each read-only at its place in the
    cache, and never the cache: a model another task fetched is then not there for the agent to
    read and hand in as its own. The paths and the environment are those of the whole cache."""
    project = compose_project(plan_with_models(tmp_path))
    main = project["services"]["main"]
    judge = project["services"]["judge"]
    declared = [
        mount_of("models--Qwen--Qwen3-4B"),
        mount_of("models--mwhanna--qwen3-4b-transcoders"),
    ]

    assert models_mounts(main["volumes"]) == declared
    assert main["environment"]["HF_HOME"] == "/arx/models/hf"
    assert main["environment"]["HF_HUB_CACHE"] == "/arx/models/hf/hub"
    assert main["environment"]["HF_HUB_OFFLINE"] == "1"
    assert json.loads(judge["environment"]["ARX_GRADER_MOUNTS"]) == declared
    assert models_mounts(judge["volumes"]) == []
    verifier_env = json.loads(judge["environment"]["ARX_VERIFIER_ENV"])
    assert verifier_env["HF_HOME"] == "/arx/models/hf"
    assert verifier_env["HF_HUB_OFFLINE"] == "1"
    assert verifier_env["TARGET"] == "42"


def test_entries_that_name_one_repository_share_one_mount(tmp_path: Path) -> None:
    """Two [[models]] entries may name one repository (other files, another revision). Its
    folder holds both, and Docker refuses two mounts at one path, so it is mounted once."""
    table = """
[[models]]
repo = "org/name"
revision = "abc"
include = ["*.json"]

[[models]]
repo = "org/name"
revision = "def"

[[models]]
repo = "org/other"
"""
    project = compose_project(plan_with_models(tmp_path, table))
    declared = [mount_of("models--org--name"), mount_of("models--org--other")]

    assert models_mounts(project["services"]["main"]["volumes"]) == declared
    grader_mounts = json.loads(project["services"]["judge"]["environment"]["ARX_GRADER_MOUNTS"])
    assert grader_mounts == declared


def test_tasks_that_pin_different_revisions_of_a_repository_are_given_the_same_folder() -> None:
    """A repository's folder keeps every fetched revision (snapshots/<commit>) and one refs/main,
    the commit fetched last. Two tasks that pin different revisions are fetched apart (a marker
    each) and given that one folder, so each finds its files by revision and sees the other's."""
    first = ModelRepo("org/name", "abc")
    second = ModelRepo("org/name", "def")

    assert models.marker_name(first) != models.marker_name(second)
    assert models.cache_folders((first,)) == models.cache_folders((second,))
    assert models.container_mounts(BOX_CACHE, (first,)) == [mount_of("models--org--name")]


def test_a_run_without_models_mounts_nothing() -> None:
    project = compose_project(make_plan())
    main = project["services"]["main"]

    assert not any("/arx/models" in volume for volume in main["volumes"])
    assert "HF_HOME" not in main["environment"]
    assert json.loads(project["services"]["judge"]["environment"]["ARX_GRADER_MOUNTS"]) == []


def test_the_box_grader_passes_its_mounts_to_docker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(
        docker_grader.subprocess,
        "run",
        lambda command, **kwargs: commands.append(command),
    )
    monkeypatch.setenv("ARX_GRADER_IMAGE", "image:1")
    monkeypatch.setenv("ARX_GRADE_SCRIPT", "/srv/arx/runs/r/judge/grade.sh")
    monkeypatch.setenv("ARX_GRADER_USER", "root")
    mounts = [
        mount_of("models--Qwen--Qwen3-4B"),
        mount_of("models--mwhanna--qwen3-4b-transcoders"),
    ]
    monkeypatch.setenv("ARX_GRADER_MOUNTS", json.dumps(mounts))
    record_dir = tmp_path / "r" / "a1" / "s0001"
    record_dir.mkdir(parents=True)

    docker_grader.DockerGrader.from_env().start(record_dir)

    run_command = commands[-1]
    for mount in mounts:
        assert run_command[run_command.index(mount) - 1] == "-v"
    assert models_mounts(run_command) == mounts


def test_models_change_the_modal_judge_version() -> None:
    task = load_task(FIXTURE)
    with_models = replace(task, models=(ModelRepo("org/name", "abc"),))

    assert modal_app_name(task) != modal_app_name(with_models)


def test_a_modal_grade_is_given_the_folder_of_its_task_s_one_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Modal volume holds the models of every task. The deploy names the folder of the task's
    repository in a setting that Modal bakes into the images (JSON, so without an apostrophe),
    and the grading function mounts that folder alone, read-only, where the whole volume would
    put it: the paths a grade reads are unchanged and no other task's model is in reach."""
    settings = deploy_settings(tmp_path, monkeypatch, ONE_MODEL_TABLE)
    folder = "hf/hub/models--Qwen--Qwen3-4B-Base"

    assert json.loads(settings["ARX_MODELS_FOLDERS"]) == [folder]
    assert "'" not in settings["ARX_MODELS_FOLDERS"]

    modal_app, asked = import_modal_app(monkeypatch, settings)

    assert "ARX_MODELS_FOLDERS" in modal_app.SETTING_NAMES
    assert modal_app.grading_env["ARX_MODELS_FOLDERS"] == settings["ARX_MODELS_FOLDERS"]
    assert set(modal_app.grading_volumes) == {"/arx/grading", f"/arx/models/{folder}"}
    assert asked == [(True, "/.grading"), (True, f"/{folder}")]
    assert modal_app.grading_env["HF_HOME"] == "/arx/models/hf"
    assert modal_app.grading_env["HF_HUB_CACHE"] == "/arx/models/hf/hub"
    assert modal_app.grading_env["HF_HUB_OFFLINE"] == "1"


def test_a_modal_grade_of_a_task_with_several_repositories_still_mounts_the_volume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Modal refuses a function that mounts one volume at two places, so two repositories cannot
    each be mounted alone. Such a task keeps the whole volume, read-only, where it always was,
    and the deploy says that its grades see every task's models."""
    settings = deploy_settings(tmp_path, monkeypatch, MODELS_TABLE)

    assert json.loads(settings["ARX_MODELS_FOLDERS"]) == [
        "hf/hub/models--Qwen--Qwen3-4B",
        "hf/hub/models--mwhanna--qwen3-4b-transcoders",
    ]
    assert "declares 2 model repositories" in capsys.readouterr().out

    modal_app, asked = import_modal_app(monkeypatch, settings)

    assert set(modal_app.grading_volumes) == {"/arx/grading", "/arx/models"}
    assert asked == [(True, "/.grading")]
    assert modal_app.grading_env["HF_HOME"] == "/arx/models/hf"


def test_a_modal_judge_of_a_task_without_models_mounts_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = deploy_settings(tmp_path, monkeypatch, "")

    assert not any(name.startswith("ARX_MODELS") for name in settings)
    assert "model repositories" not in capsys.readouterr().out

    modal_app, asked = import_modal_app(monkeypatch, settings)

    assert set(modal_app.grading_volumes) == {"/arx/grading"}
    assert asked == [(True, "/.grading")]
    assert "HF_HOME" not in modal_app.grading_env


def test_a_sandbox_is_given_one_repository_alone_and_several_in_a_volume_of_their_own() -> None:
    """A run's sandbox of a task with one repository mounts its folder of `arx-models` alone.
    Modal mounts a volume at one place in a sandbox, so a task with several gets the hub/ of a
    volume holding only their folders: the same paths under /arx/models/hf, and no other task's
    model. Tasks that declare the same files share that volume; another revision has its own."""
    qwen = ModelRepo("Qwen/Qwen3-4B", "1cfa9a7")
    transcoders = ModelRepo("mwhanna/qwen3-4b-transcoders", "94d1762", ("layer_*.safetensors",))
    folder = "hf/hub/models--Qwen--Qwen3-4B"

    assert models.modal_task_volume((qwen,)) is None
    assert models.modal_task_volume((qwen, replace(qwen, include=("*.json",)))) is None
    assert models.modal_mounts((qwen,)) == {f"/arx/models/{folder}": ("arx-models", folder)}
    assert models.modal_mounts(()) == {}

    volume = models.modal_task_volume((qwen, transcoders))
    assert volume is not None and volume.startswith("arx-models-")
    assert models.modal_task_volume((transcoders, qwen)) == volume
    assert models.modal_task_volume((qwen, replace(transcoders, revision="other"))) != volume
    assert models.modal_mounts((qwen, transcoders)) == {"/arx/models/hf/hub": (volume, "hf/hub")}


def test_a_task_volume_is_copied_from_arx_models_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With every repository fetched, ensure_modal_models copies their folders into the task's
    volume, unless its ready file says an earlier copy finished. A task with one repository has
    no volume of its own, and nothing is copied for it."""
    commands: list[list[str]] = []
    listing = {"ready": "[]"}

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        commands.append(command)
        if command[3:5] == ["volume", "ls"] and command[5] != "arx-models":
            return subprocess.CompletedProcess(command, 0, stdout=listing["ready"])
        return subprocess.CompletedProcess(command, 0, stdout="[]")

    monkeypatch.setattr(models.subprocess, "run", run)
    task = load_task(task_with_models(tmp_path))
    monkeypatch.setattr(
        models,
        "fetched_on_modal",
        lambda settings: {models.marker_name(model) for model in task.models},
    )

    models.ensure_modal_models(task, Settings())

    volume = models.modal_task_volume(task.models)
    copy = commands[-1]
    assert copy[3:6] == ["run", "-m", "arx.modal_models::copy_to_task_volume"]
    assert copy[copy.index("--volume") + 1] == volume
    assert json.loads(copy[copy.index("--folders") + 1]) == [
        "hf/hub/models--Qwen--Qwen3-4B",
        "hf/hub/models--mwhanna--qwen3-4b-transcoders",
    ]

    commands.clear()
    listing["ready"] = json.dumps([{"Filename": models.TASK_VOLUME_READY}])
    models.ensure_modal_models(task, Settings())
    assert commands == [[sys.executable, "-m", "modal", "volume", "ls", volume, "/", "--json"]]

    commands.clear()
    one_model = load_task(task_with_models(tmp_path / "one", ONE_MODEL_TABLE))
    models.ensure_modal_models(one_model, Settings())
    assert [command[5] for command in commands] == ["arx.modal_models::main"]


def test_a_modal_judge_passes_its_queue_setting_to_its_server_only_when_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = deploy_settings(tmp_path, monkeypatch, "")
    monkeypatch.delenv("ARX_JUDGE_QUEUE", raising=False)
    modal_app, _ = import_modal_app(monkeypatch, settings)
    assert "ARX_JUDGE_QUEUE" not in modal_app.SETTINGS

    modal_app, _ = import_modal_app(monkeypatch, {**settings, "ARX_JUDGE_QUEUE": "0"})
    assert modal_app.SETTINGS["ARX_JUDGE_QUEUE"] == "0"
