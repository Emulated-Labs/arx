import json
import shutil
from pathlib import Path

import pytest

from arx.compose import RunPlan, compose_project, shm_size
from arx.instances import choose_instance_type
from arx.judge.grading import GRADE_SCRIPT, artifact_paths
from arx.judges import modal_app_name
from arx.task import load_task, ranking_metrics

FIXTURE = Path(__file__).parent / "fixture_task"


def make_plan(agent_kind: str = "oracle", agent_gpus: tuple[int, ...] = ()) -> RunPlan:
    task = load_task(FIXTURE)
    return RunPlan(
        run="fixture-answer-0101-0000-abcd",
        agent="a1",
        task=task,
        box_name="local",
        run_dir="/srv/arx/runs/r",
        task_dir="/srv/arx/tasks/t",
        environment_image="arx-fixture-answer-environment:abc",
        agent_kind=agent_kind,
        model=None,
        agent_user="agent",
        budget_seconds=600,
        agent_gpus=agent_gpus,
        cpus=1,
        memory_mb=1024,
        network_mode=task.agent_network_mode,
        allowed_hosts=("api.anthropic.com",),
        judge_url="http://judge:8000",
        judge_image="arx-judge:x",
        grading_image="arx-fixture-answer-environment:abc",
    )


def test_load_task_reads_harbor_fields_and_judge() -> None:
    task = load_task(FIXTURE)

    assert task.name == "fixture-answer"
    assert task.agent_timeout_sec == 600
    assert task.agent_user == "agent"
    assert task.agent_network_mode == "no-network"
    assert task.artifacts[0].source == "/app/work/"
    assert task.artifacts[0].exclude == ("*.tmp",)
    assert task.verifier_env == {"TARGET": "42"}
    assert task.judge.location == "box"
    assert not task.tests_have_own_image


def test_shown_keys_never_include_the_private_key(tmp_path: Path) -> None:
    directory = tmp_path / "task"
    shutil.copytree(FIXTURE, directory)
    config = directory / "task.toml"
    config.write_text(config.read_text() + 'shown_keys = ["seconds"]\n')
    assert load_task(directory).judge.shown_keys == ("seconds",)

    config.write_text(config.read_text().replace('["seconds"]', '["seconds", "private"]'))
    with pytest.raises(ValueError, match="private key"):
        load_task(directory)


def test_compose_isolates_main_behind_the_proxy() -> None:
    project = compose_project(make_plan())
    main = project["services"]["main"]

    assert project["networks"]["default"] == {"internal": True}
    assert main["networks"] == ["default"]
    assert main["environment"]["HTTPS_PROXY"] == "http://proxy:3128"
    assert "judge" in main["environment"]["NO_PROXY"]
    assert project["services"]["proxy"]["networks"] == ["default", "outside"]
    assert "api.anthropic.com" in project["services"]["proxy"]["command"]
    assert main["entrypoint"] == ["bash", "/arx/bin/supervise.sh"]
    assert "/srv/arx/tasks/t/solution:/solution:ro" in main["volumes"]
    assert "/srv/arx/runs/r/secrets:/arx/secrets" in main["volumes"]


def test_main_starts_only_once_the_proxy_accepts_connections() -> None:
    """An agent's first call out must not find the proxy still starting: agy, refused there,
    asked for a new sign-in instead of trying again."""
    project = compose_project(make_plan())
    proxy = project["services"]["proxy"]

    assert project["services"]["main"]["depends_on"]["proxy"] == {"condition": "service_healthy"}
    assert "3128" in proxy["healthcheck"]["test"][-1]
    assert "3128" in proxy["command"]


def test_compose_box_judge_grades_with_tests_mounted() -> None:
    judge = compose_project(make_plan())["services"]["judge"]

    assert judge["environment"]["ARX_TESTS_DIR"] == "/srv/arx/tasks/t/tests"
    assert "/var/run/docker.sock:/var/run/docker.sock" in judge["volumes"]
    assert judge["networks"] == ["default"]


def test_box_judge_grades_unpack_only_the_artifact_paths() -> None:
    judge = compose_project(make_plan())["services"]["judge"]
    grader_env = json.loads(judge["environment"]["ARX_VERIFIER_ENV"])

    # The fixture's one artifact, /app/work/, as its snapshot names it: the grade script unpacks
    # nothing else, so a snapshot cannot write over /tests.
    assert grader_env["ARX_ARTIFACT_PATHS"] == "app/work"
    assert artifact_paths(load_task(FIXTURE).artifacts) == "app/work"
    unpack = 'read_snapshot | tar -x --no-same-owner $gzip_flag -f - -C / -- "${wanted[@]}"'
    assert unpack in GRADE_SCRIPT


def test_compose_reserves_the_run_gpus() -> None:
    main = compose_project(make_plan(agent_gpus=(2,)))["services"]["main"]
    devices = main["deploy"]["resources"]["reservations"]["devices"]

    assert devices[0]["device_ids"] == ["2"]


def test_main_gets_a_quarter_of_its_memory_as_shared_memory_within_bounds() -> None:
    main = compose_project(make_plan())["services"]["main"]

    # The fixture's 1024 MB run: 256 MB, four times Docker's default.
    assert main["shm_size"] == "256m"
    assert shm_size(32 * 1024) == "8192m"
    assert shm_size(256 * 1024) == "16384m"
    assert shm_size(None) == "16384m"
    assert shm_size(128) == "64m"


def test_choose_instance_type_for_one_l40s() -> None:
    assert choose_instance_type(1, "L40S", 8, 128).name == "g6e.4xlarge"
    assert choose_instance_type(2, "L40S", 16, 256).name == "g6e.12xlarge"
    assert choose_instance_type(0, None, 4, 8).name == "m7i.xlarge"


METRICS = """
[[judge.metrics]]
key = "seconds_per_prompt"
label = "time per prompt"
short = "per prompt"
unit = "s"
higher_is_better = false

[[judge.metrics]]
key = "speedup"
label = "speedup"
unit = "x"
"""


def test_metrics_follow_the_public_and_private_scores(tmp_path: Path) -> None:
    directory = tmp_path / "task"
    shutil.copytree(FIXTURE, directory)
    config = directory / "task.toml"
    plain = load_task(directory)
    config.write_text(config.read_text() + METRICS)

    task = load_task(directory)
    metrics = ranking_metrics(task.judge)

    assert [metric.key for metric in ranking_metrics(plain.judge)] == ["public", "private"]
    assert [(metric.key, metric.higher_is_better) for metric in metrics] == [
        ("public", True),
        ("private", True),
        ("seconds_per_prompt", False),
        ("speedup", True),
    ]
    assert (metrics[2].label, metrics[2].unit) == ("time per prompt", "s")

    # A short name for narrow columns; the scores have their own, the rest may go without.
    assert [metric.short for metric in metrics] == ["public", "private", "per prompt", ""]

    # Metrics are for the viewers: declaring them does not rename (redeploy) the judge.
    assert modal_app_name(task) == modal_app_name(plain)


def test_a_pinned_region_reaches_the_judge_and_renames_it_only_when_set() -> None:
    from dataclasses import replace

    task = load_task(FIXTURE)
    pinned = replace(task, judge=replace(task.judge, region="eu-west"))

    assert task.judge.region == ""
    assert modal_app_name(pinned) != modal_app_name(task)
    unpinned = replace(task, judge=replace(task.judge, region=""))
    assert modal_app_name(unpinned) == modal_app_name(task)


def test_cpu_flags_reach_the_judge_rename_it_only_when_set_and_are_checked(tmp_path: Path) -> None:
    from dataclasses import replace

    task = load_task(FIXTURE)
    flagged = replace(task, judge=replace(task.judge, cpu_flags=("avx512_bf16",)))

    assert task.judge.cpu_flags == ()
    assert modal_app_name(flagged) != modal_app_name(task)

    # A flag the host must not have is written with a leading !.
    directory = tmp_path / "task-absent"
    shutil.copytree(FIXTURE, directory)
    toml = directory / "task.toml"
    text = toml.read_text().replace("[judge]\n", '[judge]\ncpu_flags = ["!avx512f"]\n', 1)
    toml.write_text(text.replace('location = "box"', 'location = "modal"'))
    assert load_task(directory).judge.cpu_flags == ("!avx512f",)

    for flags, location, message in (
        ('["avx512 bf16"]', "modal", "/proc/cpuinfo flags"),
        ('["avx512_bf16"]', "box", "for a Modal judge"),
    ):
        directory = tmp_path / f"task-{location}"
        shutil.copytree(FIXTURE, directory)
        toml = directory / "task.toml"
        text = toml.read_text().replace("[judge]\n", f"[judge]\ncpu_flags = {flags}\n", 1)
        toml.write_text(text.replace('location = "box"', f'location = "{location}"'))
        with pytest.raises(ValueError, match=message):
            load_task(directory)


def test_final_grades_is_read_checked_and_never_renames_the_judge(tmp_path: Path) -> None:
    def task_with(lines: str, location: str = "modal") -> Path:
        directory = tmp_path / f"task-{len(list(tmp_path.iterdir()))}"
        shutil.copytree(FIXTURE, directory)
        toml = directory / "task.toml"
        text = toml.read_text().replace("[judge]\n", f"[judge]\n{lines}\n", 1)
        toml.write_text(text.replace('location = "box"', f'location = "{location}"'))
        return directory

    plain = load_task(task_with(""))
    five = load_task(task_with("final_grades = 5"))

    assert plain.judge.final_grades == 1
    assert five.judge.final_grades == 5

    # Read on the laptop alone (`arx regrade`), so setting it redeploys no judge.
    assert modal_app_name(five) == modal_app_name(plain)

    for lines, location, message in (
        ("final_grades = 0", "modal", "from 1 to 20"),
        ("final_grades = 21", "modal", "from 1 to 20"),
        ("final_grades = 5", "box", "a Modal judge"),
        ('final_grades = 5\nfinal = "none"', "modal", "a final submission"),
    ):
        with pytest.raises(ValueError, match=message):
            load_task(task_with(lines, location))


def test_a_metric_needs_a_key_and_a_label_and_cannot_shadow_a_score(tmp_path: Path) -> None:
    directory = tmp_path / "task"
    shutil.copytree(FIXTURE, directory)
    config = directory / "task.toml"
    base = config.read_text()

    config.write_text(base + '\n[[judge.metrics]]\nkey = "speedup"\n')
    with pytest.raises(ValueError, match="key and a label"):
        load_task(directory)
    config.write_text(base + '\n[[judge.metrics]]\nkey = "public"\nlabel = "again"\n')
    with pytest.raises(ValueError, match="repeats a key"):
        load_task(directory)


def test_queue_false_reaches_the_judge_and_the_agent_and_renames_the_judge_only_when_set(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    def task_with(lines: str) -> Path:
        directory = tmp_path / f"task-{len(list(tmp_path.iterdir()))}"
        shutil.copytree(FIXTURE, directory)
        toml = directory / "task.toml"
        toml.write_text(toml.read_text().replace("[judge]\n", f"[judge]\n{lines}\n", 1))
        return directory

    plain = load_task(task_with(""))
    queued = load_task(task_with("queue = true"))
    unqueued = load_task(task_with("queue = false"))

    assert (plain.judge.queue, queued.judge.queue, unqueued.judge.queue) == (True, True, False)
    assert modal_app_name(queued) == modal_app_name(plain)
    assert modal_app_name(unqueued) != modal_app_name(plain)

    # The default composes exactly as before; turned off, the judge and submit's help hear of it.
    default = compose_project(make_plan())["services"]
    assert "ARX_JUDGE_QUEUE" not in default["judge"]["environment"]
    assert "ARX_QUEUE" not in default["main"]["environment"]
    off = compose_project(replace(make_plan(), task=unqueued))["services"]
    assert off["judge"]["environment"]["ARX_JUDGE_QUEUE"] == "0"
    assert off["main"]["environment"]["ARX_QUEUE"] == "0"

    # The submission sent as the run ends could be refused, so the two do not go together.
    with pytest.raises(ValueError, match="queue = false"):
        load_task(task_with("queue = false\nsubmit_at_end = true"))


def test_a_modal_judge_is_deployed_with_its_queue_setting_only_when_it_is_off(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arx import judges
    from arx.settings import Settings

    monkeypatch.setenv("ARX_HOME", str(tmp_path / "arx-home"))

    def deployed_with(lines: str) -> dict[str, str]:
        directory = tmp_path / f"task-{len(list(tmp_path.iterdir()))}"
        shutil.copytree(FIXTURE, directory)
        toml = directory / "task.toml"
        text = toml.read_text().replace("[judge]\n", f"[judge]\n{lines}\n", 1)
        toml.write_text(text.replace('location = "box"', 'location = "modal"'))
        deployed: list[dict[str, str]] = []

        def fake_modal(settings: Settings, *args: str, extra_env: dict | None = None) -> str:
            if args[0] == "deploy":
                deployed.append(extra_env or {})
            return "[]"

        monkeypatch.setattr(judges, "_modal", fake_modal)
        monkeypatch.setattr(judges, "_web_url", lambda app_name, settings: "https://judge")
        judges.ensure_modal_judge(load_task(directory), Settings())
        return deployed[0]

    assert "ARX_JUDGE_QUEUE" not in deployed_with("")
    assert deployed_with("queue = false")["ARX_JUDGE_QUEUE"] == "0"
