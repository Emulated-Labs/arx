"""The Modal backend without Modal: host classes and the gate on real fingerprints, the sandbox
spec, the run's environment and files, ModalBox over a local folder, the registry with a stubbed
ECR, and the rules that keep EC2 runs as they were."""

import hashlib
import io
import json
import os
import subprocess
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest

from arx import modal_runs, registry
from arx.agents import agent_names, load_agent
from arx.box import LocalBox, read_runs
from arx.compose import RunPlan, command_links
from arx.modal_box import ModalBox, run_dir_of, tar_pattern
from arx.modal_hosts import (
    CPU,
    CPU_MILAN,
    H100,
    L4,
    L40S,
    host_class_for,
    parse_fingerprint,
    rejections,
    sandbox_cores,
)
from arx.runs import BOX_WORDS, OVER, RunRequest, start_runs
from arx.settings import ModalSettings, Settings, modal_settings
from arx.task import load_task
from tests.test_task_and_compose import FIXTURE

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN_TASK = FIXTURES / "compose_golden" / "task"
MILAN = json.loads((FIXTURES / "modal" / "fingerprint-h100-milan.json").read_text())
SAPPHIRE = json.loads((FIXTURES / "modal" / "fingerprint-h100-sapphire-rapids.json").read_text())
CPU_MILAN_PRINT = json.loads((FIXTURES / "modal" / "fingerprint-cpu-milan.json").read_text())
GENOA_AZURE = json.loads((FIXTURES / "modal" / "fingerprint-cpu-genoa-azure.json").read_text())
L4_PRINT = json.loads((FIXTURES / "modal" / "fingerprint-l4-milan.json").read_text())
L4_CASCADE = json.loads((FIXTURES / "modal" / "fingerprint-l4-gcp-cascade-lake.json").read_text())
MODAL = ModalSettings()

# The Milan host as the gate sees it in a run's sandbox, which has the headroom above the task's
# 128 GiB.
MILAN_IN_SANDBOX = dict(MILAN, memory_max=str((131072 + 16384) * 1024 * 1024))


# Host classes and the gate.


def test_a_real_milan_h100_host_is_of_the_h100_class() -> None:
    assert rejections(MILAN, H100, cores=12, memory_mb=131072, gpus=1) == []


def test_a_real_sapphire_rapids_h100_host_is_refused_for_its_cpu() -> None:
    reasons = rejections(SAPPHIRE, H100, cores=12, memory_mb=131072, gpus=1)
    assert "CPU GenuineIntel/6/143, not AuthenticAMD/25/1" in reasons
    assert "CPU has avx512f" in reasons


def test_limits_gpu_and_benchmark_mismatches_are_each_a_reason() -> None:
    fingerprint = json.loads(json.dumps(MILAN))
    fingerprint["nproc"] = 20
    fingerprint["memory_max"] = "max"
    fingerprint["single_thread_mops"] = 6.9
    fingerprint["cuda"] = "13.3"
    fingerprint["gpus"][0]["driver_version"] = "610.57.04"
    fingerprint["gpus"][0]["pcie.link.width.max"] = "8"
    reasons = rejections(fingerprint, H100, cores=12, memory_mb=131072, gpus=1)
    assert "20 CPUs visible, not 12" in reasons
    assert "memory limit max, not 131072 MiB" in reasons
    band = "single-thread 6.9 Mops, outside 7.25 to 8.86"
    assert any(reason.startswith(band) for reason in reasons)
    assert "CUDA 13.3, not 13.5" in reasons
    assert "GPU 0 driver_version 610.57.04, not 620.70.06" in reasons
    assert "GPU 0 pcie.link.width.max 8, not 16" in reasons


def test_cores_that_do_not_all_deliver_are_refused() -> None:
    fingerprint = dict(MILAN, all_cores_mops=60.0)
    reasons = rejections(fingerprint, H100, cores=12, memory_mb=131072, gpus=1)
    assert any("12 processes reach 60.0 Mops" in reason for reason in reasons)


def test_a_fingerprint_is_read_from_the_last_line_of_its_output() -> None:
    assert parse_fingerprint("noise\n" + json.dumps(MILAN) + "\n") == MILAN
    with pytest.raises(ValueError):
        parse_fingerprint("\n")


def test_classes_come_from_the_task_gpu_and_scale_cpus_per_class() -> None:
    task = load_task(GOLDEN_TASK)
    assert host_class_for(task) is H100
    assert sandbox_cores(task, H100) == 12

    eight = replace(task, environment=replace(task.environment, cpus=8))
    assert sandbox_cores(eight, H100) == 6

    cpu_only = replace(task, environment=replace(task.environment, gpus=0, gpu_types=()))
    assert host_class_for(cpu_only) is CPU_MILAN
    assert sandbox_cores(cpu_only, CPU_MILAN) == 16
    assert host_class_for(cpu_only, "cpu-genoa") is CPU
    assert host_class_for(task, "l40s-milan") is L40S

    four_l4 = replace(task, environment=replace(task.environment, cpus=4, gpu_types=("L4",)))
    assert host_class_for(four_l4) is L4
    assert sandbox_cores(four_l4, L4) == 3
    with pytest.raises(ValueError, match="no host class"):
        host_class_for(task, "h200")


class FakeSandbox:
    def __init__(self, number: int) -> None:
        self.object_id = f"sb-{number}"
        self.terminated = False

    def terminate(self) -> None:
        self.terminated = True


def golden_spec() -> modal_runs.SandboxSpec:
    return modal_runs.sandbox_spec(
        load_task(GOLDEN_TASK),
        H100,
        "repo@sha256:abc",
        "compose-golden-1121-0000-abcd",
        43200,
        ("api.anthropic.com", "judge.example.modal.run"),
        load_agent("claude-code"),
        MODAL,
        workdir="/app",
    )


def test_the_gate_ends_hosts_of_another_class_and_keeps_the_first_of_its_own() -> None:
    made = []
    prints = {1: SAPPHIRE, 2: MILAN_IN_SANDBOX}

    def create(attempt: int) -> FakeSandbox:
        made.append(FakeSandbox(attempt))
        return made[-1]

    result = modal_runs.gate(
        golden_spec(),
        H100,
        gpus=1,
        tries=5,
        create=create,
        fingerprint_of=lambda sandbox: prints[int(sandbox.object_id[3:])],
    )
    assert result.sandbox is made[1] and not made[1].terminated
    assert made[0].terminated
    assert [item["sandbox"] for item in result.rejected] == ["sb-1"]
    assert result.rejected[0]["fingerprint"] == SAPPHIRE


def test_the_gate_gives_up_after_its_tries_and_ends_every_sandbox() -> None:
    made = []

    def create(attempt: int) -> FakeSandbox:
        made.append(FakeSandbox(attempt))
        return made[-1]

    def unreadable(sandbox: FakeSandbox) -> dict:
        raise RuntimeError("no python3")

    with pytest.raises(RuntimeError, match="no sandbox of host class h100-milan in 3 tries"):
        modal_runs.gate(golden_spec(), H100, 1, 3, create, fingerprint_of=unreadable)
    assert len(made) == 3 and all(sandbox.terminated for sandbox in made)


def test_an_error_of_arxs_own_stops_the_gate_at_the_first_sandbox() -> None:
    made = []

    def create(attempt: int) -> FakeSandbox:
        made.append(FakeSandbox(attempt))
        return made[-1]

    def broken(sandbox: FakeSandbox) -> dict:
        raise TypeError("arx's own mistake")

    with pytest.raises(TypeError):
        modal_runs.gate(golden_spec(), H100, 1, 5, create, fingerprint_of=broken)
    assert len(made) == 1 and made[0].terminated


def test_a_sandbox_modal_has_no_capacity_for_counts_as_a_refused_try() -> None:
    import modal

    made = []

    def create(attempt: int) -> FakeSandbox:
        if attempt == 1:
            raise modal.exception.ResourceExhaustedError("Insufficient capacity for L4")
        made.append(FakeSandbox(attempt))
        return made[-1]

    result = modal_runs.gate(
        golden_spec(),
        H100,
        gpus=1,
        tries=3,
        create=create,
        fingerprint_of=lambda sandbox: MILAN_IN_SANDBOX,
    )
    assert result.sandbox is made[0] and not made[0].terminated
    assert [item["attempt"] for item in result.rejected] == [1]
    assert result.rejected[0]["sandbox"] is None
    assert result.rejected[0]["reasons"][0].startswith("no capacity: Insufficient capacity")


def test_an_error_creating_a_sandbox_other_than_capacity_stops_the_gate() -> None:
    def create(attempt: int) -> FakeSandbox:
        raise RuntimeError("no such image")

    with pytest.raises(RuntimeError, match="no such image"):
        modal_runs.gate(golden_spec(), H100, 1, 5, create, fingerprint_of=lambda sandbox: {})


# The sandbox and what is put in it.


def test_the_sandbox_has_the_task_limits_gpu_region_timeout_allowlist_and_mounts() -> None:
    spec = golden_spec()
    assert (spec.cores, spec.memory_mb, spec.gpu, spec.region) == (12, 131072, "H100!", "us-east")
    assert spec.sandbox_memory_mb == 131072 + modal_runs.MEMORY_HEADROOM_MB
    assert spec.timeout_seconds == 86400
    assert spec.allowlist == ("api.anthropic.com", "judge.example.modal.run")
    agent = load_agent("claude-code")
    folder = "hf/hub/models--Qwen--Qwen3-4B-Base"
    run = "compose-golden-1121-0000-abcd"
    assert spec.mounts == {
        "/arx/tools": modal_runs.VolumeMount("arx-agent-tools", agent.tools_name),
        f"/arx/models/{folder}": modal_runs.VolumeMount("arx-models", folder),
        "/arx-mirror": modal_runs.VolumeMount("arx-run-mirror", run, read_only=False),
    }
    assert spec.workdir == "/app"


def test_a_public_task_has_an_open_network_and_the_timeout_stays_within_a_day() -> None:
    task = load_task(GOLDEN_TASK)
    public = replace(task, agent_network_mode="public")
    agent = load_agent("claude-code")
    spec = modal_runs.sandbox_spec(public, H100, "x", "r", 90000, ("a",), agent, MODAL)
    assert spec.allowlist is None
    assert spec.timeout_seconds == 24 * 3600


def test_tasks_a_sandbox_cannot_hold_are_refused() -> None:
    box_judge = load_task(FIXTURE)
    with pytest.raises(ValueError, match="grades on its box"):
        modal_runs.check_task(box_judge, "claude-code")
    with pytest.raises(ValueError, match="for agents"):
        modal_runs.check_task(load_task(GOLDEN_TASK), "oracle")


def test_a_task_with_several_repositories_mounts_its_own_volume_at_the_hub(tmp_path: Path) -> None:
    """A sandbox cannot mount two folders of `arx-models`, so a task that declares several
    repositories gets the hub/ of a volume of its own, which holds their folders and nothing
    else, read-only where a box's main container has them."""
    two_models = tmp_path / "two"
    (two_models / "environment").mkdir(parents=True)
    (two_models / "instruction.md").write_text("x\n")
    text = (GOLDEN_TASK / "task.toml").read_text()
    text += '\n[[models]]\nrepo = "Qwen/Qwen3-4B-Instruct-2507"\n'
    (two_models / "task.toml").write_text(text)
    task = load_task(two_models)
    modal_runs.check_task(task, "claude-code")

    agent = load_agent("claude-code")
    spec = modal_runs.sandbox_spec(task, H100, "x", "r", 3600, ("a",), agent, MODAL)
    volume = modal_runs.modal_mounts(task.models)["/arx/models/hf/hub"][0]
    assert volume.startswith("arx-models-")
    models_mounts = {path: mount for path, mount in spec.mounts.items() if "models" in path}
    assert models_mounts == {"/arx/models/hf/hub": modal_runs.VolumeMount(volume, "hf/hub")}


class FakeModal:
    """What create_sandbox asks of Modal, recorded instead of sent."""

    def __init__(self) -> None:
        self.image: dict = {}
        self.volumes: list[tuple[str, dict]] = []
        self.sandbox: tuple[tuple, dict] = ((), {})

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import modal

        fake = self

        class Volume:
            def __init__(self, name: str) -> None:
                self.name = name

            def with_mount_options(self, **options: object) -> tuple[str, dict]:
                return (self.name, options)

        def from_aws_ecr(tag: str, **options: object) -> str:
            fake.image = {"tag": tag, **options}
            return "image"

        def from_id(image_id: str) -> str:
            fake.image = {"id": image_id}
            return "image"

        def create(*command: str, **options: object) -> str:
            fake.sandbox = (command, options)
            return "sandbox"

        monkeypatch.setattr(modal.App, "lookup", lambda name, **options: "app")
        monkeypatch.setattr(modal.Secret, "from_name", lambda name: "secret")
        monkeypatch.setattr(modal.Image, "from_aws_ecr", from_aws_ecr)
        monkeypatch.setattr(modal.Image, "from_id", from_id)
        monkeypatch.setattr(modal.Volume, "from_name", lambda name, **options: Volume(name))
        monkeypatch.setattr(modal.Sandbox, "create", create)


def test_the_sandbox_starts_arxs_entrypoint_and_not_the_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On EC2 compose replaces the image's entrypoint with the supervisor's, so a task's own
    entrypoint never runs there. A sandbox clears it too, and arx's waiting entrypoint is the
    first process: nothing of the task's runs before the image check."""
    fake = FakeModal()
    fake.install(monkeypatch)
    spec = replace(golden_spec(), image_source="registry")

    modal_runs.create_sandbox(spec, MODAL, attempt=2)

    assert fake.image["tag"] == "repo@sha256:abc"
    assert fake.image["setup_dockerfile_commands"] == ["ENTRYPOINT []"]
    command, options = fake.sandbox
    assert command == modal_runs.ENTRYPOINT
    assert options["image"] == "image"
    assert options["name"] == "compose-golden-1121-0000-abcd-2"
    folder = "hf/hub/models--Qwen--Qwen3-4B-Base"
    assert options["volumes"][f"/arx/models/{folder}"] == (
        "arx-models",
        {"read_only": True, "sub_path": folder},
    )


def test_a_built_image_is_started_by_its_id_with_no_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With image_source "build" (the default) a sandbox starts from the image Modal built, by its
    id: no registry and no AWS secret. Its entrypoint was cleared when it was built."""
    fake = FakeModal()
    fake.install(monkeypatch)
    spec = replace(golden_spec(), image="im-abc")
    assert spec.image_source == "build"

    modal_runs.create_sandbox(spec, MODAL, attempt=1)

    assert fake.image == {"id": "im-abc"}
    command, options = fake.sandbox
    assert command == modal_runs.ENTRYPOINT and options["image"] == "image"


def test_a_built_image_takes_no_build_box() -> None:
    task = load_task(GOLDEN_TASK)
    settings = Settings(
        region="us-west-2", regions=(), disk_gb=200, modal_profile=None, modal=MODAL
    )
    with pytest.raises(ValueError, match="--build-box is for"):
        modal_runs.task_image(task, settings, "some-box")


def test_an_unknown_image_source_is_refused() -> None:
    with pytest.raises(ValueError, match="image_source must be one of"):
        modal_settings({"image_source": "docker"})
    assert modal_settings({"image_source": "registry"}).image_source == "registry"


def golden_plan() -> RunPlan:
    from tests.test_compose_golden import every_branch_plan

    return replace(every_branch_plan(), run_dir=run_dir_of("compose-golden-1121-0000-abcd"))


def test_the_supervisor_gets_the_ec2_environment_without_the_proxy_and_exits_when_over() -> None:
    environment = modal_runs.run_environment(golden_plan())
    assert environment["ARX_EXIT_WHEN_OVER"] == "1"
    assert environment["ARX_RUN"] == "compose-golden-1121-0000-abcd"
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["TASK_SETTING"] == "on"
    assert not any("proxy" in name.lower() for name in environment)


def test_environment_files_hold_one_variable_a_line() -> None:
    assert modal_runs.env_lines({"A": "1", "B": "x y"}) == "A=1\nB=x y\n"
    assert modal_runs.env_lines(["PATH=/bin"]) == "PATH=/bin\n"
    with pytest.raises(ValueError, match="newline"):
        modal_runs.env_lines({"A": "1\n2"})
    config = {"Env": ["PATH=/usr/bin", "LANG=C.UTF-8"], "User": "agent"}
    assert modal_runs.image_environment(config) == ["PATH=/usr/bin", "LANG=C.UTF-8"]


def test_an_images_thread_count_of_the_tasks_cpus_becomes_the_sandboxs_cores() -> None:
    """On EC2 an image that sets OMP_NUM_THREADS to the task's cpus starts a thread per vCPU the
    container is given. A sandbox has the cpus scaled to cores (8 vCPUs are 6 Milan cores), so
    such a count becomes the cores; a count the image chose otherwise stays as it is."""
    config = {
        "Env": [
            "PATH=/usr/bin",
            "OMP_NUM_THREADS=8",
            "OPENBLAS_NUM_THREADS=1",
            "MKL_NUM_THREADS=4",
            "WORKERS=8",
        ]
    }
    assert modal_runs.image_environment(config, 8, 6) == [
        "PATH=/usr/bin",
        "OMP_NUM_THREADS=6",
        "OPENBLAS_NUM_THREADS=1",
        "MKL_NUM_THREADS=4",
        "WORKERS=8",
    ]
    assert modal_runs.image_environment(config, 8.0, 6)[1] == "OMP_NUM_THREADS=6"
    assert modal_runs.image_environment(config, 12, 9)[1] == "OMP_NUM_THREADS=8"
    assert modal_runs.image_environment(config) == config["Env"]


def test_prepare_links_arx_commands_where_ec2_mounts_them() -> None:
    task = load_task(GOLDEN_TASK)
    command = modal_runs.link_commands(task)
    for source, target in command_links(task):
        assert f"ln -sfn /arx/bin/{source} {target}" in command
    prepare = modal_runs.prepare_commands("r1", None)
    assert "ln -sfn /arx /srv/arx/runs/r1" in prepare
    assert "chmod 1777 /tmp" in prepare
    assert "chmod 700 /arx-mirror/" in prepare
    assert "mkdir -p /work/here" in modal_runs.prepare_commands("r1", "/work/here")
    assert "mkdir -p /app" not in prepare


def test_the_entrypoint_starts_the_supervisor_only_once_told_to() -> None:
    script = modal_runs.ENTRYPOINT[2]
    assert "[ -e /arx/start ]" in script
    assert "exec bash /arx/bin/modal_start.sh" in script
    assert script.endswith("exit 3")


def test_the_modal_record_says_where_and_on_what_the_run_is() -> None:
    result = modal_runs.GateResult(FakeSandbox(7), MILAN, [{"sandbox": "sb-6"}])
    image = registry.RegistryImage("repo", "t-1", "sha256:abc")
    tools = {"folder": "claude-code-x", "version": "2.1.322", "sha256_list": "f"}
    record = modal_runs.modal_record(golden_spec(), H100, image, result, tools, dry_run=True)
    assert record["backend"] == "modal" and record["sandbox"] == "sb-7"
    assert record["compose_files"] == []
    assert record["image"] == "repo@sha256:abc"
    assert (record["host_class"], record["cores"], record["gpu"]) == ("h100-milan", 12, "H100!")
    assert record["fingerprint"] == MILAN and record["rejected"] == [{"sandbox": "sb-6"}]


def test_artifacts_and_archives_leave_secrets_and_mounts_out() -> None:
    record = {"run_dir": "/srv/arx/runs/r1"}
    copy = modal_runs.copy_artifacts_command(record, ["/app/model/"])
    assert "cp -a /app/model /srv/arx/runs/r1/artifacts/" in copy

    assert modal_runs.parse_s3("s3://bucket/runs/v12/") == ("bucket", "runs/v12")
    with pytest.raises(ValueError):
        modal_runs.parse_s3("/tmp/x")
    script = modal_runs.archive_commands(
        record,
        ["/app/model/"],
        ("secrets", "/home/.arx/t"),
        workdir=True,
    )
    excludes = "--exclude=./tools --exclude=./models --exclude=secrets --exclude=./home/.arx/t"
    assert excludes in script
    assert "put artifacts tar -cf - --ignore-failed-read /app/model" in script
    assert "put app tar" in script
    no_workdir = modal_runs.archive_commands(record, [], (), workdir=False)
    assert "put app" not in no_workdir and "put artifacts" not in no_workdir


# ModalBox, over a local folder.


class LocalModalBox(ModalBox):
    """A ModalBox whose commands run here, under a folder that stands for the sandbox."""

    def __init__(self, root: Path, live: bool = True) -> None:
        super().__init__("r1", "sb-local", live)
        self.root = str(root)

    def command_argv(self, command: str, tty: bool = False) -> list[str]:
        return ["bash", "-c", command]

    def stdin_argv(self, command: str) -> list[str]:
        return ["bash", "-c", command]


def test_commands_reach_the_sandbox_through_modal_exec_and_attach_through_modal_shell() -> None:
    box = ModalBox("r1", "sb-123", live=True)
    assert box.command_argv("ls")[-4:] == ["-m", "arx.modal_exec", "sb-123", "ls"]
    assert box.stdin_argv("cat")[-3:] == ["--stdin", "sb-123", "cat"]
    assert box.command_argv("bash", tty=True)[-5:] == ["shell", "sb-123", "--pty", "-c", "bash"]


def test_a_sandbox_run_reads_as_a_box_run_and_its_container_is_up_while_live(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "runs" / "r1"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"run": "r1"}))
    (run_dir / "state" / "status").write_text("running\n")
    (run_dir / "state" / "used_seconds").write_text("30\n")

    [live] = read_runs(LocalModalBox(tmp_path))
    assert (live["status"], live["used_seconds"], live["container_up"]) == ("running", 30, True)
    [reader] = read_runs(LocalModalBox(tmp_path, live=False))
    assert reader["container_up"] is False
    assert modal_runs.settled_status("running", LocalModalBox(tmp_path, live=False)) == "ended"
    assert modal_runs.settled_status("finished", LocalModalBox(tmp_path, live=False)) == "finished"
    assert modal_runs.settled_status("running", LocalModalBox(tmp_path)) == "running"


def test_upload_and_download_copy_a_run_without_its_mounts_or_secrets(tmp_path: Path) -> None:
    local = tmp_path / "local"
    (local / "bin").mkdir(parents=True)
    (local / "bin" / "clock").write_text("tick\n")
    (local / "bin" / "__pycache__").mkdir()
    (local / "secrets.env").write_text("KEY=1\n")
    sandbox = tmp_path / "sandbox"
    box = LocalModalBox(sandbox)

    box.upload(local, str(sandbox / "arx"))
    assert (sandbox / "arx" / "bin" / "clock").read_text() == "tick\n"
    assert not (sandbox / "arx" / "bin" / "__pycache__").exists()

    (sandbox / "arx" / "tools").mkdir()
    (sandbox / "arx" / "tools" / "claude").write_text("binary\n")
    pulled = tmp_path / "pulled"
    box.download(str(sandbox / "arx"), pulled, excludes=("secrets.env",))
    assert (pulled / "bin" / "clock").is_file()
    assert not (pulled / "tools").exists()
    assert not (pulled / "secrets.env").exists()


def test_a_pull_keeps_symlinks_as_they_are(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    tools = sandbox / "home" / ".kimi-code" / "bin"
    tools.mkdir(parents=True)
    (tools / "rg").symlink_to("/arx/tools/rg")
    (sandbox / "home" / "venv").mkdir()
    (sandbox / "home" / "venv" / "python3").symlink_to("/usr/bin/python3")
    (sandbox / "home" / "up").symlink_to("../../elsewhere")
    (sandbox / "home" / "notes.txt").write_text("kept\n")

    pulled = tmp_path / "pulled"
    LocalModalBox(sandbox).download(str(sandbox), pulled)
    assert (pulled / "home" / ".kimi-code" / "bin" / "rg").readlink() == Path("/arx/tools/rg")
    assert (pulled / "home" / "venv" / "python3").readlink() == Path("/usr/bin/python3")
    assert (pulled / "home" / "up").readlink() == Path("../../elsewhere")
    assert (pulled / "home" / "notes.txt").read_text() == "kept\n"


def test_nothing_is_written_outside_the_pull_or_through_a_link(tmp_path: Path) -> None:
    from arx.modal_box import keep_links

    target = tmp_path / "pulled"
    target.mkdir()
    (target / "out").symlink_to(tmp_path)

    outside = tarfile.TarInfo("../escape.txt")
    assert keep_links(outside, str(target)) is None
    through_link = tarfile.TarInfo("out/escape.txt")
    assert keep_links(through_link, str(target)) is None
    absolute_link = tarfile.TarInfo("home/rg")
    absolute_link.type = tarfile.SYMTYPE
    absolute_link.linkname = "/arx/tools/rg"
    assert keep_links(absolute_link, str(target)) is not None
    misplaced_link = tarfile.TarInfo("../rg")
    misplaced_link.type = tarfile.SYMTYPE
    misplaced_link.linkname = "/arx/tools/rg"
    assert keep_links(misplaced_link, str(target)) is None


def test_rsync_patterns_become_tar_patterns() -> None:
    assert tar_pattern("/home/.arx/claude-token") == "./home/.arx/claude-token"
    assert tar_pattern("secrets") == "secrets"


def test_a_box_still_lists_its_containers_with_docker() -> None:
    assert LocalBox().containers_command() == "docker ps --format '{{.Names}}'"


# The registry, with ECR stubbed.


class FakeEcr:
    class exceptions:  # noqa: N801  boto3's shape
        class ImageNotFoundException(Exception):
            pass

    def __init__(self, images: dict[str, str], manifests: dict[str, dict]) -> None:
        self.images = images
        self.manifests = manifests

    def describe_images(self, repositoryName: str, imageIds: list[dict]) -> dict:  # noqa: N803
        tag = imageIds[0]["imageTag"]
        if tag not in self.images:
            raise self.exceptions.ImageNotFoundException()
        return {"imageDetails": [{"imageDigest": self.images[tag]}]}

    def describe_repositories(self, repositoryNames: list[str]) -> dict:  # noqa: N803
        return {"repositories": [{"repositoryUri": "123.dkr.ecr.us-east-1.amazonaws.com/r"}]}

    def batch_get_image(self, imageIds: list[dict], **_: object) -> dict:  # noqa: N803
        digest = imageIds[0]["imageDigest"]
        return {"images": [{"imageManifest": json.dumps(self.manifests[digest])}]}

    def get_download_url_for_layer(self, layerDigest: str, **_: object) -> dict:  # noqa: N803
        return {"downloadUrl": f"https://example/{layerDigest}"}


INDEX = {
    "mediaType": "application/vnd.oci.image.index.v1+json",
    "manifests": [
        {"digest": "sha256:attest", "platform": {"os": "unknown", "architecture": "unknown"}},
        {"digest": "sha256:amd64", "platform": {"os": "linux", "architecture": "amd64"}},
    ],
}
IMAGE_MANIFEST = {
    "mediaType": "application/vnd.oci.image.manifest.v1+json",
    "config": {"digest": "sha256:config"},
}


def test_the_registry_names_an_image_by_task_and_hash_and_finds_its_digest(monkeypatch) -> None:
    task = load_task(GOLDEN_TASK)
    tag = registry.image_tag(task)
    assert tag == f"compose-golden-{task.environment_hash}"
    fake = FakeEcr({tag: "sha256:index"}, {})
    monkeypatch.setattr(registry, "_ecr", lambda region: fake)
    image = registry.registry_image(task, MODAL)
    assert image.reference == "123.dkr.ecr.us-east-1.amazonaws.com/r@sha256:index"

    monkeypatch.setattr(registry, "_ecr", lambda region: FakeEcr({}, {}))
    assert registry.registry_image(task, MODAL) is None


def test_an_image_pushed_already_is_neither_built_nor_pushed(monkeypatch) -> None:
    task = load_task(GOLDEN_TASK)
    fake = FakeEcr({registry.image_tag(task): "sha256:index"}, {})
    monkeypatch.setattr(registry, "_ecr", lambda region: fake)

    class NoBox:
        def run(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("the box was used")

    assert registry.push_task_image(NoBox(), task, MODAL).digest == "sha256:index"


def test_the_image_config_is_read_through_its_index(monkeypatch) -> None:
    fake = FakeEcr({}, {"sha256:index": INDEX, "sha256:amd64": IMAGE_MANIFEST})
    monkeypatch.setattr(registry, "_ecr", lambda region: fake)
    blob = json.dumps({"config": {"Env": ["A=1"], "User": "agent", "WorkingDir": "/app"}})

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        assert url == "https://example/sha256:config"
        return io.BytesIO(blob.encode())

    monkeypatch.setattr(registry.urllib.request, "urlopen", urlopen)
    config = registry.image_config(MODAL, "sha256:index")
    assert config == {"Env": ["A=1"], "User": "agent", "WorkingDir": "/app"}


def test_manifests_differ_by_line() -> None:
    expected = "/a\tfile\t644\t0:0\t1\tx\n/b\tfile\t644\t0:0\t1\ty\n"
    actual = "/a\tfile\t644\t0:0\t1\tx\n/b\tfile\t644\t0:0\t1\tz\n"
    assert registry.manifest_differences(expected, actual) == [
        "- /b\tfile\t644\t0:0\t1\ty",
        "+ /b\tfile\t644\t0:0\t1\tz",
    ]


# A build's manifest and a GPU sandbox's, cut down from the real ones of cell-labeling: the
# runtime adds dumb-init and the driver, reruns ldconfig, and clears the special mode bits.
BUILT = """/app\tdir\t1777\t0:0\t0\t-
/app/README.md\tfile\t444\t0:0\t14725\tabc
/etc/ld.so.cache\tfile\t644\t0:0\t8715\ta10e
/usr/bin/su\tfile\t4755\t0:0\t84360\tf90c
/usr/lib/x86_64-linux-gnu/libc.so.6\tlink\t777\t0:0\t0\tlibc-2.36.so
"""
SANDBOX = """/app\tdir\t777\t0:0\t0\t-
/app/README.md\tfile\t444\t0:0\t14725\tabc
/etc/ld.so.cache\tfile\t644\t0:0\t11336\t267f
/usr/bin/dumb-init\tfile\t755\t0:0\t63024\te874
/usr/bin/su\tfile\t755\t0:0\t84360\tf90c
/usr/lib/x86_64-linux-gnu/libc.so.6\tlink\t777\t0:0\t0\tlibc-2.36.so
/usr/lib/x86_64-linux-gnu/libcuda.so.1\tlink\t777\t0:0\t0\tlibcuda.so.620.70.06
"""


def test_the_special_modes_a_gpu_sandbox_clears_are_set_again() -> None:
    modes = registry.special_modes(BUILT)
    assert modes == [("/app", "1777"), ("/usr/bin/su", "4755")]
    command = modal_runs.restore_modes_command(modes)
    assert command.startswith("chmod 1777 /app && chmod 4755 /usr/bin/su ; ")
    assert '[ "$(stat -c %a /usr/bin/su)" = 4755 ] || echo /usr/bin/su' in command
    assert modal_runs.restore_modes_command([]) == "true"


def test_the_image_check_refuses_a_changed_file_and_records_what_the_runtime_adds() -> None:
    restored = SANDBOX.replace("/app\tdir\t777", "/app\tdir\t1777").replace(
        "/usr/bin/su\tfile\t755", "/usr/bin/su\tfile\t4755"
    )
    problems, added = registry.image_differences(BUILT, restored, modal_runs.RUNTIME_MODIFIED)
    assert problems == []
    assert added == ["/usr/bin/dumb-init", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"]

    problems, _ = registry.image_differences(BUILT, SANDBOX, modal_runs.RUNTIME_MODIFIED)
    assert problems[0] == "/app: dir 1777 0:0 0 - became dir 777 0:0 0 -"

    changed = restored.replace("14725\tabc", "14725\tabd")
    problems, _ = registry.image_differences(BUILT, changed, modal_runs.RUNTIME_MODIFIED)
    assert problems == ["/app/README.md: file 444 0:0 14725 abc became file 444 0:0 14725 abd"]
    missing = restored.replace("/app/README.md\tfile\t444\t0:0\t14725\tabc\n", "")
    problems, _ = registry.image_differences(BUILT, missing, modal_runs.RUNTIME_MODIFIED)
    assert problems == ["missing /app/README.md"]


def test_the_content_manifest_lists_files_with_their_hashes(tmp_path: Path) -> None:
    script = Path(registry.MANIFEST_SCRIPT).read_text()
    assert "SKIPPED" in script and "sha256" in script
    output = subprocess.run(
        ["python3", "-c", script.replace('os.walk("/")', f"os.walk({str(tmp_path)!r})")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert output == "\n"
    (tmp_path / "f").write_text("x")
    output = subprocess.run(
        ["python3", "-c", script.replace('os.walk("/")', f"os.walk({str(tmp_path)!r})")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert output.startswith(f"{tmp_path}/f\tfile\t")
    assert "2d711642b726b04401627ca9fbac32f5" in output


# Box words, options and refusals: EC2 runs as they were.


def test_modal_is_a_box_word_and_ended_is_over() -> None:
    assert "modal" in BOX_WORDS
    assert OVER[:2] == ("finished", "stopped") and "ended" in OVER


def test_modal_options_are_refused_for_a_box_run(tmp_path: Path) -> None:
    for option, value in (("host_class", "h100-milan"), ("build_box", "b"), ("dry_run", True)):
        request = RunRequest(task_dir=FIXTURE, box="local", **{option: value})
        with pytest.raises(ValueError, match="for Modal runs"):
            start_runs(request, Settings())


def test_a_modal_run_cannot_be_paused_or_show_a_proxy_log(monkeypatch) -> None:
    from arx import runs

    record = {"run": "r1", "backend": "modal"}
    monkeypatch.setattr(runs, "load_record", lambda kind, name: record)
    with pytest.raises(ValueError, match="cannot be paused"):
        runs.pause_run("r1", Settings())
    with pytest.raises(ValueError, match="cannot be resumed"):
        runs.resume_run("r1", Settings())
    with pytest.raises(ValueError, match="no request log"):
        runs.log_command("r1", Settings(), "proxy", follow=False)


def test_the_modal_table_reads_its_keys_and_refuses_unknown_ones() -> None:
    assert modal_settings({}) == ModalSettings()
    assert modal_settings({"region": "us-west", "gate_tries": 5}).gate_tries == 5
    with pytest.raises(ValueError, match="unknown keys: cpu_scal"):
        modal_settings({"cpu_scal": 1.0})


# modal_start.sh, in a container standing for the sandbox.


def docker_available() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def sandbox_folder(tmp_path: Path, supervisor: str) -> Path:
    """An /arx as prepare_run leaves it, with a stand-in supervisor."""
    arx = tmp_path / "arx"
    for name in ("bin", "state", "logs", "home/.claude/projects", "home/.arx"):
        (arx / name).mkdir(parents=True)
    for name in modal_runs.SANDBOX_SCRIPTS:
        (arx / "bin" / name).write_text((modal_runs.BOX_FILES_DIR / name).read_text())
    (arx / "bin" / "supervise.sh").write_text(supervisor)
    (arx / "bin" / "instruction.md").write_text("Do the task.\n")
    (arx / "run.json").write_text('{"run": "r1"}\n')
    (arx / "home" / ".claude" / "projects" / "session.jsonl").write_text("{}\n")
    (arx / "home" / ".arx" / "claude-token").write_text("secret\n")
    (arx / "image.env").write_text("PATH=/usr/local/bin:/usr/bin:/bin\nSHARED=image\nIMAGE=1\n")
    (arx / "secrets.env").write_text("SHARED=secret\nTOKEN=t\n")
    (arx / "run.env").write_text("SHARED=run\nARX_EXIT_WHEN_OVER=1\n")
    agent = load_agent("claude-code")
    conf = modal_runs.sandbox_conf(
        1024, "nobody", modal_runs.mirror_paths(agent), modal_runs.mirror_secrets(agent)
    )
    (arx / "sandbox.conf").write_text(conf)
    return arx


def run_in_container(
    arx: Path, mirror: Path, script: str, *extra: str
) -> subprocess.CompletedProcess:
    argv = [
        "docker",
        "run",
        "--rm",
        "-e",
        "PYTHONHASHSEED=0",
        "-v",
        f"{arx}:/arx",
        "-v",
        f"{mirror}:/arx-mirror",
        *extra,
        "python:3.12-slim",
        "bash",
        "-c",
        script,
    ]
    return subprocess.run(argv, capture_output=True, text=True)


@pytest.mark.skipif(not docker_available(), reason="needs Docker")
def test_the_supervisor_starts_with_only_the_image_secrets_and_run_environment(
    tmp_path: Path,
) -> None:
    arx = sandbox_folder(tmp_path, "env | sort > /arx/logs/env.txt\nexit 7\n")
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    result = run_in_container(arx, mirror, "bash /arx/bin/modal_start.sh")
    assert result.returncode == 7, result.stderr

    lines = (arx / "logs" / "env.txt").read_text().splitlines()
    variables = dict(line.split("=", 1) for line in lines if "=" in line)
    for name in ("PWD", "SHLVL", "_"):
        variables.pop(name, None)
    assert variables == {
        "HOME": "/root",
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "IMAGE": "1",
        "SHARED": "run",
        "TOKEN": "t",
        "ARX_EXIT_WHEN_OVER": "1",
    }

    # The last mirror, once the supervisor ended: logs, state and transcripts, no credential.
    assert (mirror / "logs" / "env.txt").is_file()
    assert (mirror / "run.json").is_file() and (mirror / "bin" / "instruction.md").is_file()
    assert (mirror / "home" / ".claude" / "projects" / "session.jsonl").is_file()
    assert not (mirror / "home" / ".arx").exists()


@pytest.mark.skipif(not docker_available(), reason="needs Docker")
def test_the_watchdog_kills_the_agents_largest_process_over_the_task_limit(
    tmp_path: Path,
) -> None:
    arx = sandbox_folder(tmp_path, "exit 0\n")
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    script = (
        "echo 2048 > /tmp/usage; "
        "setpriv --reuid=65534 --regid=65534 --clear-groups sleep 300 & small=$!; "
        "setpriv --reuid=65534 --regid=65534 --clear-groups python3 -c "
        "'import time; b = bytearray(64 << 20); time.sleep(300)' & large=$!; "
        "sleep 1; "
        "ARX_MEMORY_USAGE_FILE=/tmp/usage ARX_MEMORY_TICK_SECONDS=0.2 "
        "bash /arx/bin/memory_watch.sh 1024 65534 & "
        "for i in $(seq 50); do kill -0 $large 2>/dev/null || break; sleep 0.1; done; "
        "echo 0 > /tmp/usage; sleep 3; "
        "kill -0 $large 2>/dev/null && echo large-alive || echo large-killed; "
        "kill -0 $small 2>/dev/null && echo small-alive || echo small-killed"
    )
    result = run_in_container(arx, mirror, script)
    assert "large-killed" in result.stdout and "small-alive" in result.stdout, result.stderr
    events = [json.loads(line) for line in (arx / "logs" / "agent.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "memory_kill"
    assert "killed python3" in events[0]["detail"]


@pytest.mark.skipif(not docker_available(), reason="needs Docker")
def test_the_archive_writes_each_part_with_its_size_and_hash_and_runs_again(
    tmp_path: Path,
) -> None:
    arx = sandbox_folder(tmp_path, "exit 0\n")
    (arx / "state" / "workdir").write_text("/app\n")
    (arx / "secrets").mkdir()
    (arx / "secrets" / "credential").write_text("secret\n")
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    record = {"run_dir": "/srv/arx/runs/r1"}
    excludes = ("secrets.env", "secrets")
    script = modal_runs.archive_commands(record, ["/app/model/"], excludes, workdir=True)
    setup = (
        "mkdir -p /srv/arx/runs /app/model && ln -s /arx /srv/arx/runs/r1 && "
        "echo weights > /app/model/w.bin && echo notes > /app/notes.txt && "
    )
    extra = ("-v", f"{bucket}:/archive")

    first = run_in_container(arx, tmp_path / "unused", setup + script, *extra)
    assert first.returncode == 0, first.stderr
    assert "wrote run.tar" in first.stdout and "wrote app.tar" in first.stdout
    rows = [line.split("\t") for line in (bucket / "MANIFEST.tsv").read_text().splitlines()]
    assert sorted(row[0] for row in rows) == ["app.tar", "artifacts.tar", "run.tar"]
    for name, size, digest in rows:
        assert int(size) == (bucket / name).stat().st_size
        assert digest == hashlib.sha256((bucket / name).read_bytes()).hexdigest()
    with tarfile.open(bucket / "run.tar") as archive:
        names = archive.getnames()
    assert "./run.json" in names and not any("secrets" in name for name in names)

    again = run_in_container(arx, tmp_path / "unused", setup + script, *extra)
    assert "already archived" in again.stdout

    # A try that stopped half-way: its last part has no manifest; the next try keeps the rest.
    for name in ("SHA256SUMS", "MANIFEST.tsv", "app.tar.manifest"):
        (bucket / name).unlink()
    third = run_in_container(arx, tmp_path / "unused", setup + script, *extra)
    assert third.returncode == 0, third.stderr
    assert "kept run.tar" in third.stdout and "wrote app.tar" in third.stdout
    assert (bucket / "SHA256SUMS").is_file()


def test_the_mirror_copies_transcripts_but_never_the_credential() -> None:
    agent = load_agent("claude-code")
    assert modal_runs.mirror_paths(agent) == [".claude/projects", ".claude.json"]
    leaky = replace(agent, sessions=(".arx/claude-token", ".arx", "sessions"), secrets=(".arx",))
    assert modal_runs.mirror_paths(leaky) == ["sessions"]
    conf = modal_runs.sandbox_conf(131072, "agent", ["a b", ".x"], ["a b/key"])
    assert "memory_limit_bytes=137438953472\n" in conf
    assert "mirror_paths=('a b' .x)\n" in conf
    assert "mirror_secrets=('a b/key')\n" in conf
    assert "mirror_secrets=()\n" in modal_runs.sandbox_conf(1, "agent", [".x"], [])


def test_a_credential_inside_a_session_folder_is_named_for_the_mirror_to_leave_out() -> None:
    # Claude's token is outside every session path; Codex keeps auth.json in the folder of its
    # sessions, and agy its token and its log (which names the account) beside its transcripts.
    assert modal_runs.mirror_secrets(load_agent("claude-code")) == []
    assert modal_runs.mirror_secrets(load_agent("codex")) == [".codex/auth.json"]
    assert modal_runs.mirror_secrets(load_agent("antigravity")) == [
        ".gemini/antigravity-cli/antigravity-oauth-token",
        ".gemini/antigravity-cli/log",
    ]
    for name in agent_names():
        agent = load_agent(name)
        copied = modal_runs.mirror_paths(agent)
        left_out = modal_runs.mirror_secrets(agent)
        for secret in agent.secrets:
            inside = any(secret.startswith(f"{path}/") for path in copied)
            assert secret not in copied and (secret in left_out) == inside, (name, secret)


@pytest.mark.skipif(not docker_available(), reason="needs Docker")
@pytest.mark.parametrize("name", agent_names())
def test_the_mirror_copies_no_adapters_credential(tmp_path: Path, name: str) -> None:
    """Every adapter's session paths as a run leaves them, each credential path a file: the
    mirror has the transcripts, with their modes and times, a link as a link, and no credential."""
    agent = load_agent(name)
    arx = sandbox_folder(tmp_path, "exit 0\n")
    home = arx / "home"
    for path in agent.secrets:
        (home / path).parent.mkdir(parents=True, exist_ok=True)
        (home / path).write_text("secret\n")
    kept = []
    for path in modal_runs.mirror_paths(agent):
        if (home / path).is_file() or path in agent.secrets:
            continue
        folder = home / path / "sessions" / "a b"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "log.jsonl").write_text("{}\n")
        (folder / "log.jsonl").chmod(0o640)
        os.utime(folder / "log.jsonl", (1_700_000_000, 1_700_000_000))
        (folder / "latest").symlink_to("log.jsonl")
        kept.append(f"{path}/sessions/a b")
    conf = modal_runs.sandbox_conf(
        1024, "nobody", modal_runs.mirror_paths(agent), modal_runs.mirror_secrets(agent)
    )
    (arx / "sandbox.conf").write_text(conf)
    mirror = tmp_path / "mirror"
    mirror.mkdir()

    result = run_in_container(arx, mirror, "bash /arx/bin/modal_start.sh")
    assert result.returncode == 0, result.stderr

    assert kept, name
    for folder in kept:
        copy = mirror / "home" / folder / "log.jsonl"
        assert copy.read_text() == "{}\n", folder
        assert copy.stat().st_mode & 0o777 == 0o640 and int(copy.stat().st_mtime) == 1_700_000_000
        assert (mirror / "home" / folder / "latest").is_symlink()
    for path in agent.secrets:
        assert not (mirror / "home" / path).exists(), path
    files = [path for path in mirror.rglob("*") if path.is_file() and not path.is_symlink()]
    assert not [str(path) for path in files if path.read_text() == "secret\n"]


def test_tasks_and_requests_a_sandbox_would_run_differently_are_refused() -> None:
    golden = load_task(GOLDEN_TASK)
    unlimited = replace(golden, environment=replace(golden.environment, memory_mb=None))
    with pytest.raises(ValueError, match="no \\[environment\\] cpus or memory_mb"):
        modal_runs.check_task(unlimited, "claude-code")

    from arx.runs import RunExtra

    for fields in (
        {"extras": (RunExtra(instruction="x"),)},
        {"instance_type": "p5.4xlarge"},
        {"spot": True},
    ):
        with pytest.raises(ValueError):
            modal_runs.check_request(RunRequest(task_dir=GOLDEN_TASK, box="modal", **fields))
    modal_runs.check_request(RunRequest(task_dir=GOLDEN_TASK, box="modal"))


def test_a_cpu_task_runs_as_a_gpu_task_does_without_the_gpu_and_in_its_class_region() -> None:
    golden = load_task(GOLDEN_TASK)
    cpu_only = replace(
        golden,
        environment=replace(golden.environment, cpus=8, memory_mb=32768, gpus=0, gpu_types=()),
    )
    modal_runs.check_task(cpu_only, "claude-code")
    host = host_class_for(cpu_only)
    agent = load_agent("claude-code")
    allowed = ("api.anthropic.com", "judge.example.modal.run")
    spec = modal_runs.sandbox_spec(cpu_only, host, "x", "r", 3600, allowed, agent, MODAL)
    assert (spec.cores, spec.memory_mb, spec.gpu, spec.region) == (8, 32768, None, "ap-south")
    assert spec.allowlist == allowed
    assert spec.tags["arx-host-class"] == "cpu-milan"


def test_a_real_gcp_milan_cpu_host_is_of_the_cpu_class_and_genoa_is_not() -> None:
    assert rejections(CPU_MILAN_PRINT, CPU_MILAN, cores=8, memory_mb=32768, gpus=0) == []
    reasons = rejections(GENOA_AZURE, CPU_MILAN, cores=8, memory_mb=32768, gpus=0)
    assert "CPU AuthenticAMD/25/17, not AuthenticAMD/25/1" in reasons
    assert "CPU has avx512f" in reasons
    assert "cloud AZURE, not GCP" in reasons


def test_a_real_l4_host_is_of_the_l4_class_and_a_gpu_less_one_is_not() -> None:
    memory = int(L4_PRINT["memory_max"]) // (1024 * 1024)
    cores = L4_PRINT["nproc"]
    assert rejections(L4_PRINT, L4, cores=cores, memory_mb=memory, gpus=1) == []
    assert "0 GPUs, not 1" in rejections(CPU_MILAN_PRINT, L4, cores=8, memory_mb=32768, gpus=1)
    reasons = rejections(L4_CASCADE, L4, cores=3, memory_mb=16384, gpus=1)
    assert "CPU GenuineIntel/6/85, not AuthenticAMD/25/1" in reasons
    assert "GPU 0 driver_version 610.57.04, not 620.70.06" in reasons


def test_the_milan_classes_ask_for_aws() -> None:
    reasons = rejections(SAPPHIRE, H100, cores=12, memory_mb=131072, gpus=1)
    assert "cloud OCI, not AWS" in reasons


def test_the_record_names_the_dev_shm_difference() -> None:
    result = modal_runs.GateResult(FakeSandbox(7), MILAN, [])
    image = registry.RegistryImage("repo", "t-1", "sha256:abc")
    record = modal_runs.modal_record(golden_spec(), H100, image, result, {}, dry_run=True)
    assert record["known_differences"]["dev_shm_gb"] == MILAN["shm_gb"]
    assert record["sandbox_memory_mb"] == 131072 + modal_runs.MEMORY_HEADROOM_MB


def test_a_pull_can_leave_out_large_files(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    (sandbox / "logs").mkdir(parents=True)
    (sandbox / "logs" / "agent.jsonl").write_text("{}\n")
    (sandbox / "logs" / "big.bin").write_bytes(b"x" * 100_000)
    pulled = tmp_path / "pulled"
    LocalModalBox(sandbox).download(str(sandbox), pulled, max_file_bytes=50_000)
    assert (pulled / "logs" / "agent.jsonl").is_file()
    assert not (pulled / "logs" / "big.bin").exists()


def test_the_modal_profile_reaches_this_process_and_its_commands(monkeypatch) -> None:
    from arx.settings import apply_modal_profile

    monkeypatch.delenv("MODAL_PROFILE", raising=False)
    apply_modal_profile(Settings(modal_profile="someone"))
    import os

    assert os.environ["MODAL_PROFILE"] == "someone"
    monkeypatch.delenv("MODAL_PROFILE")
