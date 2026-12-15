"""Runs in Modal sandboxes (`arx run --box modal`): one sandbox per run, of the task's host class.

A run here is the run an EC2 box gives, made in a sandbox instead of a Compose project:

    image       the task's environment image, built by Modal from the task's Dockerfile
                (modal_images.py, `[modal] image_source = "build"`, the default) and started by
                its image id, or built as for EC2 and pushed to the registry (registry.py,
                image_source "registry") and started by digest; either way its files are checked
                once per image against the build's (content_manifest.py), and the supervisor gets
                the image's own environment (the registry's config, or dockerfile_config.py)
    limits      the task's cpus as cores of the host class (modal_hosts.py), a hard limit; the
                task's memory kept by a watchdog (memory_watch.sh) inside a sandbox given
                MEMORY_HEADROOM_MB more, since Modal ends a whole sandbox at its limit and gVisor
                gives no cgroup of arx's own; the task's GPUs, if any, the region pinned (the
                class's, else [modal] region), Modal's longest timeout (the supervisor ends the
                sandbox when the run is over)
    network     none but the model API's host and the run's judge, by name (TLS), in place of
                the proxy sidecar; a task with public network has no limit
    files       the run directory at /arx as the main container has it (modal_box.py), the
                agent's CLI from a volume at /arx/tools, the task's models at their places
                under /arx/models (models.modal_mounts), each read-only
    supervisor  supervise.sh, unchanged, started with the image's environment and the run's
                (modal_start.sh); it ends with the run (ARX_EXIT_WHEN_OVER), and so does the
                sandbox, whose exit snapshot then keeps the run's files
    mirror      the run's logs, state and session transcripts, copied every MIRROR_SECONDS to
                the run's folder of the mirror volume (mirror.sh), which `arx status`, `logs` and
                `pull` read when a sandbox left no exit snapshot

Before the run starts, the host gate reads each new sandbox (fingerprint.py) and ends the ones
that are not of the class, up to [modal] gate_tries. A sandbox waits for /arx/start before it
starts the supervisor, so a sandbox the gate refuses, or a dry run's, never runs an agent.

The credential is the file /arx/secrets/credential, root's, read by the supervisor at the start
of each session, as on a box.
"""

from __future__ import annotations

import hashlib
import shlex
import sys
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from arx.agents import ORACLE, Agent, load_agent
from arx.agents.credentials import Credential
from arx.box import Box, connect_box
from arx.compose import TOOLS_DIR, RunPlan, command_links, main_environment
from arx.dockerfile_config import dockerfile_config
from arx.judges import ensure_modal_judge
from arx.modal_box import SANDBOX_RUN_DIR, ModalBox, run_dir_of
from arx.modal_hosts import (
    BENCHMARK_IMAGE,
    BENCHMARK_MOUNT,
    HostClass,
    benchmark_python_argv,
    host_class_for,
    parse_fingerprint,
    rejections,
    sandbox_cores,
    summary,
)
from arx.modal_images import IMAGE_SETUP, BuiltImage, ensure_built_image
from arx.models import CONTAINER_HOME, ensure_modal_models, modal_mounts
from arx.registry import (
    MANIFEST_IN_CONTAINER,
    RegistryImage,
    content_manifest,
    image_config,
    image_differences,
    load_image,
    manifest_digest,
    manifest_path,
    mark_verified,
    push_task_image,
    registry_image,
    save_image,
    special_modes,
)
from arx.settings import (
    ModalSettings,
    Settings,
    load_record,
    modal_env,
    record_lock,
    save_record,
)
from arx.task import Task

if TYPE_CHECKING:
    import modal

    from arx.runs import RunRequest

# The image a run starts from: built by Modal, or pushed to the registry ([modal] image_source).
TaskImage = BuiltImage | RegistryImage

BOX_FILES_DIR = Path(__file__).parent / "box_files"
FINGERPRINT_SCRIPT = BOX_FILES_DIR / "fingerprint.py"
MANIFEST_SCRIPT = BOX_FILES_DIR / "content_manifest.py"
START_SCRIPT = BOX_FILES_DIR / "modal_start.sh"
SANDBOX_SCRIPTS = ("modal_start.sh", "memory_watch.sh", "mirror.sh")

# The sandbox's entrypoint waits this long for /arx/start, then exits: a sandbox whose launch was
# given up never runs anything, and ends on its own.
START_FILE = f"{SANDBOX_RUN_DIR}/start"
START_WAIT_SECONDS = 1800
ENTRYPOINT = (
    "bash",
    "-c",
    f"for second in $(seq {START_WAIT_SECONDS}); do "
    f"if [ -e {START_FILE} ]; then echo $$ > {SANDBOX_RUN_DIR}/supervisor.pid; "
    f"exec bash {SANDBOX_RUN_DIR}/bin/modal_start.sh; fi; sleep 1; done; exit 3",
)

# Variables that set how many threads a library starts, which an image may set to its task's cpus
# (image_environment).
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

# Every run's sandbox has Modal's longest timeout: the supervisor ends it when the run is over,
# and the clock stops while sessions wait out an outage, so a budget says little of the wall time.
MAX_TIMEOUT_SECONDS = 24 * 3600

# The sandbox's memory above the task's limit, which memory_watch.sh keeps: room for the watchdog
# to kill the agent's largest process (it reads the usage every 0.5 s; a probe allocated about
# 5 GiB/s) before Modal would end the sandbox.
MEMORY_HEADROOM_MB = 16 * 1024

# How long the fingerprint may take before the sandbox is refused as unreadable.
FINGERPRINT_SECONDS = 180

# The run's folder of the mirror volume, root's, and how often mirror.sh copies to it.
MIRROR_MOUNT = "/arx-mirror"
MIRROR_SECONDS = 180

# What modal_start.sh reads to start the watchdog and the mirror (shell assignments).
SANDBOX_CONF = f"{SANDBOX_RUN_DIR}/sandbox.conf"

# Files of an image that a GPU sandbox's runtime rewrites: the NVIDIA runtime adds the driver's
# libraries and runs ldconfig again, as EC2's container toolkit does in a container. What the
# runtime adds (its init, the driver) is recorded, not refused: it adds to the image, and changes
# none of the image's own files.
RUNTIME_MODIFIED = ("/etc/ld.so.cache", "/var/cache/ldconfig/aux-cache")

# A reader sandbox (of a run's exit snapshot, or of its mirror) lives at most this long, long
# enough for a large pull or archive, and ends sooner once nothing has run in it for
# READER_IDLE_SECONDS; arx ends it itself after a pull, a settle or an archive.
READER_SECONDS = 4 * 3600
READER_IDLE_SECONDS = 15 * 60
READER_CPU = 2
READER_MEMORY_MB = 8192

# Where `arx archive` mounts its bucket in a reader sandbox.
ARCHIVE_MOUNT = "/archive"

# What a dry run shows of a prepared sandbox, as the agent sees it, read through modal_start.sh's
# attach (the agent's user and environment). Variables are shown by name, since the environment
# holds the run's secrets, except a few that say how the run is set up.
SHOWN_VARIABLES = (
    "PATH",
    "PYTHONPATH",
    "HOME",
    "USER",
    "HF_HOME",
    "ARX_EXIT_WHEN_OVER",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)
DRY_RUN_CHECKS = f"""
echo "agent: $(id) in $(pwd)"
echo "pid 1: $(tr '\\0' ' ' < /proc/1/cmdline | cut -c1-80)"
echo "cpus $(nproc --all) (nproc $(nproc)), $(grep MemTotal /proc/meminfo)"
nvidia-smi -L 2>/dev/null || echo "no GPU"
env | cut -d= -f1 | sort | tr '\\n' ' '; echo
for name in {" ".join(SHOWN_VARIABLES)}; do echo "$name=${{!name}}"; done
ls -l /usr/local/bin | grep -- '->' | sed 's/.* \\([^ ]* -> .*\\)/\\1/'
clock
stat -c '%a %U %n' /app /tmp /arx /arx/bin /arx/secrets /arx/tools/claude
touch /arx/bin/x 2>/dev/null && echo "/arx/bin writable" || echo "/arx/bin not writable"
touch /tmp/x && rm /tmp/x && echo "/tmp writable"
ls /arx/secrets > /dev/null 2>&1 && echo "secrets readable" || echo "secrets not readable"
ls /arx/models/hf/hub 2>/dev/null
[ -d /arx/models/hf/hub ] && touch /arx/models/hf/hub/.x 2>&1 | sed 's/^.*: /models: /'
python3 - <<'PYTHON'
import socket, ssl, urllib.parse, os
for url in ("https://api.anthropic.com/", os.environ["ARX_JUDGE_URL"], "https://pypi.org/"):
    host = urllib.parse.urlparse(url).hostname
    try:
        with socket.create_connection((host, 443), timeout=10) as raw:
            ssl.create_default_context().wrap_socket(raw, server_hostname=host).close()
        print("reachable", host)
    except OSError as error:
        print("blocked", host, type(error).__name__)
PYTHON
"""


@dataclass(frozen=True)
class VolumeMount:
    """One folder of a volume, mounted read-only unless said otherwise."""

    volume: str
    sub_path: str
    read_only: bool = True


@dataclass(frozen=True)
class SandboxSpec:
    """Everything a run's sandbox is created with."""

    name: str

    # The image a run starts from: a Modal image id (image_source "build") or a registry
    # reference by digest (image_source "registry").
    image: str
    image_source: str
    cores: int

    # The task's memory limit (memory_watch.sh keeps it), and the sandbox's, with the headroom.
    memory_mb: int
    sandbox_memory_mb: int
    gpu: str | None
    region: str
    timeout_seconds: int

    # The hosts the sandbox may reach (TLS, by name); None leaves its network open.
    allowlist: tuple[str, ...] | None
    mounts: dict[str, VolumeMount] = field(default_factory=dict)
    workdir: str | None = None
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class GateResult:
    """The sandbox the gate accepted, its fingerprint, and every one it ended and why."""

    sandbox: Any
    fingerprint: dict
    rejected: list[dict]


def check_task(task: Task, agent_kind: str) -> None:
    """Refuse what a sandbox cannot give the task as a box does: sidecar containers, or a box
    judge (which grades through Docker). A CPU task runs as a GPU task does, in a standard sandbox
    with the allowlist in place of the proxy sidecar."""
    if task.compose_file:
        raise ValueError(
            f"{task.name} has its own docker-compose.yaml; Modal runs have no sidecars"
        )
    if task.judge.location != "modal":
        raise ValueError(f"{task.name} grades on its box; Modal runs need a Modal judge")
    if agent_kind == ORACLE:
        raise ValueError("Modal runs are for agents; run the oracle on a box")
    if not task.environment.cpus or not task.environment.memory_mb:
        raise ValueError(
            f"{task.name} sets no [environment] cpus or memory_mb: an EC2 run then has no limit, "
            "and a sandbox needs both, so the task has to say them"
        )


def check_request(request: RunRequest) -> None:
    """Refuse what a request asks that a Modal run would leave undone: a launcher's extras (more
    compose files, more instruction text) and an EC2 instance type or spot market."""
    if request.extras:
        raise ValueError("Modal runs take no extras (compose files or instruction text)")
    if request.instance_type or request.spot:
        raise ValueError("--instance and --spot are for EC2 boxes, not --box modal")


def sandbox_spec(
    task: Task,
    host: HostClass,
    image: str,
    run: str,
    budget_seconds: int,
    allowed_hosts: tuple[str, ...],
    agent: Agent,
    modal: ModalSettings,
    workdir: str | None = None,
) -> SandboxSpec:
    """The sandbox of one run: the task's limits on its class, its model and the agent's CLI
    mounted read-only, the run's mirror folder writable, and the network the task's mode allows.
    `workdir` is the image's WORKDIR, where the entrypoint starts; the task's own workdir is the
    supervisor's (ARX_WORKDIR), made by prepare_commands when the image lacks it."""
    gpus = task.environment.gpus
    gpu = None
    if gpus:
        gpu = host.gpu_request if gpus == 1 else f"{host.gpu_request}:{gpus}"

    mounts = {
        TOOLS_DIR: VolumeMount(modal.tools_volume, agent.tools_name),
        **{
            path: VolumeMount(volume, folder)
            for path, (volume, folder) in modal_mounts(task.models).items()
        },
        MIRROR_MOUNT: VolumeMount(modal.mirror_volume, run, read_only=False),
    }
    allowlist = None if task.agent_network_mode == "public" else tuple(dict.fromkeys(allowed_hosts))
    memory_mb = task.environment.memory_mb or 0
    return SandboxSpec(
        name=run,
        image=image,
        image_source=modal.image_source,
        cores=sandbox_cores(task, host),
        memory_mb=memory_mb,
        sandbox_memory_mb=memory_mb + MEMORY_HEADROOM_MB,
        gpu=gpu,
        region=host.region or modal.region,
        timeout_seconds=MAX_TIMEOUT_SECONDS,
        allowlist=allowlist,
        mounts=mounts,
        workdir=workdir,
        tags={"arx-run": run, "arx-task": task.name, "arx-host-class": host.name},
    )


def create_sandbox(spec: SandboxSpec, modal_settings: ModalSettings, attempt: int) -> modal.Sandbox:
    """A sandbox of the spec, waiting for /arx/start (ENTRYPOINT), with its exit snapshot on. The
    image's own entrypoint is cleared (IMAGE_SETUP: in a built image already, and added to a
    registry image here), so ENTRYPOINT is the sandbox's first process."""
    import modal

    app = modal.App.lookup(modal_settings.app, create_if_missing=True)
    if spec.image_source == "build":
        image = modal.Image.from_id(spec.image)
    else:
        image = modal.Image.from_aws_ecr(
            spec.image,
            secret=modal.Secret.from_name(modal_settings.registry_secret),
            setup_dockerfile_commands=list(IMAGE_SETUP),
        )
    volumes = {
        path: modal.Volume.from_name(mount.volume, create_if_missing=True).with_mount_options(
            read_only=mount.read_only,
            sub_path=mount.sub_path,
        )
        for path, mount in spec.mounts.items()
    }
    network = {}
    if spec.allowlist is not None:
        network["outbound_domain_allowlist"] = list(spec.allowlist)
    return modal.Sandbox.create(
        *ENTRYPOINT,
        app=app,
        name=f"{spec.name}-{attempt}",
        tags=spec.tags,
        image=image,
        cpu=(spec.cores, spec.cores),
        memory=(spec.sandbox_memory_mb, spec.sandbox_memory_mb),
        gpu=spec.gpu,
        region=spec.region,
        timeout=spec.timeout_seconds,
        workdir=spec.workdir,
        volumes=volumes,
        experimental_options={"enable_exit_snapshot": True},
        **network,
    )


def benchmark_image(modal_settings: ModalSettings) -> modal.Image:
    """The benchmark interpreter's image (modal_hosts.BENCHMARK_IMAGE), built once so it can be
    mounted into each sandbox the gate reads."""
    import modal

    app = modal.App.lookup(modal_settings.app, create_if_missing=True)
    image = modal.Image.from_registry(BENCHMARK_IMAGE)
    image.build(app)
    return image


def read_fingerprint(sandbox: Any, bench: modal.Image) -> dict:
    """fingerprint.py run as root in the sandbox, before anything else runs there, on the
    benchmark interpreter (`bench`, from benchmark_image), mounted for it and taken away after."""
    import modal

    sandbox.mount_image(BENCHMARK_MOUNT, bench)
    try:
        argv = [*benchmark_python_argv(), "-c", FINGERPRINT_SCRIPT.read_text()]
        process = sandbox.exec(*argv, timeout=FINGERPRINT_SECONDS)
        output = process.stdout.read()
        errors = process.stderr.read()
        code = process.wait()
    except (modal.exception.TimeoutError, modal.exception.SandboxTerminatedError) as error:
        raise RuntimeError(f"the fingerprint did not finish: {type(error).__name__}") from error
    else:
        if code != 0:
            raise RuntimeError(f"the fingerprint failed ({code}): {errors.strip()[-500:]}")
    finally:
        sandbox.unmount_image(BENCHMARK_MOUNT)
        sandbox.exec("rmdir", BENCHMARK_MOUNT).wait()
    return parse_fingerprint(output)


def no_capacity(error: BaseException) -> bool:
    """Whether the error is Modal giving up on placing a sandbox for lack of capacity (raised
    after about 20 minutes, seen for L4), which another try may get past: Modal's
    ResourceExhaustedError, or its wording where the error comes wrapped in another type."""
    from modal.exception import ResourceExhaustedError

    exhausted = isinstance(error, ResourceExhaustedError)
    return exhausted or "insufficient capacity" in str(error).lower()


def gate(
    spec: SandboxSpec,
    host: HostClass,
    gpus: int,
    tries: int,
    create: Callable[[int], Any],
    fingerprint_of: Callable[[Any], dict],
) -> GateResult:
    """A sandbox of the spec on a host of the class: each new one is read and, when it is not of
    the class, ended and another tried, `tries` times in all. Raises when none was. A sandbox
    whose fingerprint fails to run or to parse is refused like a host of another class; any other
    error is arx's own, and ends the sandbox and the gate at once. Modal finding no room for the
    sandbox (no_capacity), on creating it or on its first exec, counts as a try refused too."""
    rejected = []
    for attempt in range(1, tries + 1):
        started = time.monotonic()
        sandbox = None
        try:
            sandbox = create(attempt)
            fingerprint = fingerprint_of(sandbox)
            reasons = rejections(fingerprint, host, spec.cores, spec.sandbox_memory_mb, gpus)
        except (RuntimeError, ValueError, TimeoutError) as error:
            if sandbox is None:
                raise
            fingerprint, reasons = {}, [f"could not be read: {error}"]
        except Exception as error:
            if not no_capacity(error):
                if sandbox is not None:
                    sandbox.terminate()
                raise
            fingerprint, reasons = {}, [f"no capacity: {error}"]
        except BaseException:
            if sandbox is not None:
                sandbox.terminate()
            raise
        seconds = round(time.monotonic() - started, 1)
        if not reasons:
            print(f"host gate: try {attempt} accepted in {seconds} s: {summary(fingerprint)}")
            return GateResult(sandbox, fingerprint, rejected)

        print(f"host gate: try {attempt} refused in {seconds} s: {'; '.join(reasons)}")
        rejected.append(
            {
                "attempt": attempt,
                "sandbox": sandbox.object_id if sandbox is not None else None,
                "seconds": seconds,
                "reasons": reasons,
                "fingerprint": fingerprint,
            }
        )
        if sandbox is not None:
            sandbox.terminate()
    raise RuntimeError(
        f"no sandbox of host class {host.name} in {tries} tries; the last was refused for: "
        f"{'; '.join(rejected[-1]['reasons'])}"
    )


def image_environment(config: dict, task_cpus: float | None = None, cores: int = 0) -> list[str]:
    """The image's own ENV, as Docker gives it to a container of the image, except a thread count
    (THREAD_VARIABLES) the image sets to the task's cpus: on EC2 that is one thread per vCPU the
    box gives, so here it is one per core the sandbox has (`cores`, which the host class scales
    from the cpus). Any other value (1, say) is the image's choice and stays."""
    lines = [line for line in config.get("Env") or [] if "=" in line]
    if not task_cpus or not cores:
        return lines

    result = []
    for line in lines:
        name, _, value = line.partition("=")
        if name in THREAD_VARIABLES and value.strip() == f"{task_cpus:g}":
            line = f"{name}={cores}"
        result.append(line)
    return result


def run_environment(plan: RunPlan) -> dict[str, str]:
    """What the run sets on top of the image's environment: main_environment, as an EC2 run's
    main container has it but with no proxy (the sandbox's allowlist is its network), and the
    flag that ends the supervisor when the run is over."""
    return {**main_environment(plan), "ARX_EXIT_WHEN_OVER": "1"}


def env_lines(values: dict[str, str] | list[str]) -> str:
    """KEY=VALUE lines for modal_start.sh, which reads one variable a line."""
    lines = (
        values if isinstance(values, list) else [f"{key}={value}" for key, value in values.items()]
    )
    for line in lines:
        if "\n" in line:
            raise ValueError(f"{line.split('=', 1)[0]} has a newline, which one line cannot hold")
    return "".join(f"{line}\n" for line in lines)


def prepare_commands(run: str, workdir: str | None) -> str:
    """Root's first commands in an accepted sandbox: the run directory at /arx and its box path,
    a /tmp anyone may write to, and the task's workdir when the image lacks it, as Docker gives a
    container. The mirror folder is root's alone."""
    commands = [
        run_dir_link_command(run),
        "chmod 1777 /tmp",
        f"chmod 700 {MIRROR_MOUNT}/",
    ]
    if workdir:
        commands.append(f"mkdir -p {shlex.quote(workdir)}")
    return " && ".join(commands)


def run_dir_link_command(run: str) -> str:
    """The run directory at /arx, and the box path that links to it."""
    run_dir = shlex.quote(run_dir_of(run))
    return f"mkdir -p {SANDBOX_RUN_DIR} $(dirname {run_dir}) && ln -sfn {SANDBOX_RUN_DIR} {run_dir}"


def sandbox_conf(
    memory_mb: int, agent_user: str, mirror_paths: list[str], mirror_secrets: list[str]
) -> str:
    """The settings modal_start.sh sources: the task's memory limit for memory_watch.sh, the
    agent's user, what mirror.sh copies from the agent's home and what it leaves out of that."""
    paths = " ".join(shlex.quote(path) for path in mirror_paths)
    secrets = " ".join(shlex.quote(path) for path in mirror_secrets)
    return (
        f"memory_limit_bytes={memory_mb * 1024 * 1024}\n"
        f"agent_user={shlex.quote(agent_user)}\n"
        f"mirror_seconds={MIRROR_SECONDS}\n"
        f"mirror_paths=({paths})\n"
        f"mirror_secrets=({secrets})\n"
    )


def mirror_paths(agent: Agent) -> list[str]:
    """The agent's session files under its home, which hold its transcripts, without any path
    the adapter names as its credential's (Agent.secrets) or inside one. A credential inside a
    session folder (Codex's auth.json in .codex) is left out by mirror_secrets."""
    secret = tuple(path.rstrip("/") for path in agent.secrets)
    return [
        path
        for path in agent.sessions
        if not any(path == item or path.startswith(f"{item}/") for item in secret)
    ]


def mirror_secrets(agent: Agent) -> list[str]:
    """The adapter's credential paths (Agent.secrets) that sit inside a session folder the mirror
    copies: mirror.sh copies the folder without them."""
    copied = tuple(path.rstrip("/") for path in mirror_paths(agent))
    return [
        path.rstrip("/")
        for path in agent.secrets
        if any(path.rstrip("/").startswith(f"{item}/") for item in copied)
    ]


def link_commands(task: Task) -> str:
    """arx's commands on the agent's PATH: links to the run's bin/, where EC2 mounts each one."""
    links = [
        f"ln -sfn {shlex.quote(f'{SANDBOX_RUN_DIR}/bin/{source}')} {shlex.quote(target)}"
        for source, target in command_links(task)
    ]
    return " && ".join(["mkdir -p /usr/local/bin", *links])


def tools_check_command() -> str:
    """The agent's CLI as installed (install_agent_tools): its version, and every file's sha256
    against the list made at install."""
    return f"cat {TOOLS_DIR}/VERSION && cd {TOOLS_DIR} && sha256sum --quiet -c .arx-sha256"


def build_manifest(image: TaskImage) -> tuple[dict, str]:
    """This machine's record of the image and its build's manifest."""
    record = load_image(image.tag)
    if record is None:
        raise RuntimeError(
            f"no build manifest of {image.tag} on this machine: building the image records one "
            '(image_source "build"), or pushing it with --build-box (image_source "registry")'
        )
    return record, manifest_path(image.tag).read_text()


def restore_modes_command(modes: list[tuple[str, str]]) -> str:
    """Set each path's mode as the build made it, then name any that did not take."""
    if not modes:
        return "true"
    sets = " && ".join(f"chmod {mode} {shlex.quote(path)}" for path, mode in modes)
    checks = " ; ".join(
        f'[ "$(stat -c %a {shlex.quote(path)})" = {mode} ] || echo {shlex.quote(path)}'
        for path, mode in modes
    )
    return f"{sets} ; {checks}"


def restore_modes(box: ModalBox, manifest: str) -> int:
    """The setuid, setgid and sticky bits of the image (a GPU sandbox clears them: /app's sticky
    bit, which keeps the agent from removing what the task gave it, among them), set again. Stops
    the run when one does not take. Returns how many were set."""
    modes = special_modes(manifest)
    left = box.run(restore_modes_command(modes)).stdout.split()
    if left:
        raise RuntimeError(f"these paths would not take their image's mode: {', '.join(left)}")
    return len(modes)


def verify_image(box: ModalBox, image: TaskImage) -> dict:
    """The sandbox's files against the build's manifest, once per image (after restore_modes):
    every file of the build must be there as the build made it, but for what the runtime
    rewrites (RUNTIME_MODIFIED). Returns what run.json records of it."""
    record, expected = build_manifest(image)
    if record.get("verified_in"):
        return {"manifest_sha256": record["manifest_sha256"], "verified_in": record["verified_in"]}

    print(f"checking the sandbox's copy of {image.tag} against the build (once per image)")
    box.write_file(MANIFEST_IN_CONTAINER, MANIFEST_SCRIPT.read_text())
    found = box.run(f"python3 -I {MANIFEST_IN_CONTAINER} && rm -f {MANIFEST_IN_CONTAINER}").stdout
    problems, added = image_differences(expected, found, RUNTIME_MODIFIED)
    if problems:
        shown = "\n".join(problems[:20])
        raise RuntimeError(
            f"the sandbox's {image.tag} differs from the build in {len(problems)} files:\n{shown}"
        )
    print(
        f"{image.tag}: every file as built; the runtime added {len(added)} (its init, the driver)"
    )
    mark_verified(image.tag, box.sandbox_id)
    return {
        "manifest_sha256": record["manifest_sha256"],
        "verified_in": box.sandbox_id,
        "runtime_added": len(added),
    }


def ensure_image(task: Task, settings: Settings, build_box: str | None) -> RegistryImage:
    """The task's image in the registry with its build manifest on this machine: built and
    pushed on the build box when the registry lacks it, and its manifest read there (from the
    pushed digest) when only this machine lacks that."""
    modal = settings.modal
    image = registry_image(task, modal)
    if image is not None and load_image(image.tag) is not None:
        return image

    box_name = build_box or modal.build_box
    if not box_name:
        missing = "is not in the registry" if image is None else "has no build manifest here"
        raise ValueError(f"{task.name}'s image {missing}: give --build-box <box> to build it")
    box = connect_box(settings, box_name)
    pushed = push_task_image(box, task, modal)
    manifest_text = content_manifest(box, local_or_pulled(box, task, pushed, modal))
    save_image(pushed, manifest_text)
    print(f"{pushed.tag}: build manifest {manifest_digest(manifest_text)}")
    return pushed


def task_image(task: Task, settings: Settings, build_box: str | None) -> tuple[TaskImage, dict]:
    """The run's image and its own settings (Env, User, WorkingDir), by [modal] image_source:
    built on Modal with its settings computed from the Dockerfile, or pushed to the registry with
    its settings read from the registry."""
    if settings.modal.image_source == "build":
        if build_box:
            raise ValueError(
                '--build-box is for [modal] image_source = "registry"; with "build" (the '
                "default) Modal builds the image itself"
            )
        image = ensure_built_image(task, settings)
        return image, dockerfile_config(task.environment_dir / "Dockerfile")
    pushed = ensure_image(task, settings, build_box)
    return pushed, image_config(settings.modal, pushed.digest)


def local_or_pulled(box: Box, task: Task, image: RegistryImage, modal: ModalSettings) -> str:
    """The pushed image on the build box: the local build when it is the pushed digest, else the
    digest pulled from the registry."""
    from arx.registry import docker_login

    local = f"arx-{task.name}-environment:{task.environment_hash}"
    found = box.run(f"docker image inspect -f '{{{{.Id}}}}' {shlex.quote(local)}", check=False)
    if found.returncode == 0 and found.stdout.strip() == image.digest:
        return local
    registry = image.repository.split("/", 1)[0]
    docker_login(box, modal, registry)
    try:
        box.run(f"docker pull -q {shlex.quote(image.reference)}")
    finally:
        box.run(f"docker logout {shlex.quote(registry)}", check=False)
    return image.reference


def start_modal_runs(request: RunRequest, settings: Settings) -> list[str]:
    """Start the request's rollouts, each in a sandbox of its own (the module's docstring).
    With `dry_run`, each sandbox is gated and prepared, then ended before its agent starts."""
    from arx.runs import (
        instruction_for_run,
        load_agent_secrets,
        new_run_id,
        request_task,
        run_credential,
        run_record,
    )

    use_modal_profile(settings)
    check_request(request)
    task = request_task(request)
    check_task(task, request.agent_kind)
    agent = load_agent(request.agent_kind)
    host = host_class_for(task, request.host_class)
    budget_seconds = int(request.hours * 3600) if request.hours else int(task.agent_timeout_sec)
    agent_secrets = load_agent_secrets(request, agent)

    # A dry run starts no agent, so it needs no sign-in.
    credential = None
    if not request.dry_run:
        credential = run_credential(request, agent, agent_secrets, budget_seconds)

    judge = ensure_modal_judge(task, settings)
    ensure_modal_models(task, settings)
    image, config = task_image(task, settings, request.build_box)
    tools = ensure_agent_tools(agent, settings.modal)
    bench = benchmark_image(settings.modal)
    agent_user = task.agent_user or config.get("User") or "root"
    model = request.model.removeprefix("anthropic/") if request.model else None
    judge_host = urllib.parse.urlparse(judge["url"]).hostname
    allowed_hosts = (*task.agent_allowed_hosts, *agent.model_hosts(agent_secrets), judge_host)

    launch = request.launch or new_run_id(task.name)
    run_ids = []
    for _ in range(request.rollouts):
        run = new_run_id(task.name)
        spec = sandbox_spec(
            task,
            host,
            image.reference,
            run,
            budget_seconds,
            allowed_hosts,
            agent,
            settings.modal,
            workdir=config.get("WorkingDir") or None,
        )
        print(
            f"{run}: {spec.cores} cores, {spec.memory_mb} MiB, {spec.gpu or 'no GPU'} in "
            f"{spec.region}, host class {host.name}"
        )
        result = gate(
            spec,
            host,
            task.environment.gpus,
            settings.modal.gate_tries,
            lambda attempt, spec=spec: create_sandbox(spec, settings.modal, attempt),
            lambda sandbox: read_fingerprint(sandbox, bench),
        )
        box = ModalBox(run, result.sandbox.object_id, live=True, env=modal_env(settings))
        try:
            plan = RunPlan(
                run=run,
                agent="a1",
                task=task,
                box_name=box.name,
                run_dir=run_dir_of(run),
                task_dir="",
                environment_image=image.reference,
                agent_kind=request.agent_kind,
                model=model,
                agent_user=agent_user,
                budget_seconds=budget_seconds,
                agent_gpus=tuple(range(task.environment.gpus)),
                cpus=float(spec.cores),
                memory_mb=spec.memory_mb,
                network_mode=task.agent_network_mode,
                allowed_hosts=allowed_hosts,
                judge_url=judge["url"],
                agent_tools=TOOLS_DIR,
                agent_env=agent.env,
                models_dir=CONTAINER_HOME if task.models else None,
            )
            record = run_record(plan, launch, judge, spec.region)
            record.update(
                modal_record(
                    spec=spec,
                    host=host,
                    image=image,
                    result=result,
                    tools=tools,
                    dry_run=request.dry_run,
                )
            )
            record["credential"] = credential.label if credential else None
            record["agent_version"] = tools["version"]
            prepare_run(
                box,
                plan,
                record,
                agent,
                image,
                config,
                agent_secrets,
                credential,
                judge,
                instruction_for_run(task.instruction_path.read_text(), budget_seconds),
            )
        except BaseException:
            result.sandbox.terminate()
            raise

        if request.dry_run:
            print(f"{run}: dry run, gated and prepared; the agent's view of it:")
            print(dry_run_view(box, agent_user), end="")
            print(f"{run}: ending sandbox {box.sandbox_id}")
            result.sandbox.terminate()
            save_record("dry-runs", run, record)
        else:
            save_record("runs", run, record)
            try:
                start_supervisor(box)
            except BaseException:
                result.sandbox.terminate()
                raise
        run_ids.append(run)
    return run_ids


def start_supervisor(box: ModalBox, seconds: float = 60) -> None:
    """Tell the sandbox's entrypoint to start the supervisor, and wait until it has."""
    box.run(f"touch {START_FILE}")
    deadline = time.monotonic() + seconds
    pid_file = f"{SANDBOX_RUN_DIR}/supervisor.pid"
    while box.run(f"test -s {pid_file}", check=False).returncode != 0:
        if time.monotonic() > deadline:
            raise RuntimeError(f"the supervisor in {box.sandbox_id} did not start in {seconds:g} s")
        time.sleep(2)


def dry_run_view(box: ModalBox, agent_user: str) -> str:
    """DRY_RUN_CHECKS run as the agent, in the environment the supervisor would give it."""
    attach = f"bash {SANDBOX_RUN_DIR}/bin/modal_start.sh attach {shlex.quote(agent_user)}"
    result = box.run(attach, check=False, input_text=DRY_RUN_CHECKS)
    return result.stdout + result.stderr


def modal_record(
    spec: SandboxSpec,
    host: HostClass,
    image: TaskImage,
    result: GateResult,
    tools: dict,
    dry_run: bool,
) -> dict:
    """What a Modal run's record adds to a box run's: where it runs and on what."""
    return {
        "backend": "modal",
        "compose_files": [],
        "sandbox": result.sandbox.object_id,
        "image": image.reference,
        "image_tag": image.tag,
        "image_source": spec.image_source,
        "host_class": host.name,
        "cores": spec.cores,
        "memory_mb": spec.memory_mb,
        "sandbox_memory_mb": spec.sandbox_memory_mb,
        "mirror": f"{MIRROR_MOUNT} ({spec.mounts[MIRROR_MOUNT].volume}/{spec.name})",
        "known_differences": known_differences(result.fingerprint),
        "gpu": spec.gpu,
        "timeout_seconds": spec.timeout_seconds,
        "allowlist": list(spec.allowlist) if spec.allowlist is not None else None,
        "fingerprint": result.fingerprint,
        "rejected": result.rejected,
        "tools": tools,
        "dry_run": dry_run,
    }


def known_differences(fingerprint: dict) -> dict:
    """How this run's machine differs from an EC2 run's in ways Modal does not let arx change."""
    return {
        "dev_shm_gb": fingerprint.get("shm_gb"),
        "dev_shm": "the host's size, not capped; what is kept there counts against the memory",
        "kernel": fingerprint.get("kernel"),
    }


def prepare_run(
    box: ModalBox,
    plan: RunPlan,
    record: dict,
    agent: Agent,
    image: TaskImage,
    config: dict,
    agent_secrets: dict[str, str],
    credential: Credential | None,
    judge: dict,
    instruction: str,
) -> None:
    """The accepted sandbox made ready for the supervisor: the image checked (once per image), the
    agent's CLI checked, the run directory written as on a box, arx's commands linked, and the
    environment files the supervisor is started with."""
    from arx.runs import write_run_files

    _, manifest = build_manifest(image)
    record["modes_restored"] = restore_modes(box, manifest)
    record["image_check"] = verify_image(box, image)
    box.run(prepare_commands(plan.run, plan.task.workdir))
    box.run(tools_check_command())
    write_run_files(
        box,
        plan,
        record,
        agent,
        instruction,
        agent_secrets,
        credential,
        judge["submit_token"],
        judge["admin_token"],
        compose=False,
    )
    for name in SANDBOX_SCRIPTS:
        script = (BOX_FILES_DIR / name).read_text()
        box.write_file(f"{SANDBOX_RUN_DIR}/bin/{name}", script, mode="755")
    conf = sandbox_conf(
        plan.memory_mb or 0, plan.agent_user, mirror_paths(agent), mirror_secrets(agent)
    )
    box.write_file(SANDBOX_CONF, conf)
    environment = image_environment(config, plan.task.environment.cpus, int(plan.cpus or 0))
    box.write_file(f"{SANDBOX_RUN_DIR}/image.env", env_lines(environment))
    box.write_file(f"{SANDBOX_RUN_DIR}/run.env", env_lines(run_environment(plan)))
    box.run(link_commands(plan.task))


def ensure_agent_tools(agent: Agent, modal_settings: ModalSettings) -> dict:
    """The agent's CLI in the tools volume, installed once per version of its adapter's install
    script, as on a box (images.install_agent): the adapter's `install` run as root in a plain
    image with /out its folder of the volume, then a sha256 of every file it left, which each run
    checks before it starts. Returns the folder's VERSION and the sha256 list's own sha256."""
    import modal

    volume = modal.Volume.from_name(modal_settings.tools_volume, create_if_missing=True)
    folder = agent.tools_name
    if not tools_installed(volume, folder):
        install_agent_tools(agent, modal_settings, volume)
        wait_for_tools(volume, folder)
    version = b"".join(volume.read_file(f"{folder}/VERSION")).decode().strip()
    sums = b"".join(volume.read_file(f"{folder}/.arx-sha256"))
    return {
        "folder": folder,
        "version": version,
        "sha256_list": hashlib.sha256(sums).hexdigest(),
    }


def tools_installed(volume: Any, folder: str) -> bool:
    names = {entry.path.strip("/") for entry in volume.listdir("/")}
    if folder not in names:
        return False
    return f"{folder}/.arx-sha256" in {entry.path.strip("/") for entry in volume.listdir(folder)}


def wait_for_tools(volume: Any, folder: str, seconds: float = 120) -> None:
    """A sandbox's writes reach its volume a little after it ends: wait until they are there."""
    deadline = time.monotonic() + seconds
    while not tools_installed(volume, folder):
        if time.monotonic() > deadline:
            raise RuntimeError(f"the installed {folder} did not reach the tools volume")
        time.sleep(3)


def install_agent_tools(agent: Agent, modal_settings: ModalSettings, volume: Any) -> None:
    import modal

    from arx.images import INSTALL_IMAGE

    print(f"installing {agent.title} into the Modal volume {modal_settings.tools_volume}")
    app = modal.App.lookup(modal_settings.app, create_if_missing=True)
    sandbox = modal.Sandbox.create(
        "sleep",
        "3600",
        app=app,
        image=modal.Image.from_registry(INSTALL_IMAGE),
        volumes={"/tools": volume},
        cpu=(2, 2),
        memory=(4096, 4096),
        region=modal_settings.region,
        timeout=3600,
    )
    try:
        box = ModalBox(f"install-{agent.tools_name}", sandbox.object_id, live=True)
        staging = f"/tools/{agent.tools_name}.partial"
        box.run(f"rm -rf {staging} && mkdir -p {staging}")
        box.upload(agent.directory, f"{staging}/.adapter")
        script = (
            f"ln -sfn {staging} /out && bash /out/.adapter/install && rm -rf /out/.adapter "
            f"&& cd {staging} && find . -type f ! -name .arx-sha256 -print0 | sort -z "
            "| xargs -0 sha256sum > .arx-sha256 "
            f"&& mv {staging} /tools/{agent.tools_name} && sync"
        )
        process = sandbox.exec("bash", "-c", script)
        for line in process.stdout:
            print(line, end="")
        errors = process.stderr.read()
        if process.wait() != 0:
            raise RuntimeError(f"installing {agent.title} failed: {errors.strip()[-1000:]}")
    finally:
        sandbox.terminate()


# Reading a run once it is going: its live sandbox, or a reader of what it left (its exit
# snapshot, else its mirror).


def run_box(record: dict, settings: Settings) -> ModalBox:
    """The run's sandbox while it runs, else a reader sandbox of what it left (started once and
    reused while it lives). The first reader of an ended run records the end in its record."""
    import modal

    use_modal_profile(settings)
    sandbox = modal.Sandbox.from_id(record["sandbox"])
    if sandbox.poll() is None:
        return ModalBox(record["run"], record["sandbox"], live=True, env=modal_env(settings))
    return reader_box(record, sandbox, settings)


def reader_source(record: dict, sandbox: Any, settings: Settings) -> tuple[Any, dict, str]:
    """The image and volumes a reader of an ended run starts from, and what it reads: the run's
    exit snapshot, or, when the sandbox left none (a lost host), a plain image with the run's
    mirror folder mounted read-only where the run directory was."""
    import modal

    try:
        return sandbox._experimental_get_exit_snapshot(timeout=300), {}, "snapshot"
    except (modal.exception.Error, TimeoutError) as error:
        print(
            f"note: {record['run']} has no exit snapshot ({type(error).__name__}); reading its "
            "mirror, which has its logs, state and transcripts but not its other files"
        )
    mirror = modal.Volume.from_name(settings.modal.mirror_volume)
    volumes = {SANDBOX_RUN_DIR: mirror.with_mount_options(read_only=True, sub_path=record["run"])}
    return modal.Image.debian_slim(), volumes, "mirror"


def reader_box(record: dict, sandbox: Any, settings: Settings) -> ModalBox:
    import modal

    run = record["run"]
    with record_lock("runs", run):
        local = load_record("runs", run) or record
        reader_id = (local.get("reader") or {}).get("sandbox")
        if reader_id:
            reader = modal.Sandbox.from_id(reader_id)
            if reader.poll() is None:
                source = local["reader"].get("source", "snapshot")
                return ModalBox(run, reader_id, live=False, env=modal_env(settings), source=source)

        image, volumes, source = reader_source(local, sandbox, settings)
        reader = create_reader(settings, run, image, volumes, {"arx-reader": source})
        if source == "mirror":
            reader.exec("bash", "-c", run_dir_link_command(run)).wait()
        local.setdefault(
            "ended",
            {
                "seen_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "exit_code": sandbox.returncode,
                "read_from": source,
            },
        )
        local["reader"] = {"sandbox": reader.object_id, "source": source}
        save_record("runs", run, local)
    return ModalBox(run, reader.object_id, live=False, env=modal_env(settings), source=source)


def create_reader(
    settings: Settings,
    run: str,
    image: Any,
    volumes: dict,
    tags: dict[str, str],
) -> modal.Sandbox:
    """A small sandbox that reads an ended run, for at most READER_SECONDS and ending sooner when
    idle for READER_IDLE_SECONDS."""
    import modal

    app = modal.App.lookup(settings.modal.app, create_if_missing=True)
    return modal.Sandbox.create(
        "sleep",
        str(READER_SECONDS),
        app=app,
        image=image,
        cpu=(READER_CPU, READER_CPU),
        memory=(READER_MEMORY_MB, READER_MEMORY_MB),
        region=settings.modal.region,
        timeout=READER_SECONDS + 60,
        idle_timeout=READER_IDLE_SECONDS,
        volumes=volumes,
        tags={"arx-run": run, **tags},
    )


def release(box: Box) -> None:
    """End a reader sandbox once its work is done (a pull, a settle); a run's own is left alone."""
    import modal

    if isinstance(box, ModalBox) and not box.live:
        modal.Sandbox.from_id(box.sandbox_id).terminate()


def use_modal_profile(settings: Settings) -> None:
    """Point this process's Modal client, and the modal commands it starts, at config.toml's
    modal_profile (settings.apply_modal_profile)."""
    from arx.settings import apply_modal_profile

    apply_modal_profile(settings)


def settled_status(status: str, box: Box) -> str:
    """A run's status as its files say, except that a run whose sandbox ended before the run was
    over (its timeout, a fault) is "ended": nothing of it runs any more."""
    from arx.runs import OVER

    if isinstance(box, ModalBox) and not box.live and status not in OVER:
        return "ended"
    return status


def stop_modal_run(record: dict, settings: Settings) -> None:
    """End the run for good: its status is "stopped" and its supervisor is told to stop, which
    ends the agent's processes and then the sandbox, whose exit snapshot keeps the files."""
    box = run_box(record, settings)
    if not box.live:
        print(f"{record['run']}: its sandbox has already ended")
        return
    status_file = shlex.quote(f"{record['run_dir']}/state/status")
    box.run(
        f"echo stopped > {status_file} && "
        f"if [ -s {SANDBOX_RUN_DIR}/supervisor.pid ]; then "
        f"kill -TERM $(cat {SANDBOX_RUN_DIR}/supervisor.pid); fi"
    )


def attach_argv(record: dict, settings: Settings) -> list[str]:
    """A shell in the run's sandbox as the agent, in the agent's environment."""
    box = run_box(record, settings)
    if not box.live:
        raise RuntimeError(f"{record['run']} has ended; its files can be pulled, not attached to")
    user = shlex.quote(record["agent_user"])
    return box.command_argv(f"bash {SANDBOX_RUN_DIR}/bin/modal_start.sh attach {user}", tty=True)


def copy_artifacts_command(record: dict, sources: list[str]) -> str:
    """The run's artifacts into its artifacts/ folder, from the sandbox's own file system (EC2
    copies them out of the main container with `docker cp`)."""
    target = f"{record['run_dir']}/artifacts"
    copies = [
        f"cp -a {shlex.quote(source.rstrip('/'))} {shlex.quote(target)}/ 2>/dev/null || true"
        for source in sources
    ]
    return " ; ".join(copies) or "true"


# `arx archive`: a run's files straight from its exit snapshot to S3, no laptop disk.


def parse_s3(destination: str) -> tuple[str, str]:
    """An s3://bucket/prefix destination as its bucket and its key prefix (no slashes at the
    ends)."""
    parsed = urllib.parse.urlparse(destination)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"{destination} is not an s3://bucket/prefix destination")
    return parsed.netloc, parsed.path.strip("/")


def archive_commands(
    record: dict,
    artifact_sources: list[str],
    excludes: tuple[str, ...],
    workdir: bool,
) -> str:
    """What a reader sandbox runs to write a run to the mounted bucket, each part a tar of its
    own: run.tar (the run directory without its secrets, as `arx pull` leaves them),
    artifacts.tar (the artifacts as the run left them) and app.tar (the agent's work folder,
    the supervisor's state/workdir, unless `workdir` is off). Beside each, <name>.manifest holds
    its name, bytes and sha256, written once the part is whole; SHA256SUMS and MANIFEST.tsv list
    them all once every part is there.

    It can run again on the same prefix: a part whose manifest is there with its size is kept,
    one left half-written by an earlier try is removed, or written under a new name when the
    bucket refuses the removal (it never overwrites). With SHA256SUMS there, nothing is done."""
    from arx.modal_box import RUN_DIR_MOUNTS, tar_pattern

    patterns = [*(f"/{mount}" for mount in RUN_DIR_MOUNTS), *excludes]
    flags = " ".join(f"--exclude={shlex.quote(tar_pattern(pattern))}" for pattern in patterns)
    run_dir = shlex.quote(record["run_dir"].rstrip("/") + "/")
    sources = " ".join(shlex.quote(source.rstrip("/")) for source in artifact_sources)
    parts = [f"put run tar -cf - {flags} -C {run_dir} ."]
    if sources:
        parts.append(f"put artifacts tar -cf - --ignore-failed-read {sources}")
    if workdir:
        parts.append(
            'work=$(cat "$run_dir/state/workdir" 2>/dev/null); '
            'if [ -n "$work" ] && [ -d "$work" ]; then '
            'put app tar -cf - --ignore-failed-read -C / "${work#/}"; fi'
        )
    lines = [
        "set -uo pipefail",
        f"run_dir={run_dir}",
        f"cd {ARCHIVE_MOUNT} || exit 1",
        "if [ -s SHA256SUMS ]; then echo already archived; cat MANIFEST.tsv; exit 0; fi",
        "scratch=$(mktemp -d)",
        ARCHIVE_PUT,
        *parts,
        'cat "$scratch"/*.manifest > "$scratch/MANIFEST.tsv"',
        'awk -F \'\\t\' \'{print $3 "  " $1}\' "$scratch/MANIFEST.tsv" > "$scratch/SHA256SUMS"',
        'cp "$scratch/MANIFEST.tsv" MANIFEST.tsv && cp "$scratch/SHA256SUMS" SHA256SUMS',
        "cat MANIFEST.tsv",
    ]
    return "\n".join(lines)


# The archive script's `put <part> <command...>`: the command's output written as the part's tar,
# hashed as it goes (the bucket is not read back), its manifest written once it is whole. A part
# whose manifest already matches is kept.
ARCHIVE_PUT = r"""put() {
  local part="$1" name
  shift
  for name in "$part.tar" "$part".retry{1..9}.tar; do
    if [ -s "$name.manifest" ] && [ -e "$name" ] \
      && [ "$(stat -c %s "$name")" = "$(cut -f2 "$name.manifest")" ]; then
      cp "$name.manifest" "$scratch/$part.manifest"
      echo "kept $name"
      return 0
    fi
    [ -e "$name" ] && ! rm -f "$name" 2> /dev/null && continue
    [ -e "$name.manifest" ] && ! rm -f "$name.manifest" 2> /dev/null && continue
    "$@" | tee "$name" | sha256sum | cut -d' ' -f1 > "$scratch/$part.sha256"
    status=("${PIPESTATUS[@]}")
    if [ "${status[0]}" -gt 1 ] || [ "${status[1]}" != 0 ]; then
      echo "writing $name failed (tar ${status[0]}, write ${status[1]})" >&2
      exit 1
    fi
    printf '%s\t%s\t%s\n' "$name" "$(stat -c %s "$name")" "$(cat "$scratch/$part.sha256")" \
      > "$scratch/$part.manifest"
    cp "$scratch/$part.manifest" "$name.manifest"
    echo "wrote $name"
    return 0
  done
  echo "no free name for $part under the prefix" >&2
  exit 1
}"""


def archive_run(run: str, settings: Settings, destination: str, workdir: bool = True) -> str:
    """Write a run that is over to s3://bucket/prefix/<run>/ (archive_commands) from a reader
    sandbox of what it left, with the bucket mounted. Returns where it went."""
    import modal

    from arx.task import load_task

    use_modal_profile(settings)
    record = load_record("runs", run)
    if record is None or record.get("backend") != "modal":
        raise LookupError(f"no Modal run {run!r} launched from this machine")
    sandbox = modal.Sandbox.from_id(record["sandbox"])
    if sandbox.poll() is None:
        raise ValueError(f"{run} is still going; archive it once it is over")

    bucket, prefix = parse_s3(destination)
    key_prefix = f"{prefix}/{run}/" if prefix else f"{run}/"
    task = load_task(Path(record["task_dir"]))
    agent = load_agent(record["agent_kind"])
    excludes = (
        "secrets.env",
        "secrets",
        *(f"/home/{path}" for path in agent.secrets),
    )
    image, volumes, source = reader_source(record, sandbox, settings)
    volumes[ARCHIVE_MOUNT] = modal.CloudBucketMount(
        bucket,
        key_prefix=key_prefix,
        secret=modal.Secret.from_name(settings.modal.archive_secret),
    )
    reader = create_reader(settings, run, image, volumes, {"arx-archive": source})
    try:
        if source == "mirror":
            reader.exec("bash", "-c", run_dir_link_command(run)).wait()
        script = archive_commands(
            record,
            [item.source for item in task.artifacts] if source == "snapshot" else [],
            excludes,
            workdir and source == "snapshot",
        )
        process = reader.exec("bash", "-c", script)
        for line in process.stdout:
            sys.stdout.write(line)
        errors = process.stderr.read()
        if process.wait() != 0:
            raise RuntimeError(f"archiving {run} failed: {errors.strip()[-1000:]}")
    finally:
        reader.terminate()
    return f"s3://{bucket}/{key_prefix}"


def describe(record: dict) -> str:
    """One line on where a Modal run is, for `arx status`."""
    fingerprint = record.get("fingerprint") or {}
    rejected = len(record.get("rejected") or [])
    return (
        f"sandbox {record['sandbox']} ({record['host_class']}, {record['cores']} cores, "
        f"{record['memory_mb']} MiB), {summary(fingerprint)}; {rejected} hosts refused"
    )
