"""Runs: start them, pause and resume them, stop them, and read their state, records and files.

A run is one agent working on one task on one box, for a time budget. Everything it needs is on the
box under <root>/runs/<run>/ (see box.py), so it survives the laptop going away and the box being
stopped or rebooted. This machine keeps a small record (~/.config/arx/runs/<run>.json) that says
which box to ask.

    <run_dir>/run.json      what was launched (task, model, GPUs, judge)
    <run_dir>/compose.json  the containers (see compose.py)
    <run_dir>/secrets.env   the agent's keys and its judge token
    <run_dir>/secrets/      the agent's credential, read at each session start (root only)
    <run_dir>/bin/          supervisor, clock, submit, proxy, the instruction
    <run_dir>/state/        budget_seconds, used_seconds, status
    <run_dir>/logs/         agent.jsonl (the transcript), agent.stderr.log, oracle.log
    <run_dir>/home/         the agent's HOME (Claude's sessions)
    <run_dir>/judge/        box judge only: grade.sh, judge.env, state/ (the records)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.parse
import zlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from arx import cache, clouds
from arx.agents import ORACLE, Agent, load_agent
from arx.agents.credentials import Credential, choose_credential
from arx.box import (
    LOCAL_BOX,
    Box,
    LocalBox,
    connect_box,
    connect_box_info,
    gpu_count,
    gpus_in_use,
    prepare_box,
    read_runs,
    wait_for_ssh,
)
from arx.compose import RunPlan, compose_text
from arx.images import (
    agent_version,
    build_judge_image,
    build_task_images,
    image_user,
    install_agent,
    sync_task,
)
from arx.instances import OVER, choose_instance_type, find_instance_type, tpu_instance_type
from arx.judge.grading import (
    GRADE_SCRIPT,
    MAX_VERIFIER_READ_BYTES,
    REPORT_FILE,
    VERIFIER_ARCHIVE,
    VERIFIER_FOLDER,
    file_sha256,
    verifier_files,
)
from arx.judges import (
    VolumeFile,
    box_records,
    ensure_modal_judge,
    fetch_volume_files,
    missing_on_volume,
    modal_payload,
    modal_records,
    record_folder,
    request_regrades,
    state_volume,
)
from arx.modal_box import MODAL_BOX, ModalBox
from arx.models import box_home, bytes_to_fetch, disk_needed_gb, fetch_on_box, missing_on_box
from arx.results import ANSWERED, IN_FLIGHT, extra_grades, final_submission, summarize
from arx.settings import Settings, load_record, save_record
from arx.task import Task, load_task
from arx.tpu import slice_for_run

BOX_FILES_DIR = Path(__file__).parent / "box_files"
BOX_FILES = ("supervise.sh", "clock", "submit", "choose", "finish", "task_tool", "proxy.py")

# How many times `arx pull` fetches a Modal judge's snapshot, report or verifier archive before
# giving up on one whose sha256 is not its record's. A Modal read can end one of a file's blocks
# early without an error and leave the rest of that block zeros, so a copy of the right size can
# still be wrong.
SNAPSHOT_TRIES = 3

# How often `arx regrade --wait` reads the judge; a grade of the tasks that use it takes minutes.
REGRADE_POLL_SECONDS = 30

# Where a run goes is one option, `--box`: one of these words, or the name of a box that exists.
# A new place for runs to go (a sandbox service) is a word here, with what it means, and a branch
# of choose_box that returns its Box. Another cloud for boxes is not a word: a box's cloud follows
# from its machine (clouds.py), and a task that asks for a TPU slice gets the machine that is one.
BOX_AUTO = "auto"
BOX_NEW = "new"
BOX_WORDS = {
    BOX_AUTO: "a running box with room, else a new one (the default)",
    BOX_NEW: "a new box, for this run alone",
    LOCAL_BOX: "this machine's Docker",
    MODAL_BOX: "a Modal sandbox of the task's host class, one per run",
}

# Options that only a Modal run takes.
MODAL_OPTIONS = ("--host-class", "--build-box", "--dry-run")

# The choices that can launch a machine, which is when an instance type means something.
BOX_WORDS_THAT_LAUNCH = (BOX_AUTO, BOX_NEW)
LOG_FILES = {"agent": "agent.jsonl", "stderr": "agent.stderr.log", "oracle": "oracle.log"}


@dataclass(frozen=True)
class RunExtra:
    """What a launcher built on arx adds to one run: compose files on the box that add to the
    run's containers (mounts, environment), and text after the instruction."""

    compose_files: tuple[str, ...] = ()
    instruction: str = ""


@dataclass(frozen=True)
class RunRequest:
    task_dir: Path
    agent_kind: str = "claude-code"
    model: str | None = None
    hours: float | None = None

    # Where the run goes: one of BOX_WORDS, or the name of a box.
    box: str = BOX_AUTO

    # The machine type of a box this request launches: an EC2 instance type, or a Compute Engine
    # machine type, which puts the box there (instances.cloud_of).
    instance_type: str | None = None

    # Launch that box as a spot box (ec2.SPOT_OPTIONS, gce.PROVISIONING) instead of as its
    # cloud's settings say.
    spot: bool = False
    rollouts: int = 1
    env_file: Path | None = None

    # The `arx login` account the agent signs in with (arx.agents.credentials.choose_credential).
    account: str | None = None

    # Join this launch id instead of starting a new one.
    launch: str | None = None

    # One per rollout, in order, when a launcher adds to its runs.
    extras: tuple[RunExtra, ...] = ()

    # How many grades run at once for all these runs together (a launcher's runs can share them):
    # the judge's `max_total`, and each run may take any of the slots. It is one of the judge's
    # settings, so a Modal judge with it is its own app and leaves the task's usual judge alone.
    grading_slots: int | None = None

    # Modal runs only (--box modal): the host class instead of the task's own, the EC2 box that
    # builds the task's image when the registry lacks it, and a dry run, whose sandboxes are
    # gated and prepared and then ended before any agent starts.
    host_class: str | None = None
    build_box: str | None = None
    dry_run: bool = False


def request_task(request: RunRequest) -> Task:
    """The request's task, with its grading slots when the request sets them."""
    task = load_task(request.task_dir)
    if not request.grading_slots:
        return task
    slots = request.grading_slots
    judge = replace(task.judge, max_parallel=slots, max_total=slots)
    return replace(task, judge=judge)


def start_runs(request: RunRequest, settings: Settings) -> list[str]:
    """Start the request's rollouts and return their run ids. The shared work (the judge, the box,
    its models, images and agent CLI) is done once; each rollout then gets its own GPUs, run
    directory, sign-ins and containers. A Modal run is a sandbox of its own (modal_runs)."""
    if request.box == MODAL_BOX:
        from arx.modal_runs import start_modal_runs

        return start_modal_runs(request, settings)
    for option, given in zip(
        MODAL_OPTIONS,
        (request.host_class, request.build_box, request.dry_run),
        strict=True,
    ):
        if given:
            raise ValueError(f"{option} is for Modal runs (--box {MODAL_BOX})")

    agent = None if request.agent_kind == ORACLE else load_agent(request.agent_kind)
    task = request_task(request)
    budget_seconds = int(request.hours * 3600) if request.hours else int(task.agent_timeout_sec)
    agent_secrets = load_agent_secrets(request, agent)
    credential = run_credential(request, agent, agent_secrets, budget_seconds)
    judge = ensure_modal_judge(task, settings) if task.judge.location == "modal" else None

    box = choose_box(task, request, settings)
    missing_models = missing_on_box(box, task)
    prepare_box(box, space_needed_bytes=bytes_to_fetch(box, missing_models))
    tpu = slice_for_run(box, task.environment.tpu, read_runs(box))
    fetch_on_box(box, missing_models)
    remote_task_dir = sync_task(box, task)
    environment_image, grading_image = build_task_images(box, task, remote_task_dir)
    judge_image = build_judge_image(box) if task.judge.location == "box" else None
    agent_tools = install_agent(box, agent) if agent else None
    agent_user = task.agent_user or image_user(box, environment_image) or "root"

    free_gpus = sorted(set(range(gpu_count(box))) - gpus_in_use(read_runs(box)))
    cpus, memory_mb = container_limits(box, task, request.rollouts)
    model = request.model.removeprefix("anthropic/") if request.model else None
    model_hosts = agent.model_hosts(agent_secrets) if agent else ()

    # Runs started together share a launch id, so the dashboard can show them as one batch.
    launch = request.launch or new_run_id(task.name)
    run_ids = []
    for index in range(request.rollouts):
        run = new_run_id(task.name)
        extra = request.extras[index] if request.extras else RunExtra()
        agent_gpus = take_gpus(free_gpus, task.environment.gpus, box)
        judge_gpus = ()
        if task.judge.location == "box":
            judge_gpus = take_gpus(free_gpus, task.verifier_resources.gpus, box)

        if judge:
            judge_url = judge["url"]
            submit_token, admin_token = judge["submit_token"], judge["admin_token"]
            judge_hosts = (urllib.parse.urlparse(judge_url).hostname,)
        else:
            judge_url = "http://judge:8000"
            submit_token, admin_token = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
            judge_hosts = ()

        plan = RunPlan(
            run=run,
            agent="a1",
            task=task,
            box_name=box.name,
            run_dir=f"{box.root}/runs/{run}",
            task_dir=remote_task_dir,
            environment_image=environment_image,
            agent_kind=request.agent_kind,
            model=model,
            agent_user=agent_user,
            budget_seconds=budget_seconds,
            agent_gpus=agent_gpus,
            cpus=cpus,
            memory_mb=memory_mb,
            network_mode=task.agent_network_mode,
            allowed_hosts=(*task.agent_allowed_hosts, *model_hosts, *judge_hosts),
            judge_url=judge_url,
            agent_tools=agent_tools,
            agent_env=agent.env if agent else {},
            judge_image=judge_image,
            grading_image=grading_image,
            judge_gpus=judge_gpus,
            tpu=tpu,
            models_dir=box_home(box) if task.models else None,
        )
        record = run_record(plan, launch, judge, box.region or settings.region)
        record["cloud"] = box.cloud
        record["compose_files"] += list(extra.compose_files)
        record["credential"] = credential.label if credential else None
        if agent_tools:
            record["agent_version"] = agent_version(box, agent_tools)

        task_instruction = plan.task.instruction_path.read_text()
        instruction = instruction_for_run(task_instruction, plan.budget_seconds)
        instruction += extra.instruction
        write_run_files(
            box,
            plan,
            record,
            agent,
            instruction,
            agent_secrets,
            credential,
            submit_token,
            admin_token,
        )

        box.run(f"{compose_command(record)} up -d --quiet-pull")
        save_record("runs", run, record)
        run_ids.append(run)
    return run_ids


def settled_status(status: str, box: Box) -> str:
    """The status a run's files give, as an end that is not finished or stopped reads in a
    Modal run whose sandbox has ended (modal_runs.settled_status); a box's as it is."""
    if isinstance(box, ModalBox):
        from arx.modal_runs import settled_status as modal_status

        return modal_status(status, box)
    return status


def run_credential(
    request: RunRequest,
    agent: Agent | None,
    agent_secrets: dict[str, str],
    budget_seconds: int,
) -> Credential | None:
    """The run's one credential (arx.agents.credentials). An agent with none must have an API key
    from --env-file or the shell."""
    if agent is None:
        return None
    credential = choose_credential(agent, budget_seconds, request.account, agent_secrets)
    if credential is None and not any(agent_secrets.get(name) for name in agent.api_key_env):
        keys = " or ".join(agent.api_key_env) or "an API key"
        raise ValueError(f"{agent.name} needs a sign-in (`arx login {agent.name}`) or {keys}")
    return credential


def new_run_id(task_name: str) -> str:
    stamp = datetime.now(UTC).strftime("%m%d-%H%M")
    return f"{task_name[:40]}-{stamp}-{secrets.token_hex(2)}"


def load_agent_secrets(request: RunRequest, agent: Agent | None) -> dict[str, str]:
    """Everything in --env-file (as Harbor passes it to the agent), plus the agent's keys from
    this shell when the file does not set them."""
    values: dict[str, str] = {}
    if request.env_file:
        for line in request.env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.removeprefix("export ").partition("=")
                values[key.strip()] = value.strip().strip("'\"")

    for name in agent.api_key_env if agent else ():
        if name not in values and os.environ.get(name):
            values[name] = os.environ[name]
    return values


def choose_box(task: Task, request: RunRequest, settings: Settings) -> Box:
    """The box these runs go on, as the request's `box` says: one of BOX_WORDS, else the box of
    that name. An instance type is refused where no machine can be launched, since it would be
    ignored without a word, and so is more than one rollout of a TPU task, since a run takes its
    box's whole slice (tpu.py)."""
    for option, given in (("--instance", request.instance_type), ("--spot", request.spot)):
        if given and request.box not in BOX_WORDS_THAT_LAUNCH:
            raise ValueError(
                f"{option} is for a box that arx launches, "
                f"and --box {request.box} does not launch one"
            )
    if task.environment.tpu and request.rollouts > 1:
        raise ValueError(
            "a TPU run takes its box's whole slice, so a box holds one: start each rollout with "
            "an `arx run` of its own"
        )
    gpus_needed = request.rollouts * gpus_per_run(task)
    if request.box == BOX_AUTO:
        return shared_or_new_box(task, request, settings, gpus_needed)
    if request.box == BOX_NEW:
        return launch_new_box(task, request, settings, gpus_needed)

    # The local box, or a box by its name.
    try:
        return connect_box(settings, request.box)
    except LookupError as error:
        raise LookupError(f"{error} (--box also takes {', '.join(BOX_WORDS)})") from None


def shared_or_new_box(task: Task, request: RunRequest, settings: Settings, gpus_needed: int) -> Box:
    """A running box with room for these runs, else a new one. A TPU machine takes runs of the
    slice it is and no others, and has room when no run on it is still going."""
    boxes, _ = clouds.list_all_boxes(settings)
    for info in boxes:
        if info.state != "running" or not info.public_ip:
            continue
        instance = find_instance_type(info.instance_type)
        if (instance.tpu if instance else None) != task.environment.tpu:
            continue
        wanted_gpu = task.environment.gpu_type
        if gpus_needed and (instance is None or (wanted_gpu and instance.gpu_type != wanted_gpu)):
            continue
        box = connect_box_info(settings, info)
        runs = read_runs(box)
        busy = any(run["status"] not in OVER for run in runs)
        if gpus_needed == 0:
            if not busy:
                print(f"using box {info.name} ({info.instance_type})")
                return box
        elif gpu_count(box) - len(gpus_in_use(runs)) >= gpus_needed:
            print(f"using box {info.name} ({info.instance_type})")
            return box
    return launch_new_box(task, request, settings, gpus_needed)


def gpus_per_run(task: Task) -> int:
    judge_gpus = task.verifier_resources.gpus if task.judge.location == "box" else 0
    return task.environment.gpus + judge_gpus


def launch_new_box(task: Task, request: RunRequest, settings: Settings, gpus_needed: int) -> Box:
    """Launch a box for these runs, under a name no box has yet, and wait until it answers on
    ssh: the machine that is the task's TPU slice, else the requested instance type, else the
    smallest that fits all the rollouts."""
    if task.environment.tpu:
        instance_type = tpu_instance_type(task.environment.tpu).name
        if request.instance_type not in (None, instance_type):
            raise ValueError(
                f"{task.name} asks for the TPU slice that is a {instance_type}, "
                f"not a {request.instance_type}; leave --instance out"
            )
    elif request.instance_type:
        instance_type = request.instance_type
    else:
        cpus = (task.environment.cpus or 2) * request.rollouts
        memory_gb = (task.environment.memory_mb or 4096) / 1024 * request.rollouts
        instance_type = choose_instance_type(
            gpus_needed,
            task.environment.gpu_type,
            cpus,
            memory_gb,
        ).name

    boxes, _ = clouds.list_all_boxes(settings)
    taken = {info.name for info in boxes}
    name = f"box-{secrets.token_hex(2)}"
    while name in taken:
        name = f"box-{secrets.token_hex(2)}"
    disk_gb = max(settings.disk_gb, disk_needed_gb(task))
    market = "spot " if request.spot else ""
    print(
        f"launching {instance_type} as {market}box {name} in "
        f"{clouds.launch_place(settings, instance_type)} with {disk_gb} GB of disk"
    )
    launched = clouds.launch_box(settings, name, instance_type, disk_gb, spot=request.spot)
    box = (
        connect_box_info(settings, launched)
        if launched is not None and launched.state == "running" and launched.public_ip
        else connect_box(settings, name)
    )
    wait_for_ssh(box)
    clouds.wait_until_set_up(box)
    return box


def take_gpus(free_gpus: list[int], count: int, box: Box) -> tuple[int, ...]:
    """The first `count` free GPUs, removed from `free_gpus` so the next run gets others."""
    if count > len(free_gpus):
        raise RuntimeError(f"box {box.name} has {len(free_gpus)} free GPUs, a run needs {count}")
    taken = tuple(free_gpus[:count])
    del free_gpus[:count]
    return taken


def container_limits(box: Box, task: Task, rollouts: int) -> tuple[float | None, int | None]:
    """The task's CPU and memory limits, capped so `rollouts` runs fit on the box."""
    docker_info = box.run("docker info --format '{{.NCPU}} {{.MemTotal}}'").stdout
    cpu_count, memory_bytes = docker_info.split()
    cpus = task.environment.cpus
    if cpus:
        cpus = min(float(cpus), int(cpu_count) / rollouts)

    memory_mb = task.environment.memory_mb
    if memory_mb:
        room_mb = (int(memory_bytes) // (1024 * 1024) - 4096) // rollouts
        if memory_mb > room_mb:
            print(f"note: the task asks for {memory_mb} MB; the box leaves room for {room_mb} MB")
            memory_mb = max(room_mb, 1024)
    return cpus, memory_mb


def run_record(plan: RunPlan, launch: str, judge: dict | None, region: str) -> dict:
    """What this machine keeps about a run (and the box keeps as run.json): enough to find its
    box and judge again and to list it without asking the box."""
    compose_files = [f"{plan.run_dir}/compose.json"]
    if plan.task.compose_file:
        compose_files.append(f"{plan.task_dir}/environment/docker-compose.yaml")
    return {
        "run": plan.run,
        "launch": launch,
        "agent": plan.agent,
        "task": plan.task.name,
        "task_dir": str(plan.task.directory),
        "box": plan.box_name,
        "region": region,
        "run_dir": plan.run_dir,
        "compose_files": compose_files,
        "agent_kind": plan.agent_kind,
        "model": plan.model,
        "agent_user": plan.agent_user,
        "budget_seconds": plan.budget_seconds,
        "agent_gpus": list(plan.agent_gpus),
        "judge_gpus": list(plan.judge_gpus),
        "tpu": plan.tpu.accelerator_type if plan.tpu else None,
        "judge": {
            "location": plan.task.judge.location,
            "app": judge["app"] if judge else None,
            "url": plan.judge_url,
        },
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def write_run_files(
    box: Box,
    plan: RunPlan,
    record: dict,
    agent: Agent | None,
    instruction: str,
    agent_secrets: dict[str, str],
    credential: Credential | None,
    submit_token: str,
    admin_token: str,
    compose: bool = True,
) -> None:
    """Assemble the run directory here, then copy it to the box in one go. A Modal run's has no
    compose.json: its sandbox is not a Compose project."""
    with tempfile.TemporaryDirectory() as temporary:
        run_dir = Path(temporary)
        for name in ("bin", "state", "logs", "home"):
            (run_dir / name).mkdir()

        for name in BOX_FILES:
            shutil.copy(BOX_FILES_DIR / name, run_dir / "bin" / name)
            (run_dir / "bin" / name).chmod(0o755)
        if agent:
            # The whole adapter, so its scripts can call helpers of their own.
            shutil.copytree(agent.directory, run_dir / "bin" / "agent")
        (run_dir / "bin" / "instruction.md").write_text(instruction)

        # Each task tool is a command of its own on the agent's PATH, a wrapper of task_tool.
        if plan.task.tools:
            (run_dir / "bin" / "task-tools").mkdir()
        for tool in plan.task.tools:
            wrapper = run_dir / "bin" / "task-tools" / tool.name
            wrapper.write_text(f'#!/bin/sh\nexec python3 /arx/bin/task_tool {tool.name} "$@"\n')
            wrapper.chmod(0o755)

        (run_dir / "state" / "budget_seconds").write_text(f"{plan.budget_seconds}\n")
        (run_dir / "state" / "status").write_text("starting\n")
        (run_dir / "run.json").write_text(json.dumps(record) + "\n")
        if compose:
            (run_dir / "compose.json").write_text(compose_text(plan))

        # A task the agent never submits to keeps the judge token out of the agent's environment:
        # only the supervisor's end-of-run submit reads it, from root's secrets below, so nothing
        # can be graded during the run.
        judge_token = {"ARX_JUDGE_TOKEN": submit_token} if plan.task.judge.agent_submits else {}
        _write_env(run_dir / "secrets.env", {**agent_secrets, **judge_token})
        secrets_dir = run_dir / "secrets"
        secrets_dir.mkdir(mode=0o700)
        if credential:
            for name, line in (("credential", credential.value), ("label", credential.label)):
                (secrets_dir / name).write_text(f"{line}\n")
                (secrets_dir / name).chmod(0o600)
        if not judge_token:
            (secrets_dir / "judge_token").write_text(f"{submit_token}\n")
            (secrets_dir / "judge_token").chmod(0o600)

        if plan.task.judge.location == "box":
            judge_dir = run_dir / "judge"
            (judge_dir / "state").mkdir(parents=True)
            (judge_dir / "grade.sh").write_text(GRADE_SCRIPT)
            (judge_dir / "grade.sh").chmod(0o755)
            _write_env(
                judge_dir / "judge.env",
                {"ARX_JUDGE_SUBMIT_TOKEN": submit_token, "ARX_JUDGE_ADMIN_TOKEN": admin_token},
            )

        box.upload(run_dir, plan.run_dir)


def instruction_for_run(text: str, budget_seconds: int) -> str:
    """The task's instruction with any "You have N hours" sentence set to this run's budget, so a
    run started with --hours never contradicts its clock. The task file itself stays as written."""
    return re.sub(
        r"You have \d+(?:\.\d+)? hours?", f"You have {describe_budget(budget_seconds)}", text
    )


def describe_budget(budget_seconds: int) -> str:
    hours = budget_seconds / 3600
    if hours < 1:
        return f"{round(budget_seconds / 60)} minutes"
    if hours == int(hours):
        return f"{int(hours)} hour" + ("" if int(hours) == 1 else "s")
    return f"{hours:g} hours"


def _write_env(path: Path, values: dict[str, str]) -> None:
    path.write_text("".join(f"{key}={value}\n" for key, value in values.items()))
    path.chmod(0o600)


def compose_command(record: dict) -> str:
    files = " ".join(f"-f {shlex.quote(path)}" for path in record["compose_files"])
    return f"docker compose -p {record['run']} {files}"


def is_modal(record: dict) -> bool:
    return record.get("backend") == "modal"


def run_box(record: dict, settings: Settings) -> Box:
    """Where a run's files are read: its box, or a Modal run's sandbox (modal_runs.run_box)."""
    if is_modal(record):
        from arx.modal_runs import run_box as modal_run_box

        return modal_run_box(record, settings)
    return connect_box(settings, record["box"])


def open_run(run: str, settings: Settings) -> tuple[dict, Box]:
    record = load_record("runs", run)
    if record is None:
        raise LookupError(f"no run {run!r} launched from this machine (see `arx ls`)")
    return record, run_box(record, settings)


def refuse_on_modal(record: dict, action: str) -> None:
    if is_modal(record):
        raise ValueError(
            f"{record['run']} runs in a Modal sandbox, which cannot be {action}: "
            "`arx stop` ends it for good"
        )


def pause_run(run: str, settings: Settings) -> None:
    """Stop the containers; the clock stops with them. `resume_run` carries on where it was."""
    refuse_on_modal(load_record("runs", run) or {}, "paused")
    record, box = open_run(run, settings)
    box.run(f"{compose_command(record)} stop")


def resume_run(run: str, settings: Settings) -> None:
    refuse_on_modal(load_record("runs", run) or {}, "resumed")
    record, box = open_run(run, settings)
    box.run(f"{compose_command(record)} start")


def stop_run(run: str, settings: Settings) -> None:
    """End the run for good and free its GPUs. The containers are stopped, not removed, so the
    agent's workspace stays there to attach to, inspect or pull. A Modal run's supervisor is
    stopped, which ends its sandbox (modal_runs.stop_modal_run)."""
    record = load_record("runs", run)
    if record is not None and is_modal(record):
        from arx.modal_runs import stop_modal_run

        stop_modal_run(record, settings)
        return
    record, box = open_run(run, settings)
    status_file = shlex.quote(f"{record['run_dir']}/state/status")
    sudo = "" if isinstance(box, LocalBox) else "sudo "
    box.run(f"echo stopped | {sudo}tee {status_file} > /dev/null")
    box.run(f"{compose_command(record)} stop")


def run_records(
    record: dict,
    box: Box,
    settings: Settings,
    timeout: float | None = None,
) -> list[dict]:
    """Every graded submission of the run, private scores included. `timeout` bounds the read
    (the box's or the Modal judge's) for callers that must not wait long."""
    return run_grades(record, box, settings, timeout=timeout)[0]


def run_grades(
    record: dict,
    box: Box,
    settings: Settings,
    timeout: float | None = None,
) -> tuple[list[dict], list[dict]]:
    """The run's submissions and the extra grades of them (`arx regrade`), from one read: one
    request of a Modal judge, one listing of a box judge's records. What shows a run's result
    reads both (status_of, pull_run, the TUI), so a result with extra grades costs no more reads
    than one without."""
    judge = record["judge"]
    if judge["location"] == "box":
        graded = box_records(box, record["run_dir"], timeout=timeout, prefix="[sr]")
        submissions = [item for item in graded if item["id"].startswith("s")]
        return submissions, [item for item in graded if item["id"].startswith("r")]
    judge_record = load_record("judges", judge["app"])
    if judge_record is None:
        raise LookupError(f"no local record of judge {judge['app']}")
    if timeout is None:
        payload = modal_payload(judge_record, record["run"])
    else:
        payload = modal_payload(judge_record, record["run"], timeout=timeout)
    return payload.get("records", []), payload.get("regrades", [])


def run_calls(record: dict, box: Box, settings: Settings) -> list[dict]:
    """Every call of the task's tools in the run (never submissions)."""
    judge = record["judge"]
    if judge["location"] == "box":
        return box_records(box, record["run_dir"], prefix="t")
    judge_record = load_record("judges", judge["app"])
    if judge_record is None:
        raise LookupError(f"no local record of judge {judge['app']}")
    return modal_records(judge_record, record["run"], key="calls")


def run_status(run: str, settings: Settings) -> dict:
    record, box = open_run(run, settings)
    return status_of(record, box, settings)


def status_of(
    record: dict,
    box: Box,
    settings: Settings,
    timeout: float | None = None,
) -> dict:
    """`run_status` for a run whose box is already connected, so a caller that asks often (the
    TUI) reuses one connection instead of looking the box up in EC2 every time."""
    run = record["run"]
    box_runs = read_runs(box, timeout=timeout)
    state = next((item for item in box_runs if item["record"]["run"] == run), None)
    task = load_task(Path(record["task_dir"]))
    records, regrades = run_grades(record, box, settings, timeout=timeout)
    return {
        "record": record,
        "status": settled_status(state["status"], box) if state else "unknown",
        "container_up": bool(state and state["container_up"]),
        "used_seconds": state["used_seconds"] if state else 0,
        "records": records,
        "regrades": regrades,
        "summary": summarize(records, task.judge, regrades),
        "public_key": task.judge.public_key,
        "private_key": task.judge.private_key,
    }


def run_state(record: dict, settings: Settings) -> str | None:
    """The run's status as its box records it, or None when the box cannot be read: terminated
    once the run was pulled, or stopped, and a run on it is not going on."""
    try:
        box = run_box(record, settings)
        box_runs = read_runs(box, timeout=60)
    except Exception as error:  # noqa: BLE001  any failure to reach the box means it cannot say
        print(f"note: box {record['box']} could not be read ({error}); taking the run as over")
        return None
    state = next((item for item in box_runs if item["record"]["run"] == record["run"]), None)
    return settled_status(state["status"], box) if state else None


def regrade_run(
    run: str,
    settings: Settings,
    times: int | None = None,
    wait: bool = False,
) -> dict | None:
    """Grade a run's final submission again on its Modal judge, for a result read from several
    grades of it (arx.results.final_result). Without `times` it asks for what the task's
    [judge] final_grades still lacks (extra_wanted), and does nothing for a task that reads its
    result from one grade. The final submission is picked from the submissions alone, as the
    result is, and a run still going is refused: its final submission can still change, and an
    extra grade would take a grading slot its agent waits on. With `wait`, it returns once no
    extra grade of it is in flight, having asked again (without `times`) for any that failed,
    within extra_wanted's cap. Returns the run's summary with its score keys (as status_of names
    them), or None when there was nothing to do."""
    if times is not None and times < 1:
        raise ValueError("--times must be at least 1")
    record = load_record("runs", run)
    if record is None:
        raise LookupError(f"no run {run!r} launched from this machine (see `arx ls`)")
    task = load_task(Path(record["task_dir"]))
    if times is None and task.judge.final_grades <= 1:
        print(
            f"{task.name} reads its result from one grade ([judge] final_grades = 1): nothing "
            "to do (--times N grades its final submission again anyway)"
        )
        return None
    if record["judge"]["location"] != "modal":
        raise ValueError(
            "arx regrade asks a Modal judge, and this run was graded on its box, whose grading "
            "GPUs go back to the box when the run ends"
        )
    status = run_state(record, settings)
    if status is not None and status not in OVER:
        raise ValueError(f"{run} is {status}: grade its final submission again once it is over")
    judge = load_record("judges", record["judge"]["app"])
    if judge is None:
        raise LookupError(f"no local record of judge {record['judge']['app']}")

    payload = modal_payload(judge, run)
    final = final_submission(payload.get("records", []), task.judge)
    if final is None:
        raise LookupError(f"{run} has no final submission to grade again")
    final_grades = task.judge.final_grades
    ask_for_regrades(judge, final, payload.get("regrades", []), final_grades, times)
    while wait:
        payload = wait_for_regrades(judge, run, final)

        # A failed grade gave no answer (a judge or Modal fault), so it is asked for again,
        # within the cap, until final_grades grades have answered.
        if times is not None:
            break
        if not ask_for_regrades(judge, final, payload.get("regrades", []), final_grades, None):
            break
    if not wait:
        payload = modal_payload(judge, run)
    summary = summarize(payload.get("records", []), task.judge, payload.get("regrades", []))
    return {
        "summary": summary,
        "public_key": task.judge.public_key,
        "private_key": task.judge.private_key,
    }


def extra_wanted(extra: list[dict], final_grades: int) -> int:
    """How many more extra grades `arx regrade` asks for without --times: enough for
    final_grades grades that answered or are in flight, so a failed or cancelled one is replaced,
    but never more than final_grades extra grades of one submission over the run's life, so a
    submission whose grades always fail is not graded on and on."""
    useful = sum(item["status"] in (*ANSWERED, *IN_FLIGHT) for item in extra)
    return max(0, min(final_grades - 1 - useful, final_grades - len(extra)))


def ask_for_regrades(
    judge: dict,
    final: dict,
    regrades: list[dict],
    final_grades: int,
    times: int | None,
) -> int:
    """Ask the judge for `times` more grades of `final`, or without `times` for extra_wanted's
    number, and say what was done. Returns how many were asked for."""
    extra = extra_grades(final, regrades)
    wanted = times if times is not None else extra_wanted(extra, final_grades)
    if wanted > 0:
        made = request_regrades(judge, final, wanted)
        names = ", ".join(item["id"] for item in made)
        print(f"{final['id']}: the judge grades it {len(made)} more times ({names})", flush=True)
        return len(made)

    useful = 1 + sum(item["status"] in (*ANSWERED, *IN_FLIGHT) for item in extra)
    if useful >= final_grades:
        print(f"{final['id']} has its {final_grades} grades, answered or in flight")
    else:
        failed = sum(item["status"] == "failed" for item in extra)
        print(
            f"{final['id']}: {useful} of its {final_grades} grades answered or in flight, and "
            f"the {final_grades} extra grades one submission may be asked for are used "
            f"({failed} failed); --times N asks for more anyway"
        )
    return 0


def wait_for_regrades(judge: dict, run: str, final: dict) -> dict:
    """Read the judge every REGRADE_POLL_SECONDS until no extra grade of `final` is in flight,
    saying where they are whenever that changes. A read that fails is tried again: the grades go
    on without this. Returns the last read of the judge's records."""
    said = ""
    while True:
        try:
            payload = modal_payload(judge, run)
        except OSError as error:
            print(f"the judge could not be read ({error}); trying again", flush=True)
            time.sleep(REGRADE_POLL_SECONDS)
            continue
        extra = extra_grades(final, payload.get("regrades", []))
        count = Counter(item["status"] for item in extra)
        pending = sum(count[status] for status in IN_FLIGHT)
        answered = sum(count[status] for status in ANSWERED)
        line = (
            f"{final['id']}: {answered} extra grades answered, {count['failed']} failed, "
            f"{pending} in flight"
        )
        if line != said:
            print(line, flush=True)
            said = line
        if not pending:
            return payload
        time.sleep(REGRADE_POLL_SECONDS)


def log_command(run: str, settings: Settings, kind: str, follow: bool) -> list[str]:
    """The command that prints (or follows) one of a run's logs."""
    if kind == "proxy":
        refuse_proxy_log(load_record("runs", run) or {})
    record, box = open_run(run, settings)
    if kind == "proxy":
        follow_flag = " -f" if follow else ""
        return box.command_argv(f"docker logs{follow_flag} {record['run']}-proxy 2>&1")
    path = shlex.quote(f"{record['run_dir']}/logs/{LOG_FILES[kind]}")
    tail = "tail -n +1 -F" if follow else "cat"
    return box.command_argv(f"{tail} {path}")


def read_log(
    record: dict,
    box: Box,
    kind: str,
    offset: int = 0,
    timeout: float | None = None,
) -> bytes:
    """One of a run's logs from byte `offset` to its current end, read once.

    A viewer that polls keeps the offset of what it has and asks only for what was written
    since, so following a long transcript costs a few bytes a poll. Bytes, not text: an offset
    can land inside a multibyte character, and the caller decodes whole lines. A log that does
    not exist yet reads as empty. `timeout` bounds the read.
    """
    if kind == "proxy":
        refuse_proxy_log(record)
        source = f"docker logs {record['run']}-proxy 2>&1"
    else:
        path = shlex.quote(f"{record['run_dir']}/logs/{LOG_FILES[kind]}")
        source = f"cat {path} 2>/dev/null"
    command = f"{source} | tail -c +{int(offset) + 1}"
    argv = box.command_argv(command)
    try:
        result = subprocess.run(argv, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"on {box.name}: reading the {kind} log timed out") from error
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()[-2000:]
        raise RuntimeError(
            f"on {box.name}: reading the {kind} log exited {result.returncode}\n{detail}"
        )
    return result.stdout


def refuse_proxy_log(record: dict) -> None:
    """A Modal run has no proxy: its sandbox's allowlist lets it reach the hosts by name, and
    keeps no log of the requests."""
    if is_modal(record):
        raise ValueError(
            f"{record['run']} runs in a Modal sandbox, whose network is an allowlist with no "
            "proxy, so there is no request log"
        )


@dataclass(frozen=True)
class Prompt:
    """The instruction a run's agent was given, and where it was read: "box" (the copy the run
    was started with), "cache" (that copy, as last read on this machine) or "task" (the task
    directory here, which may have changed since the run started)."""

    text: str
    source: str


def read_prompt(record: dict, box: Box | None, timeout: float | None = None) -> Prompt:
    """The run's prompt: the instruction.md copied into the run when it started, which is what
    the supervisor gave Claude on stdin. When the box cannot be read (or `box` is None), the
    copy last read into arx's cache, else the task's instruction.md on this machine."""
    run = record["run"]
    if box is not None:
        path = shlex.quote(f"{record['run_dir']}/bin/instruction.md")
        try:
            result = box.run(f"cat {path}", check=False, timeout=timeout)
        except RuntimeError:
            result = None
        if result is not None and result.returncode == 0:
            cache.save_run(run, "prompt", result.stdout)
            return Prompt(result.stdout, "box")

    cached = cache.load_run(run, "prompt")
    if cached is not None and isinstance(cached.value, str):
        return Prompt(cached.value, "cache")
    local = Path(record["task_dir"]) / "instruction.md"
    if local.is_file():
        return Prompt(local.read_text(), "task")
    raise LookupError(f"no prompt for {run}: its box cannot be read and {local} does not exist")


def attach_command(run: str, settings: Settings) -> list[str]:
    """A shell in the agent's container, as the agent's user."""
    record = load_record("runs", run)
    if record is not None and is_modal(record):
        from arx.modal_runs import attach_argv

        return attach_argv(record, settings)
    record, box = open_run(run, settings)
    command = (
        f"docker exec -it -u {shlex.quote(record['agent_user'])} -e HOME=/arx/home "
        f"{record['run']}-main bash"
    )
    return box.command_argv(command, tty=True)


def pull_run(
    run: str,
    settings: Settings,
    destination: Path,
    snapshots: bool = False,
    artifacts: bool = True,
    max_file_bytes: int | None = None,
) -> Path:
    """Copy a run's directory, its artifacts as they are now, and its graded records to here, with
    each grade's report.json and verifier folder (see pull_reports, pull_verifier_folders). With
    `snapshots`, every submission and tool call as it was sent too (see pull_snapshots). Without
    `artifacts`, the artifacts are left out, and with `max_file_bytes` every file of the run
    directory larger than that, so the small parts (logs, state, transcripts, records) of a run
    whose checkpoints are many GB can be had alone. A Modal run's reader sandbox is ended after."""
    record, box = open_run(run, settings)
    try:
        return pull_from(record, box, settings, destination, snapshots, artifacts, max_file_bytes)
    finally:
        if is_modal(record):
            from arx.modal_runs import release

            release(box)


def pull_from(
    record: dict,
    box: Box,
    settings: Settings,
    destination: Path,
    snapshots: bool,
    artifacts: bool,
    max_file_bytes: int | None,
) -> Path:
    """pull_run, from the run's box once it is reached."""
    run = record["run"]
    task = load_task(Path(record["task_dir"]))
    run_dir = record["run_dir"]
    if isinstance(box, ModalBox) and box.source == "mirror":
        print(f"note: {run} is read from its mirror, which holds no artifacts")
        artifacts = False
    else:
        box.run(f"rm -rf {run_dir}/artifacts && mkdir -p {run_dir}/artifacts")
    if artifacts and is_modal(record):
        from arx.modal_runs import copy_artifacts_command

        box.run(copy_artifacts_command(record, [item.source for item in task.artifacts]))
    elif artifacts:
        for artifact in task.artifacts:
            source = artifact.source.rstrip("/")
            target = f"{run_dir}/artifacts/{Path(source).name}"
            box.run(f"docker cp {record['run']}-main:{shlex.quote(source)} {target}", check=False)

    local = destination / run

    # The agent's own copy of its credential stays on the box too (arx.agents: `secrets`).
    agent_secrets = (
        () if record["agent_kind"] == ORACLE else load_agent(record["agent_kind"]).secrets
    )
    excludes = (
        "secrets.env",
        "secrets",
        "judge/judge.env",
        *(f"/home/{path}" for path in agent_secrets),
    )
    box.download(run_dir, local, excludes=excludes, max_file_bytes=max_file_bytes)
    records, regrades = run_grades(record, box, settings)
    (local / "records.json").write_text(json.dumps(records, indent=2) + "\n")
    if regrades:
        (local / "regrades.json").write_text(json.dumps(regrades, indent=2) + "\n")
    calls = []
    if task.tools:
        calls = run_calls(record, box, settings)
        (local / "tool_calls.json").write_text(json.dumps(calls, indent=2) + "\n")
    summary = summarize(records, task.judge, regrades)
    (local / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    graded = [*records, *calls, *regrades]
    pulls = [
        pull_reports(record, graded, local, settings),
        pull_verifier_folders(record, graded, local, settings),
    ]
    if snapshots:
        pulls.append(pull_snapshots(record, [*records, *calls], local, settings))

    report_pulls(pulls, local)
    return local


def report_pulls(pulls: list[Pulled], local: Path) -> None:
    """Print what each kind of file came to, and fail when any that the run's records say exist
    is missing, so a partial pull never looks complete."""
    for pulled in pulls:
        print(pulled.summary())

    missing = sum(len(pulled.missing) for pulled in pulls)
    if missing:
        raise RuntimeError(
            f"{missing} of the files the run's records say exist were not pulled (the rest of the "
            f"run is in {local}); `arx pull` again fetches only what is missing"
        )


# Where a pulled run keeps each kind of graded record, by the first letter of its id.
REPORT_FOLDERS = {"s": "submissions", "t": "tool_calls", "r": "regrades"}

# How many missing ids a pull's summary names before it only counts the rest.
MISSING_LISTED = 20


@dataclass
class Pulled:
    """What one kind of file came to in a pull: how many the run's records say exist, how many of
    those were already here intact (and so not fetched again), and why each one still missing is
    missing, by record id."""

    kind: str
    expected: int = 0
    already_here: int = 0
    missing: dict[str, str] = field(default_factory=dict)

    def summary(self) -> str:
        line = f"{self.kind}: {self.expected - len(self.missing)} of {self.expected} pulled"
        if self.already_here:
            line += f" ({self.already_here} already here)"
        if self.missing:
            names = sorted(self.missing)
            more = len(names) - MISSING_LISTED
            line += f"; missing {', '.join(names[:MISSING_LISTED])}"
            if more > 0:
                line += f" and {more} more"
        return line


def report_folder(local: Path, graded: dict) -> Path:
    """Where a pulled run keeps what belongs to one graded record: a submission's folder, which
    `--snapshots` also fills, a tool call's (ids starting with "t") or an extra grade's ("r")."""
    kind = REPORT_FOLDERS[graded["id"][0]]
    return local / kind / graded["agent"] / graded["id"]


def copy_problem(path: Path, size: int | None, sha256: str | None) -> str:
    """Why a local copy of a file is not the one its record describes, "" when it is. A record
    without a sha256 (from an older judge) has only the size, or nothing, to check against."""
    if not path.is_file():
        return "not here"

    actual_size = path.stat().st_size
    if size is not None and actual_size != size:
        return f"the copy is {actual_size} bytes, not the record's {size}"
    if sha256:
        actual = file_sha256(path)
        if actual != sha256:
            return f"the copy's sha256 is {actual}, not the record's {sha256}"
    return ""


def fetch_checked(
    judge: dict,
    wanted: dict[str, VolumeFile],
    check: Callable[[str], str],
    what: str,
    settings: Settings,
) -> dict[str, str]:
    """Fetch each record's file (by record id) from a Modal judge's state volume and check the
    copy, fetching again the ones whose copy is wrong, SNAPSHOT_TRIES times in all (a Modal read
    has been seen to end a block early and leave it zeros). `check` takes a record id and says
    why its copy is wrong, "" when it is intact, removing a wrong copy. Returns why each record
    whose file was not had intact is missing, by id."""
    missing: dict[str, str] = {}
    pending = dict(wanted)
    for attempt in range(1, SNAPSHOT_TRIES + 1):
        errors = fetch_volume_files(state_volume(judge), list(pending.values()), settings)
        wrong = {}
        for key, item in pending.items():
            if item.remote in errors:
                missing[key] = errors[item.remote]
                continue

            problem = check(key)
            if problem:
                print(f"{key}: {what}, try {attempt} of {SNAPSHOT_TRIES}: {problem}")
                missing[key] = f"no intact copy in {SNAPSHOT_TRIES} tries ({problem})"
                wrong[key] = item
            else:
                missing.pop(key, None)

        pending = wrong
        if not pending:
            break
    return missing


def pull_reports(record: dict, graded: list[dict], local: Path, settings: Settings) -> Pulled:
    """The report.json of every submission and tool call whose record says one is kept, as the
    grader wrote it, into local/submissions/<agent>/<id>/ (a tool call's into local/tool_calls/).
    A box judge's are already in the pulled judge/state/ folder. A Modal judge keeps them on its
    state volume: those not already here with the record's size and sha256 are fetched together
    (fetch_checked). A report that cannot be had is named and the pull goes on."""
    kept = {item["id"]: item for item in graded if (item.get("report") or {}).get("kept")}
    judge = record["judge"]
    pulled = Pulled("reports", expected=len(kept))

    def report_problem(key: str) -> str:
        note = kept[key]["report"]
        path = report_folder(local, kept[key]) / REPORT_FILE
        problem = copy_problem(path, note.get("bytes"), note.get("sha256"))
        if problem:
            path.unlink(missing_ok=True)
        return problem

    if judge["location"] == "box":
        for key, item in kept.items():
            source = local / "judge" / "state" / item["run"] / item["agent"] / key
            target = report_folder(local, item)
            try:
                target.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / REPORT_FILE, target / REPORT_FILE)
            except OSError as error:
                pulled.missing[key] = str(error)
    else:
        wanted = {}
        for key, item in kept.items():
            if report_problem(key):
                target = report_folder(local, item) / REPORT_FILE
                wanted[key] = VolumeFile(f"{record_folder(item)}/{REPORT_FILE}", target)
            else:
                pulled.already_here += 1
        pulled.missing = fetch_checked(judge, wanted, report_problem, "report", settings)

    for key, why in pulled.missing.items():
        print(f"{key}: report not pulled: {why}")
    return pulled


def pull_verifier_folders(
    record: dict,
    graded: list[dict],
    local: Path,
    settings: Settings,
) -> Pulled:
    """Every graded record's verifier folder, as its grader left it, into verifier/ beside its
    report.json (report_folder), the same from either judge: the folder's plain files (a box
    judge's are in the pulled judge/state/ folder; a box judge from before the note kept them
    too), or a Modal judge's archive of them, fetched from its state volume (fetch_checked),
    checked against the record's sha256 and unpacked. A Modal judge's folder already here with
    the files and bytes its record names is not fetched again. One that cannot be had intact is
    named and the pull goes on."""
    judge = record["judge"]
    pulled = Pulled("verifier folders")

    if judge["location"] == "box":
        for item in graded:
            source = local / "judge" / "state" / item["run"] / item["agent"] / item["id"]
            target = report_folder(local, item) / VERIFIER_FOLDER
            if (source / VERIFIER_FOLDER).is_dir():
                pulled.expected += 1
                try:
                    copy_verifier_folder(source / VERIFIER_FOLDER, target)
                except OSError as error:
                    pulled.missing[item["id"]] = str(error)
            elif (item.get("verifier") or {}).get("kept"):
                pulled.expected += 1
                pulled.missing[item["id"]] = "not in the pulled judge/state/ folder"
    else:
        kept = {item["id"]: item for item in graded if (item.get("verifier") or {}).get("kept")}
        pulled.expected = len(kept)

        def archive_problem(key: str) -> str:
            note = kept[key]["verifier"]
            archive = report_folder(local, kept[key]) / VERIFIER_ARCHIVE
            problem = copy_problem(archive, note.get("packed_bytes"), note["sha256"])
            if problem:
                archive.unlink(missing_ok=True)
            return problem

        wanted = {}
        for key, item in kept.items():
            target = report_folder(local, item) / VERIFIER_FOLDER
            if verifier_folder_problem(target, item["verifier"]):
                source = f"{record_folder(item)}/{VERIFIER_ARCHIVE}"
                wanted[key] = VolumeFile(source, target.parent / VERIFIER_ARCHIVE)
            else:
                pulled.already_here += 1
        pulled.missing = fetch_checked(judge, wanted, archive_problem, "verifier folder", settings)

        for key in wanted.keys() - pulled.missing.keys():
            target = report_folder(local, kept[key]) / VERIFIER_FOLDER
            archive = target.parent / VERIFIER_ARCHIVE
            try:
                shutil.rmtree(target, ignore_errors=True)
                unpack_verifier(archive, target)
            except (OSError, RuntimeError, EOFError, tarfile.TarError, zlib.error) as error:
                shutil.rmtree(target, ignore_errors=True)
                pulled.missing[key] = str(error)
            finally:
                archive.unlink(missing_ok=True)

    for key, why in pulled.missing.items():
        print(f"{key}: verifier folder not pulled: {why}")
    return pulled


def verifier_folder_problem(folder: Path, note: dict) -> str:
    """Why an unpacked verifier folder is not the one its record describes, "" when it holds as
    many plain files and bytes as the record says were kept (its archive is gone once unpacked,
    so these are what is left to check)."""
    if not folder.is_dir():
        return "not here"

    files, _ = verifier_files(folder)
    size = sum(file_size for _, file_size in files)
    if (len(files), size) != (note.get("files"), note.get("bytes")):
        return f"{len(files)} files of {size} bytes, not the record's"
    return ""


def copy_verifier_folder(source: Path, target: Path) -> None:
    """A box judge's verifier folder copied as a Modal judge's archive holds it: its plain files,
    no link followed."""
    shutil.rmtree(target, ignore_errors=True)
    files, _ = verifier_files(source)
    for relative, _ in files:
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, destination, follow_symlinks=False)


def unpack_verifier(archive: Path, target: Path) -> None:
    """A packed verifier folder unpacked under `target`. It was packed in a grading container,
    where whatever the grade ran could have changed it, so it is read as untrusted: plain files
    only, every path inside `target` (tarfile's data filter), and no more than
    MAX_VERIFIER_READ_BYTES in all, which its members declare before anything is written."""
    with tarfile.open(archive, mode="r:gz") as packed:
        members = packed.getmembers()
        not_files = [member.name for member in members if not member.isfile()]
        if not_files:
            raise RuntimeError(f"the archive holds what is not a plain file: {not_files[0][:200]}")
        declared = sum(member.size for member in members)
        if declared > MAX_VERIFIER_READ_BYTES:
            raise RuntimeError(f"the archive's files declare {declared:,} bytes, over the limit")

        target.mkdir(parents=True, exist_ok=True)
        packed.extractall(target, filter="data")


def pull_snapshots(record: dict, records: list[dict], local: Path, settings: Settings) -> Pulled:
    """Every submission and tool call of the run as the agent sent it, into
    local/submissions/<agent>/<id>/ (a tool call's into local/tool_calls/): the snapshot itself
    and its files unpacked in files/ (paths as they were, so the library is at files/app/...),
    ready to grade again after the run. A box judge's are already in the pulled judge/state/
    folder. A Modal judge keeps them on its state volume (fetch_modal_snapshots); one already
    here with its record's sha256 is not fetched again. Each is checked against its record's
    sha256; one that cannot be had intact is named and the others are still pulled, so a bad copy
    is never passed off as the submission."""
    judge = record["judge"]
    pulled = Pulled("snapshots", expected=len(records))

    if judge["location"] != "box":
        pulled.missing, pulled.already_here = fetch_modal_snapshots(judge, records, local, settings)

    for submission in records:
        if submission["id"] in pulled.missing:
            continue

        target = report_folder(local, submission)
        try:
            if judge["location"] == "box":
                source = local / "judge" / "state" / submission["run"] / submission["agent"]
                source = source / submission["id"]
                snapshot = copy_snapshot(source, target)
                check_snapshot(snapshot, submission)
            else:
                snapshot = local_snapshot(target)

            # Unpacked fresh, then checked once more now that nothing will write to it again:
            # a copy that changed after its first check is not kept either.
            shutil.rmtree(target / "files", ignore_errors=True)
            unpack_snapshot(snapshot, target / "files")
            check_snapshot(snapshot, submission)
        except (OSError, RuntimeError, EOFError, tarfile.TarError, zlib.error) as error:
            shutil.rmtree(target / "files", ignore_errors=True)
            pulled.missing[submission["id"]] = str(error)

    for key, why in pulled.missing.items():
        print(f"{key}: snapshot not pulled: {why}")
    return pulled


def fetch_modal_snapshots(
    judge: dict,
    records: list[dict],
    local: Path,
    settings: Settings,
) -> tuple[dict[str, str], int]:
    """A Modal judge's snapshots of these records into their folders (report_folder): each one's
    snapshot.tar.gz, or for a large upload its snapshot.parts folder, checked against the record's
    sha256 and fetched again when wrong (fetch_checked). One already here with its record's sha256
    is left as it is. Returns why each one not had intact is missing, by id, and how many were
    already here."""
    by_id = {submission["id"]: submission for submission in records}
    already_here = 0
    wanted = {}
    for key, submission in by_id.items():
        target = report_folder(local, submission)
        here = local_snapshot(target)
        if submission.get("sha256") and here.exists() and not snapshot_problem(here, submission):
            already_here += 1
            continue

        remove_snapshot(target / "snapshot.tar.gz")
        remove_snapshot(target / "snapshot.parts")
        source = f"{record_folder(submission)}/snapshot.tar.gz"
        wanted[key] = VolumeFile(source, target / "snapshot.tar.gz")

    def fetched_problem(key: str) -> str:
        snapshot = local_snapshot(report_folder(local, by_id[key]))
        why = snapshot_problem(snapshot, by_id[key])
        if why:
            remove_snapshot(snapshot)
        return why

    missing = fetch_checked(judge, wanted, fetched_problem, "snapshot", settings)

    # A large upload is kept in parts, in a folder: the one file is not on the volume.
    in_parts = {}
    for key, error in missing.items():
        if missing_on_volume(error):
            target = report_folder(local, by_id[key])
            source = f"{record_folder(by_id[key])}/snapshot.parts"
            in_parts[key] = VolumeFile(source, target / "snapshot.parts", folder=True)
    for key in in_parts:
        del missing[key]
    missing.update(fetch_checked(judge, in_parts, fetched_problem, "snapshot", settings))
    return missing, already_here


def local_snapshot(target: Path) -> Path:
    """Where a pulled snapshot is in its record's folder: its parts when it came in parts."""
    parts = target / "snapshot.parts"
    return parts if parts.is_dir() else target / "snapshot.tar.gz"


def remove_snapshot(snapshot: Path) -> None:
    if snapshot.is_dir():
        shutil.rmtree(snapshot)
    else:
        snapshot.unlink(missing_ok=True)


def snapshot_problem(snapshot: Path, submission: dict) -> str:
    """Why a pulled snapshot is not the one its record describes, "" when it is. A record from
    before sha256s were kept has nothing to check against."""
    expected = submission.get("sha256")
    if not expected:
        return ""
    if not snapshot.exists():
        return "not here"

    pieces = snapshot_pieces(snapshot)
    size = sum(piece.stat().st_size for piece in pieces)
    expected_size = submission.get("size_bytes", size)
    actual = snapshot_sha256(snapshot)
    if size != expected_size or actual != expected:
        return (
            f"the copy ({size} bytes in {len(pieces)} piece(s), sha256 {actual}) is not the "
            f"record's ({expected_size} bytes, sha256 {expected})"
        )
    return ""


def check_snapshot(snapshot: Path, submission: dict) -> None:
    """Raise, removing the copy, when a pulled snapshot is not its record's (snapshot_problem)."""
    problem = snapshot_problem(snapshot, submission)
    if problem:
        remove_snapshot(snapshot)
        raise RuntimeError(problem)


def snapshot_pieces(snapshot: Path) -> list[Path]:
    """A snapshot's files in the order they join up: the one file, or its parts in order."""
    return sorted(snapshot.glob("part-*")) if snapshot.is_dir() else [snapshot]


def snapshot_sha256(snapshot: Path) -> str:
    """A snapshot's sha256 as submit computed it: of the file, or of its parts in order."""
    digest = hashlib.sha256()
    for piece in snapshot_pieces(snapshot):
        with piece.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def copy_snapshot(source: Path, target: Path) -> Path:
    """A box judge's stored snapshot (a file, or a folder of parts) copied to target."""
    target.mkdir(parents=True, exist_ok=True)
    for name in ("snapshot.tar.gz", "snapshot.parts"):
        stored = source / name
        if stored.is_file():
            shutil.copyfile(stored, target / name)
            return target / name
        if stored.is_dir():
            shutil.copytree(stored, target / name, dirs_exist_ok=True)
            return target / name
    raise FileNotFoundError(f"no snapshot in {source}")


def unpack_snapshot(snapshot: Path, files: Path) -> None:
    """A snapshot's files, unpacked under `files`: one tar file, gzipped or plain, or a folder of
    parts read back in order."""
    files.mkdir(parents=True, exist_ok=True)
    if snapshot.is_dir():
        with tempfile.TemporaryFile() as joined:
            for part in snapshot_pieces(snapshot):
                with part.open("rb") as handle:
                    shutil.copyfileobj(handle, joined)
            joined.seek(0)
            with tarfile.open(fileobj=joined, mode="r:*") as archive:
                archive.extractall(files, filter="data")
        return
    with tarfile.open(snapshot, mode="r:*") as archive:
        archive.extractall(files, filter="data")
