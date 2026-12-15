"""The Docker Compose project for one run, written as JSON (which Compose reads like YAML).

    main    the task's environment image; PID 1 is the supervisor, the agent runs as the task's user
    proxy   the only way out when the agent's network is not public: allowed hosts only
    judge   only when the task grades on the box: the judge server, grading through Docker

`main` is on the `default` network, which is internal (no route out), so a task's own sidecars from
environment/docker-compose.yaml land next to it without extra wiring, as they do in Harbor. The
repositories a task declares in [[models]] are mounted read-only into `main` and into every grading
container, each from its folder of the box's shared cache (models.py) and nothing else of it, so a
run never reads a model another task fetched there.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from arx.judge.grading import artifact_paths, max_unpacked_bytes
from arx.models import container_env, container_mounts
from arx.task import Task, tools_json
from arx.tpu import MEMORY_POLICY_CAPABILITY, OPEN_FILES, VBAR_SOCKET_DIR, BoxTpu

PROXY_PORT = 3128
PROXY_URL = f"http://proxy:{PROXY_PORT}"

# Where the agent's CLI is mounted in `main` (images.install_agent).
TOOLS_DIR = "/arx/tools"
NO_PROXY = "judge,localhost,127.0.0.1"

# /dev/shm in `main` is a quarter of the run's memory, at most this (and this when the run has no
# memory limit): Docker's 64 MB default crashes shared-memory multiprocessing.
SHM_MAX_MB = 16 * 1024
DOCKER_SHM_MB = 64


@dataclass(frozen=True)
class RunPlan:
    """Everything decided before a run starts."""

    run: str
    agent: str
    task: Task
    box_name: str
    run_dir: str
    task_dir: str
    environment_image: str
    agent_kind: str
    model: str | None
    agent_user: str
    budget_seconds: int
    agent_gpus: tuple[int, ...]
    cpus: float | None
    memory_mb: int | None
    network_mode: str
    allowed_hosts: tuple[str, ...]
    judge_url: str

    # The agent CLI's folder on the box (images.install_agent) and its adapter's environment;
    # neither for an oracle run.
    agent_tools: str | None = None
    agent_env: dict[str, str] = field(default_factory=dict)
    judge_image: str | None = None
    grading_image: str | None = None
    judge_gpus: tuple[int, ...] = ()

    # The box's TPU slice, when the task asks for one: `main` gets all of it (tpu.py).
    tpu: BoxTpu | None = None

    # The box's model cache, when the task declares models: its containers get the folders of the
    # declared repositories, never the cache itself.
    models_dir: str | None = None


def compose_project(plan: RunPlan) -> dict:
    services = {"main": _main_service(plan)}
    if plan.network_mode != "public":
        services["proxy"] = _proxy_service(plan)
    if plan.task.judge.location == "box":
        services["judge"] = _judge_service(plan)
    return {
        "name": plan.run,
        "services": services,
        "networks": {"default": {"internal": True}, "outside": {}},
    }


def compose_text(plan: RunPlan) -> str:
    return json.dumps(compose_project(plan), indent=2) + "\n"


def main_environment(plan: RunPlan) -> dict[str, str]:
    """The environment arx gives the agent's container, on any backend: the task's, the
    adapter's, arx's own settings and the model cache's. How the container reaches the network
    (the proxy, on EC2) is the backend's to add."""
    task = plan.task
    environment = {
        **task.environment_env,
        **plan.agent_env,
        "ARX_RUN": plan.run,
        "ARX_AGENT": plan.agent,
        "ARX_AGENT_KIND": plan.agent_kind,
        "ARX_MODEL": plan.model or "",
        "ARX_AGENT_USER": plan.agent_user,
        "ARX_WORKDIR": task.workdir or "",
        "ARX_TOOLS": TOOLS_DIR,
        "ARX_NETWORK_MODE": plan.network_mode,
        "ARX_JUDGE_URL": plan.judge_url,
        "ARX_ARTIFACTS": json.dumps(
            [{"source": item.source, "exclude": list(item.exclude)} for item in task.artifacts]
        ),
        "ARX_TASK_TOOLS": tools_json(task),
        "ARX_COMPRESS": "1" if task.judge.compress else "0",
        # For submit and choose to say where and how many grade at once and which submission counts.
        "ARX_MAX_PARALLEL": str(task.judge.max_parallel),
        "ARX_FINAL": task.judge.final,
        "ARX_JUDGE_LOCATION": task.judge.location,
        "ARX_SUBMIT_AT_END": "1" if task.judge.submit_at_end else "0",
    }
    if not task.judge.queue:
        environment["ARX_QUEUE"] = "0"
    if plan.models_dir:
        environment.update(container_env())
    return environment


def command_links(task: Task) -> list[tuple[str, str]]:
    """arx's commands on the agent's PATH: each one's path under the run's bin/ and where the
    agent's container has it."""
    names = ["clock"]

    # A task graded once at the end gives the agent no submit or choose (the supervisor sends the
    # artifacts itself, with /arx/bin/submit), and a task where no submission is the result gives
    # it no choose.
    names += [
        name
        for name in ("submit", "choose")
        if task.judge.agent_submits and not (name == "choose" and task.judge.final == "none")
    ]
    names.append("finish")
    links = [(name, f"/usr/local/bin/{name}") for name in names]
    links += [(f"task-tools/{tool.name}", f"/usr/local/bin/{tool.name}") for tool in task.tools]
    return links


def _main_service(plan: RunPlan) -> dict:
    task = plan.task
    environment = main_environment(plan)
    if plan.network_mode != "public":
        for name in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
            environment[name] = PROXY_URL
        environment["NO_PROXY"] = NO_PROXY
        environment["no_proxy"] = NO_PROXY

    run_dir = plan.run_dir
    volumes = [
        f"{run_dir}/bin:/arx/bin:ro",
        f"{run_dir}/state:/arx/state",
        f"{run_dir}/logs:/arx/logs",
        f"{run_dir}/home:/arx/home",
        f"{run_dir}/secrets:/arx/secrets",
        *(f"{run_dir}/bin/{source}:{target}:ro" for source, target in command_links(task)),
    ]
    if plan.agent_tools:
        volumes.append(f"{plan.agent_tools}:{TOOLS_DIR}:ro")
    if plan.models_dir:
        volumes += container_mounts(plan.models_dir, task.models)
    if plan.agent_kind == "oracle":
        volumes.append(f"{plan.task_dir}/solution:/solution:ro")
    if plan.tpu:
        # The directory of the host's vBar agent's socket (tpu.py), under the same path.
        volumes.append(f"{VBAR_SOCKET_DIR}:{VBAR_SOCKET_DIR}:ro")
    if task.judge.location == "box" and not task.judge.hidden:
        volumes.append(f"{plan.task_dir}/tests:/tests:ro")

    service = {
        "image": plan.environment_image,
        "container_name": f"{plan.run}-main",
        "user": "root",
        "entrypoint": ["bash", "/arx/bin/supervise.sh"],
        "command": [],
        "environment": environment,
        "env_file": [f"{run_dir}/secrets.env"],
        "volumes": volumes,
        "networks": ["default"] if plan.network_mode != "public" else ["default", "outside"],
        "restart": "unless-stopped",
        "stop_grace_period": "30s",
        "shm_size": shm_size(plan.memory_mb),
        "deploy": {"resources": _resources(plan.cpus, plan.memory_mb, plan.agent_gpus)},
    }
    if task.workdir:
        service["working_dir"] = task.workdir
    # main starts once what it calls in its first second answers. An agent that finds its only
    # way out refused does not always try again: Antigravity, refreshing its sign-in through a
    # proxy that was not listening yet, asked for a new sign-in instead (2026-12-06).
    waits_for = []
    if plan.network_mode != "public":
        waits_for.append("proxy")
    if task.judge.location == "box":
        waits_for.append("judge")
    if waits_for:
        service["depends_on"] = {name: {"condition": "service_healthy"} for name in waits_for}
    if plan.tpu:
        # What a container needs to drive the chips (tpu.py): their device nodes, no limit on
        # locked memory, room for open files, a say in where its memory lives, libtpu's settings
        # for the slice. Those settings name the vBar agent's socket, which is among the
        # volumes and needs no network: the run's networks are as on any box.
        service["devices"] = [f"{device}:{device}" for device in plan.tpu.devices]
        service["ulimits"] = {
            "memlock": {"soft": -1, "hard": -1},
            "nofile": {"soft": OPEN_FILES, "hard": OPEN_FILES},
        }
        service["cap_add"] = [MEMORY_POLICY_CAPABILITY]
        environment.update(plan.tpu.environment)
    return service


def shm_size(memory_mb: int | None) -> str:
    """The size of `main`'s /dev/shm. Agents that share arrays between processes (joblib, a
    DataLoader's workers, multiprocessing.shared_memory) need far more than Docker's 64 MB; its
    pages count against the run's memory limit, so a quarter of it leaves room for the rest."""
    if not memory_mb:
        return f"{SHM_MAX_MB}m"
    return f"{max(DOCKER_SHM_MB, min(memory_mb // 4, SHM_MAX_MB))}m"


def _proxy_service(plan: RunPlan) -> dict:
    allow_flags = [flag for host in plan.allowed_hosts for flag in ("--allow", host)]
    return {
        "image": "python:3.12-slim",
        "container_name": f"{plan.run}-proxy",
        "command": ["python", "-u", "/arx/proxy.py", "--port", str(PROXY_PORT), *allow_flags],
        "volumes": [f"{plan.run_dir}/bin/proxy.py:/arx/proxy.py:ro"],
        "networks": ["default", "outside"],
        "restart": "unless-stopped",
        # Healthy once it accepts a connection: main waits for that (_main_service).
        "healthcheck": {
            "test": [
                "CMD",
                "python",
                "-c",
                f"import socket; socket.create_connection(('localhost', {PROXY_PORT}), 2).close()",
            ],
            "interval": "1s",
            "timeout": "3s",
            "retries": 30,
        },
    }


def _judge_service(plan: RunPlan) -> dict:
    task = plan.task
    resources = task.verifier_resources
    judge_dir = f"{plan.run_dir}/judge"
    grader_mounts = container_mounts(plan.models_dir, task.models) if plan.models_dir else []
    grader_env = container_env() if plan.models_dir else {}
    grader_env.update(task.verifier_env)
    grader_env["ARX_ARTIFACT_PATHS"] = artifact_paths(task.artifacts)
    grader_env["ARX_MAX_UNPACKED_BYTES"] = str(max_unpacked_bytes(task.judge.max_submission_gb))

    environment = {
        "ARX_JUDGE_STATE": f"{judge_dir}/state",
        "ARX_JUDGE_PUBLIC_KEY": task.judge.public_key,
        "ARX_JUDGE_SCORED": "0" if task.judge.final == "none" else "1",
        "ARX_JUDGE_SHOWN_KEYS": json.dumps(list(task.judge.shown_keys)),
        "ARX_JUDGE_MAX_PARALLEL": str(task.judge.max_parallel),
        "ARX_JUDGE_MAX_TOTAL": str(task.judge.max_total),
        "ARX_JUDGE_MAX_GRADES": str(task.judge.max_grades),
        "ARX_JUDGE_SHOWN_FILE": task.judge.shown_file,
        "ARX_GRADE_TIMEOUT_SEC": str(int(task.verifier_timeout_sec)),
        "ARX_GRADER_IMAGE": plan.grading_image or "",
        "ARX_GRADE_SCRIPT": f"{judge_dir}/grade.sh",
        "ARX_GRADER_GPUS": ",".join(str(gpu) for gpu in plan.judge_gpus),
        "ARX_GRADER_CPUS": str(resources.cpus or ""),
        "ARX_GRADER_MEMORY_MB": str(resources.memory_mb or ""),
        "ARX_GRADER_USER": task.verifier_user or "",
        "ARX_VERIFIER_ENV": json.dumps(grader_env),
        "ARX_GRADER_MOUNTS": json.dumps(grader_mounts),
        "ARX_TESTS_DIR": "" if task.tests_have_own_image else f"{plan.task_dir}/tests",
        "ARX_JUDGE_TOOLS": tools_json(task),
        "ARX_JUDGE_MAX_SUBMISSION_GB": str(task.judge.max_submission_gb),
    }
    if not task.judge.queue:
        environment["ARX_JUDGE_QUEUE"] = "0"
    return {
        "image": plan.judge_image,
        "container_name": f"{plan.run}-judge",
        "environment": environment,
        "env_file": [f"{judge_dir}/judge.env"],
        "volumes": [
            "/var/run/docker.sock:/var/run/docker.sock",
            f"{judge_dir}:{judge_dir}",
        ],
        "networks": ["default"],
        "restart": "unless-stopped",
        "healthcheck": {
            "test": [
                "CMD",
                "python",
                "-c",
                "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')",
            ],
            "interval": "2s",
            "start_period": "30s",
            "retries": 30,
        },
    }


def _resources(cpus: float | None, memory_mb: int | None, gpus: tuple[int, ...]) -> dict:
    resources: dict[str, object] = {}
    limits: dict[str, str] = {}
    if cpus:
        limits["cpus"] = str(cpus)
    if memory_mb:
        limits["memory"] = f"{memory_mb}m"
    if limits:
        resources["limits"] = limits
    if gpus:
        resources["reservations"] = {
            "devices": [
                {
                    "driver": "nvidia",
                    "device_ids": [str(gpu) for gpu in gpus],
                    "capabilities": ["gpu"],
                }
            ]
        }
    return resources
