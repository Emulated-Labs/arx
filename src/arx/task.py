"""A task on disk, in Harbor's layout (task.toml, instruction.md, environment/, tests/, solution/).

Only the fields arx acts on are read. Three tables are arx's own: [judge], which says where
submissions are graded while the agent works, [[models]], the Hugging Face repositories the task
reads at run time (see models.py), and [[tools]], commands the agent can use while it works that
never count as submissions. Harbor ignores all three, so a task still loads there.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

NETWORK_MODES = ("no-network", "public", "allowlist")
JUDGE_LOCATIONS = ("modal", "box")
FINAL_RULES = ("best-public", "best-private", "last", "designated", "none")
REPO_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
TOOL_KINDS = ("evaluate",)
TOOL_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
PARAM_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
PARAM_TYPES = {"int": int, "float": float, "str": str, "bool": bool}

# Commands arx itself puts on the agent's PATH, which a task tool may not shadow.
RESERVED_COMMANDS = ("submit", "choose", "clock", "finish", "msg", "task_tool")

# The spellings of a TPU generation that Harbor's GKE environment takes, as arx's one name for it.
TPU_TYPES = {"v6e": "v6e", "trillium": "v6e", "tpu-v6e-slice": "v6e"}
TPU_TOPOLOGY_PATTERN = re.compile(r"^[1-9]\d*(x[1-9]\d*){1,2}$")


@dataclass(frozen=True)
class Tpu:
    """A TPU slice, from [environment.tpu] as Harbor reads it: the chip generation, and the grid
    the slice's chips are wired in ("2x2" is four chips). A run gets the whole slice (tpu.py)."""

    type: str
    topology: str

    @property
    def chips(self) -> int:
        return math.prod(int(side) for side in self.topology.split("x"))

    @property
    def accelerator_type(self) -> str:
        """Google's name for the slice: the generation and its chip count, as in "v6e-4"."""
        return f"{self.type}-{self.chips}"


@dataclass(frozen=True)
class Resources:
    cpus: float | None = None
    memory_mb: int | None = None
    storage_mb: int | None = None
    gpus: int = 0
    gpu_types: tuple[str, ...] = ()
    tpu: Tpu | None = None

    @property
    def gpu_type(self) -> str | None:
        return self.gpu_types[0] if self.gpu_types else None


@dataclass(frozen=True)
class Artifact:
    """A path the agent leaves behind that is graded, as in Harbor's `artifacts` list."""

    source: str
    exclude: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelRepo:
    """A Hugging Face model repository the task reads at run time, from [[models]]. It is fetched
    once per box and once for Modal judges, then mounted read-only (see models.py).

    `revision` pins a commit (None follows `main` as it was when first fetched); `include` keeps
    only the files matching these glob patterns (all files when empty), as `allow_patterns` does
    in huggingface_hub."""

    repo: str
    revision: str | None = None
    include: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolParam:
    """One option of a task tool: `--<name> <value>` on the agent's command line."""

    name: str
    type: str
    default: object = None
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[object, ...] = ()
    description: str = ""

    def describe(self) -> str:
        """The option as the agent's instruction lists it."""
        bounds = []
        if self.choices:
            bounds.append("one of " + ", ".join(str(choice) for choice in self.choices))
        if self.minimum is not None and self.maximum is not None:
            bounds.append(f"{_number(self.minimum)} to {_number(self.maximum)}")
        elif self.minimum is not None:
            bounds.append(f"at least {_number(self.minimum)}")
        elif self.maximum is not None:
            bounds.append(f"at most {_number(self.maximum)}")
        if self.default is not None:
            bounds.append(f"default {self.default}")
        detail = f"{self.type}" + (f", {', '.join(bounds)}" if bounds else "")
        option = f"--{self.name.replace('_', '-')} ({detail})"
        return f"{option}, {self.description}" if self.description else option


@dataclass(frozen=True)
class TaskTool:
    """A command the agent can run while it works, from [[tools]]; it never counts as a
    submission. An `evaluate` tool grades the artifacts as they are on disk, the way `submit` would
    send them, with the task's own tests/test.sh, which finds the tool's name in ARX_TOOL and its
    options in ARX_TOOL_PARAMS (JSON); the agent sees the result as it sees a grade."""

    name: str
    kind: str
    description: str
    params: tuple[ToolParam, ...] = ()

    # Calls each run may make; 0 for no limit. A call that failed (a judge fault) or that matched
    # an earlier one does not count.
    budget_calls: int = 0

    # Calls in flight at once for each run, apart from its submissions.
    max_parallel: int = 1

    def resolve(self, raw: dict[str, object]) -> dict[str, object]:
        """The options of one call, checked against the declaration and with defaults filled in.
        Raises ValueError with a message for the agent."""
        known = {param.name: param for param in self.params}
        unknown = sorted(set(raw) - set(known))
        if unknown:
            raise ValueError(f"{self.name} has no option {', '.join(unknown)}")
        resolved: dict[str, object] = {}
        for param in self.params:
            if param.name not in raw:
                if param.default is None:
                    raise ValueError(f"{self.name} needs --{param.name.replace('_', '-')}")
                resolved[param.name] = param.default
                continue
            value = _convert(param, raw[param.name])
            if param.choices and value not in param.choices:
                raise ValueError(f"--{param.name} must be one of {list(param.choices)}")
            if param.minimum is not None and value < param.minimum:
                raise ValueError(f"--{param.name} must be at least {_number(param.minimum)}")
            if param.maximum is not None and value > param.maximum:
                raise ValueError(f"--{param.name} must be at most {_number(param.maximum)}")
            resolved[param.name] = value
        return resolved

    def spec(self) -> dict[str, Any]:
        """The tool as the judge and the agent's command read it (JSON)."""
        return {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "params": [
                {
                    "name": param.name,
                    "type": param.type,
                    "default": param.default,
                    "min": param.minimum,
                    "max": param.maximum,
                    "choices": list(param.choices),
                    "description": param.description,
                }
                for param in self.params
            ],
            "budget_calls": self.budget_calls,
            "max_parallel": self.max_parallel,
        }


def json_for_env(value: object) -> str:
    """JSON for a setting that travels as an environment variable, with every apostrophe written
    as its escape, which reads back as the same text. A Modal judge's settings are baked into its
    images as ENV lines, and Modal's builder cannot read a line whose value holds an apostrophe."""
    return json.dumps(value, sort_keys=True).replace("'", "\\u0027")


def tools_json(task: Task) -> str:
    """The task's tools as the judge and the agent's command read them."""
    return json_for_env([tool.spec() for tool in task.tools])


def tool_from_spec(spec: dict[str, Any]) -> TaskTool:
    """A TaskTool back from its spec(), as the judge receives it."""
    return TaskTool(
        name=spec["name"],
        kind=spec["kind"],
        description=spec["description"],
        params=tuple(
            ToolParam(
                name=param["name"],
                type=param["type"],
                default=param.get("default"),
                minimum=param.get("min"),
                maximum=param.get("max"),
                choices=tuple(param.get("choices") or ()),
                description=param.get("description", ""),
            )
            for param in spec.get("params", [])
        ),
        budget_calls=int(spec.get("budget_calls", 0)),
        max_parallel=int(spec.get("max_parallel", 1)),
    )


def _number(value: float) -> str:
    """A bound as people write it: 5000000, not 5e+06; 0.5 stays 0.5."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _convert(param: ToolParam, value: object) -> object:
    """A command-line or JSON value as the parameter's type."""
    if param.type == "bool":
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in ("true", "1", "yes"):
            return True
        if text in ("false", "0", "no"):
            return False
        raise ValueError(f"--{param.name} must be true or false")
    try:
        if param.type == "int":
            number = float(value)
            if not number.is_integer():
                raise ValueError
            return int(number)
        return PARAM_TYPES[param.type](value)
    except (TypeError, ValueError):
        raise ValueError(f"--{param.name} must be {param.type}, not {value!r}") from None


@dataclass(frozen=True)
class Metric:
    """A number a run's submissions can be ranked on: a reward.json key, what to call it (and a
    short name for a narrow column), its unit, and which way is better. Only the viewers use
    metrics; grading never does."""

    key: str
    label: str
    unit: str = ""
    higher_is_better: bool = True
    short: str = ""


@dataclass(frozen=True)
class JudgeConfig:
    location: str = "modal"
    hidden: bool = True
    public_key: str = "public"
    private_key: str = "private"
    higher_is_better: bool = True
    final: str = "best-public"

    # Grades in flight at once for each run.
    max_parallel: int = 1

    # False refuses a submission whose grade could not start at once (the run's max_parallel slots,
    # or slots shared with other runs, are taken), so none ever waits for one; true queues it.
    queue: bool = True

    # Grades in flight at once across every run the judge serves; 0 for no cap. Not read from
    # task.toml: a launcher sets it for runs that share their slots (RunRequest.grading_slots).
    max_total: int = 0
    max_grades: int = 0

    # Other numeric reward.json keys the agent is shown next to the public score (raw measurements,
    # gate outcomes); never the private key.
    shown_keys: tuple[str, ...] = ()

    # A file the verifier writes into /logs/verifier that the agent is shown in full after each
    # grade (a run card, a profile, the end of its output); empty for none.
    shown_file: str = ""

    # Further metrics to rank submissions on, beyond the public and private scores
    # ([[judge.metrics]]); for the viewers only, so they never change the judge.
    metrics: tuple[Metric, ...] = ()

    # A task graded once on what the agent leaves behind (a model checkpoint, as in PostTrainBench):
    # agent_submits = false leaves submit and choose off the agent's PATH, and submit_at_end = true
    # has arx send the artifacts once when the run ends (the budget, or `finish`).
    agent_submits: bool = True
    submit_at_end: bool = False

    # The largest snapshot the judge accepts, in GB; a snapshot over 256 MB is sent in parts.
    max_submission_gb: float = 1.0

    # False sends a plain tar, for artifacts that do not compress (model weights).
    compress: bool = True

    # Modal only: the region every grade runs in (eu-west, us-east, ...), empty for Modal's choice.
    # Modal's hosts for one GPU type differ by region (the CPU's instruction set, for one), so a
    # timed task pins one to grade every submission on the same kind of machine.
    region: str = ""

    # Modal only: CPU flags every grading host must have (as /proc/cpuinfo names them, such as
    # avx512_bf16), or must not have when written with a leading ! (!avx512f). A grade that lands
    # on a host that does not meet them is started again on another, so a timed task grades on one
    # kind of CPU without pinning a region (which leaves few GPUs to get). Name the kind most
    # hosts are where the task allows it: of Modal's hosts without a GPU and of its L40S hosts,
    # about four in five are one kind with no AVX-512 (["vaes", "!avx512f"]) and few have
    # avx512_bf16, while most of its H100 hosts have it.
    cpu_flags: tuple[str, ...] = ()

    # How many grades of the final submission the run's result is read from: its own grade and
    # final_grades - 1 more that `arx regrade` asks the judge for after the run, the result being
    # their median private score (arx.results). For a task whose single grade moves too much with
    # the host to rank by. Laptop side only: the judge grades what it is asked to, so changing
    # this never redeploys a judge.
    final_grades: int = 1


# The most grades of one final submission a task may ask for, its own grade included.
MAX_FINAL_GRADES = 20


def ranking_metrics(judge: JudgeConfig) -> tuple[Metric, ...]:
    """Every metric submissions can be ranked on: the public and the private score first, in
    the judge's direction, then the task's own."""
    direction = judge.higher_is_better
    return (
        Metric(judge.public_key, "public score", "", direction, "public"),
        Metric(judge.private_key, "private score", "", direction, "private"),
        *judge.metrics,
    )


@dataclass(frozen=True)
class Task:
    name: str
    directory: Path
    agent_timeout_sec: float
    agent_user: str | None
    agent_network_mode: str
    agent_allowed_hosts: tuple[str, ...]
    environment: Resources
    environment_env: dict[str, str]
    workdir: str | None
    verifier_timeout_sec: float
    verifier_env: dict[str, str]
    verifier_user: str | None
    verifier_resources: Resources
    artifacts: tuple[Artifact, ...]
    judge: JudgeConfig
    models: tuple[ModelRepo, ...] = ()
    tools: tuple[TaskTool, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    # How long a build of one of the task's images may take ([environment] build_timeout_sec, as
    # in Harbor); None, the task naming none, is no limit.
    build_timeout_sec: float | None = None

    @property
    def instruction_path(self) -> Path:
        return self.directory / "instruction.md"

    @property
    def environment_dir(self) -> Path:
        return self.directory / "environment"

    @property
    def tests_dir(self) -> Path:
        return self.directory / "tests"

    @property
    def solution_dir(self) -> Path:
        return self.directory / "solution"

    @property
    def compose_file(self) -> Path | None:
        """Extra services next to `main`, as Harbor reads them from environment/."""
        path = self.environment_dir / "docker-compose.yaml"
        return path if path.is_file() else None

    @property
    def tests_have_own_image(self) -> bool:
        """Harbor builds a separate verifier from tests/ when it holds a Dockerfile; otherwise the
        verifier runs in the environment image with tests/ mounted at /tests."""
        return (self.tests_dir / "Dockerfile").is_file()

    @property
    def environment_hash(self) -> str:
        return hash_directory(self.environment_dir)

    @property
    def tests_hash(self) -> str:
        tests_hash = hash_directory(self.tests_dir)
        if self.tests_have_own_image:
            return tests_hash
        return hash_text(tests_hash + self.environment_hash)


def load_task(directory: Path) -> Task:
    """The task in `directory`, its task.toml read and checked here, so a mistake in it stops a
    run before anything is launched."""
    directory = directory.resolve()
    config_path = directory / "task.toml"
    if not config_path.is_file():
        raise FileNotFoundError(f"no task.toml in {directory}")
    config = tomllib.loads(config_path.read_text())

    for required in ("instruction.md", "environment"):
        if not (directory / required).exists():
            raise FileNotFoundError(f"task {directory.name} has no {required}")

    agent = config.get("agent", {})
    environment = config.get("environment", {})
    verifier = config.get("verifier", {})

    network_mode = agent.get("network_mode") or environment.get("network_mode") or "public"
    if network_mode not in NETWORK_MODES:
        raise ValueError(f"network_mode must be one of {NETWORK_MODES}, not {network_mode!r}")
    allowed_hosts = agent.get("allowed_hosts") or environment.get("allowed_hosts") or []

    environment_resources = _resources(environment)
    verifier_environment = verifier.get("environment")
    verifier_resources = (
        _resources(verifier_environment) if verifier_environment else environment_resources
    )
    judge = _judge(config.get("judge", {}))
    if verifier_environment and verifier_resources.tpu:
        raise ValueError("grading on a TPU is not built: [verifier.environment] takes no tpu")
    if environment_resources.tpu:
        # The agent's run holds every chip of its box, and a TPU box has no GPU to grade on: a
        # TPU task is graded by a Modal judge, which gets the task's resources without the TPU
        # unless [verifier.environment] gives it its own.
        if judge.location != "modal":
            raise ValueError('a task with [environment.tpu] needs [judge] location = "modal"')
        verifier_resources = replace(verifier_resources, tpu=None)
    tools = _tools(config.get("tools", []))
    if tools and not judge.agent_submits:
        # A tool call needs the judge token, which such a task keeps from the agent.
        raise ValueError("[[tools]] need agent_submits = true: the agent holds no judge token")

    return Task(
        name=_task_name(config, directory),
        directory=directory,
        agent_timeout_sec=float(agent.get("timeout_sec") or 3600),
        agent_user=_optional_str(agent.get("user")),
        agent_network_mode=network_mode,
        agent_allowed_hosts=tuple(allowed_hosts),
        environment=environment_resources,
        environment_env={key: str(value) for key, value in environment.get("env", {}).items()},
        workdir=environment.get("workdir"),
        verifier_timeout_sec=float(verifier.get("timeout_sec") or 600),
        verifier_env={key: str(value) for key, value in verifier.get("env", {}).items()},
        verifier_user=_optional_str(verifier.get("user")),
        verifier_resources=verifier_resources,
        artifacts=tuple(_artifact(entry) for entry in config.get("artifacts", [])),
        judge=judge,
        models=tuple(_model_repo(entry) for entry in config.get("models", [])),
        tools=tools,
        metadata=config.get("metadata", {}),
        build_timeout_sec=_build_timeout(environment.get("build_timeout_sec")),
    )


def _build_timeout(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise ValueError(
            f"[environment] build_timeout_sec must be a number of seconds, not {value!r}"
        )
    return float(value)


def _task_name(config: dict[str, Any], directory: Path) -> str:
    """Harbor names a task in [task].name (maybe "org/name"); older tasks use a top-level name."""
    raw = config.get("task", {}).get("name") or config.get("name") or directory.name
    short = raw.rsplit("/", 1)[-1]
    return re.sub(r"[^a-z0-9-]+", "-", short.lower()).strip("-")


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


def _resources(table: dict[str, Any]) -> Resources:
    resources = Resources(
        cpus=table.get("cpus"),
        memory_mb=table.get("memory_mb"),
        storage_mb=table.get("storage_mb"),
        gpus=int(table.get("gpus") or 0),
        gpu_types=tuple(table.get("gpu_types") or ()),
        tpu=_tpu(table["tpu"]) if "tpu" in table else None,
    )
    if resources.tpu and resources.gpus:
        raise ValueError("a task asks for a TPU slice or for GPUs, never both")
    return resources


def _tpu(table: Any) -> Tpu:
    """[environment.tpu], with the generation under arx's one name for it and the topology
    without a trailing third side of 1: "2x2x1" is the slice "2x2"."""
    if not isinstance(table, dict):
        raise ValueError(
            '[environment.tpu] must be a table with `type` and `topology` (e.g. type = "v6e", '
            'topology = "2x2")'
        )
    spelling = str(table.get("type", "")).strip().lower()
    if spelling not in TPU_TYPES:
        raise ValueError(
            f"[environment.tpu] type must be one of {tuple(TPU_TYPES)}, not {spelling!r}"
        )
    topology = str(table.get("topology", "")).strip().lower()
    if not TPU_TOPOLOGY_PATTERN.match(topology):
        raise ValueError(f'[environment.tpu] needs a topology such as "2x2", not {topology!r}')
    sides = topology.split("x")
    if len(sides) == 3 and sides[2] == "1":
        topology = "x".join(sides[:2])
    return Tpu(type=TPU_TYPES[spelling], topology=topology)


def _artifact(entry: str | dict[str, Any]) -> Artifact:
    if isinstance(entry, str):
        return Artifact(source=entry)
    return Artifact(source=entry["source"], exclude=tuple(entry.get("exclude", ())))


def _model_repo(table: dict[str, Any]) -> ModelRepo:
    repo = str(table.get("repo", ""))
    if not REPO_PATTERN.match(repo):
        raise ValueError(f'[[models]] needs repo = "org/name", not {repo!r}')
    include = table.get("include", [])
    if isinstance(include, str) or not all(isinstance(pattern, str) for pattern in include):
        raise ValueError(f"[[models]] {repo}: include must be a list of glob patterns")
    return ModelRepo(
        repo=repo,
        revision=_optional_str(table.get("revision")),
        include=tuple(include),
    )


def _tools(entries: list[dict[str, Any]]) -> tuple[TaskTool, ...]:
    tools = tuple(_tool(entry) for entry in entries)
    names = [tool.name for tool in tools]
    if len(names) != len(set(names)):
        raise ValueError("[[tools]] repeats a name")
    return tools


def _tool(table: dict[str, Any]) -> TaskTool:
    name = str(table.get("name", ""))
    if not TOOL_NAME_PATTERN.match(name) or name in RESERVED_COMMANDS:
        raise ValueError(
            f"[[tools]] name {name!r} must be lower-case letters, digits and dashes, and not one "
            f"of {', '.join(RESERVED_COMMANDS)}"
        )
    kind = str(table.get("kind", ""))
    if kind not in TOOL_KINDS:
        raise ValueError(f"[[tools]] {name}: kind must be one of {TOOL_KINDS}, not {kind!r}")
    description = str(table.get("description", "")).strip()
    if not description:
        raise ValueError(f"[[tools]] {name} needs a description (the agent's instruction shows it)")
    params = tuple(_tool_param(name, key, value) for key, value in table.get("params", {}).items())
    budget = table.get("budget", {})
    tool = TaskTool(
        name=name,
        kind=kind,
        description=description,
        params=params,
        budget_calls=int(budget.get("calls", 0)),
        max_parallel=int(table.get("max_parallel", 1)),
    )
    if tool.budget_calls < 0 or tool.max_parallel < 1:
        raise ValueError(f"[[tools]] {name}: budget.calls must be 0 or more, max_parallel 1+")
    for param in params:
        if param.default is not None:
            tool.resolve({param.name: param.default})
    return tool


def _tool_param(tool: str, name: str, table: dict[str, Any]) -> ToolParam:
    if not PARAM_NAME_PATTERN.match(name):
        raise ValueError(f"[[tools]] {tool}: option {name!r} must be lower-case snake_case")
    kind = str(table.get("type", ""))
    if kind not in PARAM_TYPES:
        raise ValueError(f"[[tools]] {tool}.{name}: type must be one of {tuple(PARAM_TYPES)}")
    return ToolParam(
        name=name,
        type=kind,
        default=table.get("default"),
        minimum=table.get("min"),
        maximum=table.get("max"),
        choices=tuple(table.get("choices", ())),
        description=str(table.get("description", "")).strip(),
    )


def _judge(table: dict[str, Any]) -> JudgeConfig:
    judge = JudgeConfig(
        location=table.get("location", "modal"),
        hidden=bool(table.get("hidden", True)),
        public_key=table.get("public_key", "public"),
        private_key=table.get("private_key", "private"),
        higher_is_better=bool(table.get("higher_is_better", True)),
        final=table.get("final", "best-public"),
        max_parallel=int(table.get("max_parallel", 1)),
        queue=bool(table.get("queue", True)),
        max_grades=int(table.get("max_grades", 0)),
        shown_keys=tuple(table.get("shown_keys", ())),
        shown_file=str(table.get("shown_file", "")).strip(),
        metrics=tuple(_metric(entry) for entry in table.get("metrics", ())),
        agent_submits=bool(table.get("agent_submits", True)),
        submit_at_end=bool(table.get("submit_at_end", False)),
        max_submission_gb=float(table.get("max_submission_gb", 1.0)),
        compress=bool(table.get("compress", True)),
        region=str(table.get("region", "")).strip(),
        cpu_flags=tuple(str(flag).strip() for flag in table.get("cpu_flags", ())),
        final_grades=int(table.get("final_grades", 1)),
    )
    if judge.shown_file and (
        "/" in judge.shown_file or judge.shown_file in ("reward.json", "reward.txt")
    ):
        raise ValueError(
            "[judge].shown_file must be a file name in /logs/verifier other than the reward"
        )
    if judge.private_key in judge.shown_keys:
        raise ValueError("[judge].shown_keys must not include the private key")
    keys = [metric.key for metric in ranking_metrics(judge)]
    if len(keys) != len(set(keys)):
        raise ValueError("[[judge.metrics]] repeats a key, or names the public or private key")
    if judge.location not in JUDGE_LOCATIONS:
        raise ValueError(f"[judge].location must be one of {JUDGE_LOCATIONS}")
    if judge.final not in FINAL_RULES:
        raise ValueError(f"[judge].final must be one of {FINAL_RULES}")
    if not judge.queue and judge.submit_at_end:
        raise ValueError(
            "[judge] queue = false could refuse the submission sent as the run ends, so it "
            "does not go with submit_at_end = true (nor with agent_submits = false, which needs it)"
        )
    if not judge.agent_submits and not judge.submit_at_end:
        raise ValueError(
            "[judge] agent_submits = false needs submit_at_end = true, or nothing is graded"
        )
    if not 0 < judge.max_submission_gb <= 200:
        raise ValueError("[judge].max_submission_gb must be more than 0 and at most 200")
    if judge.cpu_flags and judge.location != "modal":
        raise ValueError("[judge].cpu_flags is for a Modal judge (a box grades on its own CPU)")
    if not all(re.fullmatch(r"!?[a-z0-9_]+", flag) for flag in judge.cpu_flags):
        raise ValueError(
            "[judge].cpu_flags are /proc/cpuinfo flags, such as avx512_bf16, or !avx512f for a "
            "flag the host must not have"
        )
    if not 1 <= judge.final_grades <= MAX_FINAL_GRADES:
        raise ValueError(f"[judge].final_grades must be from 1 to {MAX_FINAL_GRADES}")
    if judge.final_grades > 1 and (judge.final == "none" or judge.location != "modal"):
        # `arx regrade` asks a Modal judge, which is up after the run; a box judge's grading GPUs
        # go back to the box when its run ends.
        raise ValueError(
            "[judge].final_grades above 1 needs a final submission (final other than none) "
            "and a Modal judge"
        )
    return judge


def _metric(entry: dict[str, Any]) -> Metric:
    if not entry.get("key") or not entry.get("label"):
        raise ValueError("every [[judge.metrics]] entry needs a key and a label")
    return Metric(
        key=str(entry["key"]),
        label=str(entry["label"]),
        unit=str(entry.get("unit", "")),
        higher_is_better=bool(entry.get("higher_is_better", True)),
        short=str(entry.get("short", "")),
    )


def hash_directory(directory: Path) -> str:
    """A short content hash of a directory; images are tagged with it to avoid rebuilds."""
    digest = hashlib.sha256()
    if not directory.is_dir():
        return "none"
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or _is_noise(path):
            continue
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _is_noise(path: Path) -> bool:
    return "__pycache__" in path.parts or path.name == ".DS_Store"
