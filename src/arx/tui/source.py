"""Where the TUI's data comes from: arx itself, behind one small interface.

A `Source` answers in arx's own shapes (the dicts `gather` and `status_of` return, the bytes of
a log), so what it hands back can go into arx's cache as it is. The store (store.py) sits between
the pages and the source: it caches, falls back to the cache, and turns the dicts into the frozen
types below, so the pages read fields rather than keys. The fake in the tests and the screenshot
script is a Source too.

`ArxSource` is the real one. Its calls are slow (the boxes' clouds, ssh, Modal), so the app only
makes them from worker threads, and every read has a short timeout: a laptop that lost its
network gets an `Unreachable` within seconds, saying which part could not be reached, instead of
a frozen page. arx's cloud and Modal modules pull in boto3 and modal, so `ArxSource` imports them
only when a call needs them: the fake-backed tests and `arx tui --help` never pay for that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from arx.settings import Settings, load_settings
from arx.tui.format import parse_time

if TYPE_CHECKING:
    from arx.box import Box

LOG_KINDS = ("stderr", "oracle", "proxy", "agent")

# How long a read may take before the part it reads from counts as unreachable. ssh gets less
# to connect than to finish, so a box that is gone fails fast and a slow box still answers.
READ_TIMEOUT_SECONDS = 20
CONNECT_TIMEOUT_SECONDS = 8

# arx's words for a run that will never do anything again (arx.runs.OVER).
OVER = ("finished", "stopped", "ended")

# Reward keys a task reports its gates under; a submission counts only when every one passed.
GATE_PREFIX = "gate_"

# The runs page lists runs in this order of state: the live ones, the paused ones, then anything
# in between (unknown, or a box that is up but did not list the run), then the runs that ended,
# and last the runs whose box is off (mostly old runs left on stopped boxes).
RUN_ORDER = ("running", "starting", "waiting", "paused")
UNSETTLED_RANK = len(RUN_ORDER)
ENDED_ORDER = ("stopped", "finished", "ended")
DORMANT = ("box stopped", "box stopping", "box terminated", "box shutting-down")


@dataclass(frozen=True)
class RunRow:
    """One run, as `arx ls` lists it."""

    run: str
    task: str
    agent: str
    box: str
    status: str
    used_seconds: int | None
    budget_seconds: int
    judge_app: str | None = None
    created_at: datetime | None = None

    # Which agent CLI ran (arx.agents); runs listed before there were others ran Claude Code.
    agent_kind: str = "claude-code"

    @property
    def is_over(self) -> bool:
        return self.status in OVER

    @property
    def is_live(self) -> bool:
        """Still spending budget or about to: worth following."""
        return self.status in ("starting", "running", "waiting")

    @classmethod
    def from_listing(cls, row: dict[str, Any]) -> RunRow:
        return cls(
            run=row["run"],
            task=row["task"],
            agent=str(row.get("agent") or ""),
            box=row["box"],
            status=row["status"],
            used_seconds=row.get("used_seconds"),
            budget_seconds=int(row.get("budget_seconds") or 0),
            judge_app=row.get("judge_app"),
            created_at=parse_time(row.get("created_at")),
            agent_kind=str(row.get("agent_kind") or "claude-code"),
        )


@dataclass(frozen=True)
class BoxRow:
    """One box, as `arx box ls` lists it."""

    name: str
    instance_type: str
    state: str
    active_runs: int
    up: str
    address: str
    region: str = ""

    # What lists the box (arx.instances.BoxInfo.place): its EC2 region, or Compute Engine.
    place: str = ""
    reachable: bool | None = None
    error: str = ""

    @classmethod
    def from_listing(cls, row: dict[str, Any]) -> BoxRow:
        """A `gather` box row; `reachable` is None for a box that is not running."""
        return cls(
            name=row["box"],
            instance_type=row["type"],
            state=row["state"],
            active_runs=int(row.get("active_runs") or 0),
            up=row.get("up") or "-",
            address=row.get("address") or "-",
            region=row.get("region") or "",
            place=row.get("place") or row.get("region") or "",
            reachable=row.get("reachable"),
            error=str(row.get("error") or ""),
        )


@dataclass(frozen=True)
class JudgeRow:
    """One Modal judge app, as `arx judge ls` lists it."""

    app: str
    task: str
    active_runs: int
    created: str

    @classmethod
    def from_listing(cls, row: dict[str, Any]) -> JudgeRow:
        return cls(
            app=row["app"],
            task=row.get("task", ""),
            active_runs=int(row.get("active_runs") or 0),
            created=str(row.get("created") or ""),
        )


@dataclass(frozen=True)
class Listing:
    """Everything that is up. `judge_error` says why the judges could not be listed."""

    runs: tuple[RunRow, ...] = ()
    boxes: tuple[BoxRow, ...] = ()
    judges: tuple[JudgeRow, ...] = ()
    judge_error: str = ""

    # Every place looked in (an EC2 region, or Compute Engine), and why each one that could not
    # be listed failed.
    regions: tuple[str, ...] = ()
    region_errors: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_gather(cls, state: dict[str, Any]) -> Listing:
        """arx's `gather` result. It reports a Modal failure as a lone judge row with no task;
        that becomes `judge_error` here, so the judges pane can say so plainly."""
        judges = [row for row in state.get("judges", []) if "task" in row]
        failures = [row["app"] for row in state.get("judges", []) if "task" not in row]
        return cls(
            runs=tuple(RunRow.from_listing(row) for row in state.get("runs", [])),
            boxes=tuple(BoxRow.from_listing(row) for row in state.get("boxes", [])),
            judges=tuple(JudgeRow.from_listing(row) for row in judges),
            judge_error=failures[0].strip("()") if failures else "",
            regions=tuple(state.get("regions", ())),
            region_errors=dict(state.get("region_errors", {})),
        )


@dataclass(frozen=True)
class Submission:
    """One graded (or grading) submission, with both scores."""

    id: str
    label: str
    status: str
    public: float | None
    private: float | None
    submitted_at: datetime | None
    finished_at: datetime | None
    error: str = ""
    reward: dict[str, float] = field(default_factory=dict)
    log_tail: str = ""

    @classmethod
    def from_record(cls, record: dict[str, Any], public_key: str, private_key: str) -> Submission:
        reward = record.get("reward") or {}
        return cls(
            id=record["id"],
            label=str(record.get("label") or ""),
            status=record["status"],
            public=reward.get(public_key),
            private=reward.get(private_key),
            submitted_at=parse_time(record.get("submitted_at")),
            finished_at=parse_time(record.get("finished_at")),
            error=str(record.get("error") or ""),
            reward=dict(reward),
            log_tail=str(record.get("log_tail") or ""),
        )

    @property
    def passed(self) -> bool:
        """Whether the submission counts on a leaderboard: scored, and through every gate the
        task reports (its `gate_*` reward keys), or valid when it reports no gates. A task that
        reports neither counts every scored submission. A failed one is still listed, unranked."""
        if self.status != "scored":
            return False
        gates = [value for key, value in self.reward.items() if key.startswith(GATE_PREFIX)]
        if gates:
            return all(isinstance(value, int | float) and value > 0 for value in gates)
        valid = self.reward.get("valid")
        return valid is None or bool(valid)


@dataclass(frozen=True)
class MetricSpec:
    """A number submissions can be ranked on (arx.task.Metric): a reward key, its label and
    unit, which way is better, and a short name for a narrow column."""

    key: str
    label: str
    unit: str = ""
    higher_is_better: bool = True
    short: str = ""

    @classmethod
    def from_dict(cls, entry: dict[str, Any]) -> MetricSpec:
        return cls(
            key=str(entry["key"]),
            label=str(entry.get("label") or entry["key"]),
            unit=str(entry.get("unit") or ""),
            higher_is_better=bool(entry.get("higher_is_better", True)),
            short=str(entry.get("short") or ""),
        )

    @property
    def header(self) -> str:
        return self.short or self.label

    def value(self, submission: Submission) -> float | None:
        """The submission's value, when it was scored and has a finite number for this key."""
        value = submission.reward.get(self.key)
        if submission.status != "scored" or not isinstance(value, int | float):
            return None
        return float(value) if math.isfinite(value) else None

    def ranked_value(self, submission: Submission) -> float | None:
        """The value the leaderboard ranks on: none for a submission that failed a gate."""
        return self.value(submission) if submission.passed else None

    def best(self, values: list[float]) -> float | None:
        if not values:
            return None
        return max(values) if self.higher_is_better else min(values)

    @property
    def direction(self) -> str:
        return "higher is better" if self.higher_is_better else "lower is better"


@dataclass(frozen=True)
class RunStatus:
    """A run in full, as `arx status` shows it: where it runs, its clock, every submission, and
    which submission is its result."""

    run: str
    task: str
    agent: str
    agent_kind: str
    box: str
    status: str
    container_up: bool
    used_seconds: int
    budget_seconds: int
    judge_location: str
    judge_app: str | None
    created_at: datetime | None
    public_key: str
    private_key: str
    higher_is_better: bool = True
    submissions: tuple[Submission, ...] = ()
    final_id: str | None = None
    final_public: float | None = None
    final_private: float | None = None

    # The submission the agent designated with `choose` last, and how many choices it made.
    chosen_id: str | None = None
    choices: int = 0

    # Every metric the task ranks on, the public and the private score first. A status read
    # before tasks declared metrics has none; `ranking` then gives the two scores.
    metrics: tuple[MetricSpec, ...] = ()

    @property
    def ranking(self) -> tuple[MetricSpec, ...]:
        if self.metrics:
            return self.metrics
        direction = self.higher_is_better
        return (
            MetricSpec(self.public_key, "public score", "", direction, "public"),
            MetricSpec(self.private_key, "private score", "", direction, "private"),
        )

    def metric(self, key: str) -> MetricSpec | None:
        """The task's metric with this key, if it has one."""
        return next((metric for metric in self.ranking if metric.key == key), None)

    def is_score(self, metric: MetricSpec) -> bool:
        """Whether `metric` is the public or the private score, which mean something (a zero)
        even for a submission that failed a gate."""
        return metric.key in (self.public_key, self.private_key)

    def best_of(self, metric: MetricSpec) -> float | None:
        """The best value among the submissions that passed their gates."""
        values = [
            value for item in self.submissions if (value := metric.ranked_value(item)) is not None
        ]
        return metric.best(values)

    @property
    def is_over(self) -> bool:
        return self.status in OVER

    @property
    def is_paused(self) -> bool:
        return not self.is_over and not self.container_up

    @property
    def best_public(self) -> float | None:
        """The best public score so far among the submissions that passed their gates, by the
        task's direction."""
        scores = [
            item.public for item in self.submissions if item.public is not None and item.passed
        ]
        if not scores:
            return None
        return max(scores) if self.higher_is_better else min(scores)

    @classmethod
    def from_status(cls, status: dict[str, Any], higher_is_better: bool) -> RunStatus:
        """arx's `status_of` result."""
        record = status["record"]
        public_key, private_key = status["public_key"], status["private_key"]
        summary = status["summary"]
        submissions = tuple(
            Submission.from_record(item, public_key, private_key) for item in status["records"]
        )
        return cls(
            run=record["run"],
            task=record["task"],
            agent=record.get("model") or record["agent_kind"],
            agent_kind=record["agent_kind"],
            box=record["box"],
            status=status["status"],
            container_up=status["container_up"],
            used_seconds=int(status["used_seconds"] or 0),
            budget_seconds=int(record["budget_seconds"]),
            judge_location=record["judge"]["location"],
            judge_app=record["judge"].get("app"),
            created_at=parse_time(record.get("created_at")),
            public_key=public_key,
            private_key=private_key,
            higher_is_better=higher_is_better,
            submissions=submissions,
            final_id=summary["final_id"],
            final_public=summary["final_public"],
            final_private=summary["final_private"],
            chosen_id=summary.get("chosen_id"),
            choices=int(summary.get("choices") or 0),
            metrics=tuple(MetricSpec.from_dict(entry) for entry in status.get("metrics") or ()),
        )


@dataclass(frozen=True)
class RunPrompt:
    """The instruction a run's agent was given, and where it was read (arx.runs.Prompt): "box",
    "cache", or "task" (the task directory here, which may have changed since the run began)."""

    text: str
    source: str

    @property
    def where(self) -> str:
        """Where the text came from, in words for the page."""
        return {
            "box": "the copy the run was started with",
            "cache": "the run's copy, as last read on this machine",
            "task": "the task's instruction.md on this machine; it may have changed since",
        }.get(self.source, self.source)


def status_rank(status: str) -> int:
    """Where a run in this state sorts on the runs page (`RUN_ORDER`), lowest first."""
    if status in RUN_ORDER:
        return RUN_ORDER.index(status)
    if status in ENDED_ORDER:
        return UNSETTLED_RANK + 1 + ENDED_ORDER.index(status)
    if status in DORMANT:
        return UNSETTLED_RANK + 1 + len(ENDED_ORDER)
    return UNSETTLED_RANK


class Unreachable(Exception):
    """A read failed because a part could not be reached: `part` is "box", "judge" or "cloud",
    `name` which one (a box name, a judge app, the place boxes are listed in)."""

    def __init__(self, part: str, name: str, message: str) -> None:
        super().__init__(message)
        self.part = part
        self.name = name


class Source(Protocol):
    """What the pages need from arx. Every method may block; call them off the UI thread.

    `listing` returns what `arx.listing.gather` returns; `status` what `arx.runs.status_of`
    returns, plus `higher_is_better` from the task; `prompt` the run's instruction as
    `{"text": ..., "source": ...}`. Reads raise `Unreachable` when a part is out of reach.
    """

    region: str

    def listing(self) -> dict[str, Any]: ...

    def status(self, run: str) -> dict[str, Any]: ...

    def read_log(self, run: str, kind: str, offset: int) -> bytes: ...

    def prompt(self, run: str) -> dict[str, str]: ...

    def pause(self, run: str) -> None: ...

    def resume(self, run: str) -> None: ...

    def stop(self, run: str) -> None: ...

    def attach_command(self, run: str) -> list[str]: ...

    def start_box(self, name: str) -> None: ...

    def stop_box(self, name: str) -> None: ...


def last_line(error: BaseException) -> str:
    """The line of an error message that says what went wrong (arx puts the command first and
    ssh's complaint last)."""
    lines = [line for line in str(error).strip().splitlines() if line.strip()]
    return (lines[-1] if lines else type(error).__name__)[:300]


@dataclass
class ArxSource:
    """The real source: arx's own functions, with short timeouts and each box's connection
    kept for reuse.

    Looking a box up costs a call to its cloud, so a box is connected once and remembered. Any
    failure reading from it forgets it and closes its shared ssh connection, and asks arx to
    re-open ssh to this machine's current address on the next connect: when the laptop comes back
    on a new network, the next read reconnects by itself.
    """

    settings: Settings = field(default_factory=load_settings)
    _boxes: dict[str, Box] = field(default_factory=dict)

    @property
    def region(self) -> str:
        """Where new boxes launch; boxes themselves are found in every region."""
        return self.settings.region

    def listing(self) -> dict[str, Any]:
        from arx.listing import gather

        try:
            return gather(self.settings, timeout=READ_TIMEOUT_SECONDS)
        except Exception as error:
            self._reconnect_later()
            raise Unreachable("cloud", self.region, last_line(error)) from error

    def _open(self, run: str) -> tuple[dict[str, Any], Box]:
        """The run's local record and its box, connected once per box. Only a failure to
        reach the box's cloud counts as unreachable here: a box that is stopped, or gone, is a
        fact about the box, not about the network."""
        from arx.instances import record_place
        from arx.settings import load_record

        record = load_record("runs", run)
        if record is None:
            raise LookupError(f"no record of {run} on this machine; it was launched elsewhere")
        if record.get("backend") == "modal":
            return record, self._modal_box(record)
        return record, self._connect(record["box"], record_place(record))

    def _modal_box(self, record: dict[str, Any]) -> Box:
        """A Modal run's sandbox, or the reader of its exit snapshot, kept per run: a run's
        sandbox is its box."""
        from arx.modal_runs import run_box

        key = f"modal:{record['run']}"
        box = self._boxes.get(key)
        if box is not None and box.live:
            return box
        try:
            box = run_box(record, self.settings)
        except Exception as error:
            raise Unreachable("box", record["sandbox"], last_line(error)) from error
        self._boxes[key] = box
        return box

    def _connect(self, name: str, place: str | None) -> Box:
        """A box by name, connected once and remembered (see `_open`). `place` is where its
        run's record says it is listed, to name what was out of reach when it cannot be found."""
        from arx import clouds
        from arx.box import LOCAL_BOX, LocalBox, ssh_box

        if name in self._boxes:
            return self._boxes[name]
        if name == LOCAL_BOX:
            self._boxes[name] = LocalBox()
            return self._boxes[name]

        try:
            info = clouds.find_box(self.settings, name)
        except LookupError:
            raise
        except Exception as error:
            self._reconnect_later()
            raise Unreachable("cloud", place or self.region, last_line(error)) from error
        if info.state != "running" or not info.public_ip:
            raise LookupError(f"box {name} is {info.state}")
        try:
            clouds.allow_this_machine(self.settings, info)
        except Exception as error:
            self._reconnect_later()
            raise Unreachable("cloud", info.place, last_line(error)) from error
        box = ssh_box(info, CONNECT_TIMEOUT_SECONDS)
        self._boxes[name] = box
        return box

    def _forget(self, name: str) -> None:
        """Drop a box that failed: close its shared ssh connection (it may be stuck on a dead
        network) and look it up afresh next time."""
        from arx.box import SshBox
        from arx.modal_box import MODAL_BOX

        box = self._boxes.pop(name, None)
        if isinstance(box, SshBox):
            box.close_connection()

        # Every Modal run's box is named MODAL_BOX: a failure drops the sandboxes kept, so one
        # that has ended is read from its exit snapshot next time.
        if name == MODAL_BOX:
            for key in [key for key in self._boxes if key.startswith(f"{MODAL_BOX}:")]:
                del self._boxes[key]
        self._reconnect_later()

    def _reconnect_later(self) -> None:
        """arx opens ssh to this machine's address once per process; after a failure the
        address may have changed, so the next connect should open it again."""
        from arx import clouds

        clouds.forget_this_machine()

    def status(self, run: str) -> dict[str, Any]:
        """`status_of`, read in two steps so a failure says whether the box or the judge was
        out of reach."""
        from arx.box import read_runs
        from arx.results import summarize
        from arx.runs import run_grades, settled_status
        from arx.task import load_task, ranking_metrics

        record, box = self._open(run)
        try:
            box_runs = read_runs(box, timeout=READ_TIMEOUT_SECONDS)
        except Exception as error:
            self._forget(record["box"])
            raise Unreachable("box", record["box"], last_line(error)) from error

        judge = record["judge"]
        try:
            records, regrades = run_grades(record, box, self.settings, timeout=READ_TIMEOUT_SECONDS)
        except LookupError:
            raise
        except Exception as error:
            if judge["location"] == "box":
                self._forget(record["box"])
                raise Unreachable("box", record["box"], last_line(error)) from error
            raise Unreachable("judge", judge.get("app") or "", last_line(error)) from error

        task = load_task(Path(record["task_dir"]))
        state = next((item for item in box_runs if item["record"]["run"] == run), None)
        return {
            "record": record,
            "status": settled_status(state["status"], box) if state else "unknown",
            "container_up": bool(state and state["container_up"]),
            "used_seconds": state["used_seconds"] if state else 0,
            "records": records,
            "summary": summarize(records, task.judge, regrades),
            "public_key": task.judge.public_key,
            "private_key": task.judge.private_key,
            "higher_is_better": task.judge.higher_is_better,
            "metrics": [metric.__dict__ for metric in ranking_metrics(task.judge)],
        }

    def read_log(self, run: str, kind: str, offset: int) -> bytes:
        from arx.runs import read_log

        record, box = self._open(run)
        try:
            return read_log(record, box, kind, offset, timeout=READ_TIMEOUT_SECONDS)
        except Exception as error:
            self._forget(record["box"])
            raise Unreachable("box", record["box"], last_line(error)) from error

    def prompt(self, run: str) -> dict[str, str]:
        """`read_prompt`: the run's copy from its box, or when the box cannot be reached, the
        cached copy or the local task's."""
        from arx.runs import read_prompt
        from arx.settings import load_record

        box = None
        try:
            record, box = self._open(run)
        except Unreachable:
            record = load_record("runs", run)
        if record is None:
            raise LookupError(f"no record of {run} on this machine; it was launched elsewhere")
        prompt = read_prompt(record, box, timeout=READ_TIMEOUT_SECONDS)
        return {"text": prompt.text, "source": prompt.source}

    def pause(self, run: str) -> None:
        from arx.runs import pause_run

        pause_run(run, self.settings)

    def resume(self, run: str) -> None:
        from arx.runs import resume_run

        resume_run(run, self.settings)

    def stop(self, run: str) -> None:
        from arx.runs import stop_run

        stop_run(run, self.settings)

    def attach_command(self, run: str) -> list[str]:
        from arx.runs import attach_command

        return attach_command(run, self.settings)

    def start_box(self, name: str) -> None:
        from arx import clouds

        self._boxes.pop(name, None)
        clouds.start_box(self.settings, clouds.find_box(self.settings, name))

    def stop_box(self, name: str) -> None:
        from arx import clouds

        self._boxes.pop(name, None)
        clouds.stop_box(self.settings, clouds.find_box(self.settings, name))
