"""The judge: takes submissions while the agent works, grades each one, and keeps every record.

Each submission is graded by the task's own verifier in a fresh container (see grading.py). The
reward it writes is kept whole; the agent is shown only the public key, and everything else
(the private score included) is visible only with the admin token. How a grade is started and
checked is up to a `Grader`, so the same server runs on a box (Docker) and on Modal (a function
call per grade). Grades are started from a queue, oldest first, at most `max_parallel` at a time
for each run and, when it is set, `max_total` across every run the judge serves. A task without a
queue (`queue = false`) has a submission refused instead whenever its grade could not start at
once, so none waits. Grades' handles are stored, so grading picks up where it was after the judge
restarts.

Records live on disk, one directory per submission:

    <state>/<run>/<agent>/<id>/record.json, snapshot.tar.gz, report.json, verifier/

report.json is the grader's own report of the grade (grading.py), kept as the grader wrote it. The
record says only whether it is kept (`report`: its size and hash, or why there is none). The rest
of what the grader wrote is the verifier's folder: `verifier/` itself on a box, and on Modal one
archive of it, verifier.tar.gz, which `arx pull` unpacks to the same folder. The record says only
what it holds (`verifier`: files and bytes kept, and what was left out). Both are kept, and noted,
when a grade fails too. No route of this server returns either, and what the agent is shown of a
record (public_view) is a fixed list of fields that `report` and `verifier` are not in, so they
reach whoever reads the judge's state and nobody else.

A snapshot too large for one request (a model checkpoint) comes in parts: `POST /uploads` opens an
upload, `POST /uploads/<id>?part=N` streams each part to disk, and `/submit?upload=<id>` moves the
parts into the record as snapshot.parts/, which the grade puts back together. No request carries
more than a part, so none runs into a web endpoint's time limit.

A call of one of the task's tools (task.toml [[tools]]) is kept the same way under an id starting
with "t" instead of "s", so nothing that reads submissions (results, `choose`, `/submissions`,
`/records`' list) ever sees one: a tool call never counts. An `evaluate` call is graded like a
submission, with the tool's name and options in the grade's environment (ARX_TOOL,
ARX_TOOL_PARAMS), in its own lane of `max_parallel` calls per run and tool, apart from the
submissions' slots, and within the tool's budget of calls per run.

The agent also designates its best submission with `choose`, as often as it likes. Each choice is
kept on the chosen record (`choices`, a list of times and notes), so the full history of choices
travels with the records to every reader; the current choice is the latest one (arx.results).

A submission can be graded again on an admin request (`arx regrade`), for a task whose result is
read from several grades of its final submission. Each extra grade is a record of its own under an
id starting with "r", with `regrade_of` naming the submission, graded from a copy of the same
stored snapshot. Like a tool call it is never a submission: no view, count, limit, choice or
best-public pick of the agent's reads it, and it is never refused as a repeat of the same bytes.
It takes its run's grading slots (`max_parallel`, `max_total`) as a submission does, so a box's
grading GPUs and any slots shared across runs hold.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import threading
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, Header, HTTPException, Request

from arx.judge.grading import GradeError, snapshot_in
from arx.results import choice_history, chosen_record, passed
from arx.task import TaskTool, tool_from_spec

MAX_SUBMISSION_BYTES = 1024 * 1024 * 1024

# A submission's or a tool call's notes: a short paragraph, capped so records stay small.
MAX_NOTES = 2000
MAX_PART_BYTES = 512 * 1024 * 1024
UPLOADS = ".uploads"
LOOP_SECONDS = 5

# An upload part is written to the state volume in pieces of about this size, each from a worker
# thread, so the event loop never waits on the volume.
UPLOAD_WRITE_BYTES = 4 * 1024 * 1024

# How often the watchdog's heartbeat runs on the event loop, and how often its thread looks.
WATCHDOG_BEAT_SECONDS = 1.0

# The longest a blocking call may run before the watchdog takes the process as stuck: a file of
# the state directory (records are small, an upload is written in pieces), and a commit of the
# state volume, which after a large upload has much to send.
FILE_CALL_SECONDS = 300.0
PERSIST_SECONDS = 1800.0

# Grades that give no answer: the same bytes may be sent again, and they count toward no limit.
NO_ANSWER = ("failed", "cancelled")

# The most extra grades of a submission one request may ask for; each is a full grade's cost.
MAX_REGRADES = 20
NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class Grader(Protocol):
    def start(self, record_dir: Path, env: dict[str, str] | None = None) -> str:
        """Begin grading the snapshot in record_dir, with `env` added to the grade's environment;
        return a handle to check on it later."""

    def check(self, record_dir: Path, handle: str) -> dict | None:
        """None while grading; the result ({"reward": {...}, "log_tail": ...}) once done. A
        grader that keeps the grade's report.json and verifier folder in record_dir says what
        became of them under "report" and "verifier" (grading.report_note, grading.verifier_note),
        and raises a grade with no reward with those notes in GradeError.kept."""

    def cancel(self, record_dir: Path, handle: str) -> None:
        """Stop a grade in flight. Its result is never read."""

    # A grader may also have container_started(record_dir, handle) -> float | None: when the
    # grade's current container started (epoch seconds), for a grade its platform can start
    # again in a new container. The time cap then counts from there (_check).


@dataclass(frozen=True)
class JudgeSettings:
    """What one judge process serves with, read from its environment (from_env) so a box
    container and a Modal web function are configured the same way."""

    state_dir: Path
    submit_token: str
    admin_token: str
    public_key: str = "public"

    # False for a task with no single score (`final = "none"`): its grades are valid without one.
    scored: bool = True
    shown_keys: tuple[str, ...] = ()
    max_parallel: int = 1

    # False refuses a submission whose grade could not start at once (no free slot), so none waits.
    queue: bool = True

    # Grades in flight across every run this judge serves; 0 for no cap. A launcher sets it for
    # runs that share their slots.
    max_total: int = 0
    max_grades: int = 0
    timeout_sec: int = 3600

    # The task's tools, by name.
    tools: tuple[TaskTool, ...] = ()
    max_submission_bytes: int = MAX_SUBMISSION_BYTES

    @classmethod
    def from_env(cls) -> JudgeSettings:
        env = os.environ
        return cls(
            state_dir=Path(env.get("ARX_JUDGE_STATE", "/state")),
            submit_token=env["ARX_JUDGE_SUBMIT_TOKEN"],
            admin_token=env["ARX_JUDGE_ADMIN_TOKEN"],
            public_key=env.get("ARX_JUDGE_PUBLIC_KEY", "public"),
            scored=env.get("ARX_JUDGE_SCORED", "1") != "0",
            shown_keys=tuple(json.loads(env.get("ARX_JUDGE_SHOWN_KEYS", "[]"))),
            max_parallel=int(env.get("ARX_JUDGE_MAX_PARALLEL", "1")),
            queue=env.get("ARX_JUDGE_QUEUE", "1") != "0",
            max_total=int(env.get("ARX_JUDGE_MAX_TOTAL", "0")),
            max_grades=int(env.get("ARX_JUDGE_MAX_GRADES", "0")),
            timeout_sec=int(env.get("ARX_GRADE_TIMEOUT_SEC", "3600")),
            max_submission_bytes=int(
                float(env.get("ARX_JUDGE_MAX_SUBMISSION_GB", "1")) * MAX_SUBMISSION_BYTES
            ),
            tools=tuple(
                tool_from_spec(spec) for spec in json.loads(env.get("ARX_JUDGE_TOOLS", "[]"))
            ),
        )

    def tool(self, name: str) -> TaskTool | None:
        return next((tool for tool in self.tools if tool.name == name), None)


class RecordStore:
    """The records on disk, one folder per submission, tool call or extra grade, told apart by
    the first letter of the id."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def record_dir(self, run: str, agent: str, submission_id: str) -> Path:
        return self.root / run / agent / submission_id

    def save(self, record: dict) -> None:
        directory = self.record_dir(record["run"], record["agent"], record["id"])
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / "record.json.tmp"
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(directory / "record.json")

    def load(self, run: str, agent: str, submission_id: str) -> dict | None:
        path = self.record_dir(run, agent, submission_id) / "record.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def records(self, run: str = "*", agent: str = "*") -> list[dict]:
        return self._read(run, agent, "s")

    def calls(self, run: str = "*", agent: str = "*") -> list[dict]:
        """Tool calls, which never count as submissions."""
        return self._read(run, agent, "t")

    def regrades(self, run: str = "*", agent: str = "*") -> list[dict]:
        """Extra grades of submissions, which never count as submissions either."""
        return self._read(run, agent, "r")

    def _read(self, run: str, agent: str, prefix: str) -> list[dict]:
        paths = self.root.glob(f"{run}/{agent}/{prefix}*/record.json")
        records = [json.loads(path.read_text()) for path in paths]
        return sorted(records, key=lambda record: (record["run"], record["agent"], record["id"]))

    def next_id(self, run: str, agent: str) -> str:
        return f"s{len(self.records(run, agent)) + 1:04d}"

    def next_call_id(self, run: str, agent: str) -> str:
        return f"t{len(self.calls(run, agent)) + 1:04d}"

    def next_regrade_id(self, run: str, agent: str) -> str:
        return f"r{len(self.regrades(run, agent)) + 1:04d}"

    def pending(self) -> bool:
        """Whether any submission, tool call or extra grade is still queued or being graded."""
        everything = self.records() + self.calls() + self.regrades()
        return any(record["status"] in ("queued", "grading") for record in everything)


def is_submission(record_id: str) -> bool:
    """Submission ids start with "s"; tool calls ("t...") are never submissions."""
    return record_id.startswith("s")


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def public_view(
    record: dict,
    public_key: str,
    shown_keys: tuple[str, ...] = (),
    chosen_id: str | None = None,
) -> dict:
    """What the agent may see of a record: the public score, the keys the task chose to show and
    the text of its shown file, never the private score or the other reward keys, and nothing
    of the grader's report or verifier folder (not even whether there is one)."""
    reward = record.get("reward") or {}
    view = {
        "id": record["id"],
        "label": record.get("label", ""),
        "status": record["status"],
        "submitted_at": record["submitted_at"],
        "finished_at": record.get("finished_at"),
        "public": reward.get(public_key),
        "error": record.get("error"),
        "chosen": record["id"] == chosen_id,
        "notes": record.get("notes", ""),
    }
    if record.get("shown_text"):
        view["shown_text"] = record["shown_text"]
    if shown_keys:
        view["shown"] = {key: reward[key] for key in shown_keys if key in reward}
    if "tool" in record:
        view["tool"] = record["tool"]
        view["params"] = record.get("params", {})
    return view


def open_upload_dir(directory: Path, run: str, agent: str) -> None:
    """A new upload's folder, with who may add parts to it."""
    directory.mkdir(parents=True)
    (directory / "owner.json").write_text(json.dumps({"run": run, "agent": agent}))


def owns_upload(directory: Path, run: str, agent: str) -> bool:
    owner = directory / "owner.json"
    return owner.is_file() and json.loads(owner.read_text()) == {"run": run, "agent": agent}


def upload_parts(directory: Path) -> tuple[list[Path], int]:
    """An upload's parts in order, and their size in all."""
    parts = sorted(directory.glob("part-*"))
    return parts, sum(part.stat().st_size for part in parts)


def remove_file(path: Path) -> None:
    path.unlink(missing_ok=True)


def remove_tree(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def write_submission(
    store: RecordStore,
    record: dict,
    directory: Path,
    parts: list[Path],
    upload_directory: Path | None,
    body: bytes,
) -> None:
    """A new submission's or tool call's folder: its snapshot, then its record. An upload's parts
    are moved, not copied: they are already on the judge's disk."""
    directory.mkdir(parents=True)
    if parts:
        (directory / "snapshot.parts").mkdir()
        for part in parts:
            part.rename(directory / "snapshot.parts" / part.name)
        if upload_directory is not None:
            remove_tree(upload_directory)
    else:
        (directory / "snapshot.tar.gz").write_bytes(body)
    store.save(record)


def write_regrade(store: RecordStore, record: dict, source: Path) -> None:
    """An extra grade's folder: a copy of its submission's stored snapshot, then its record. A
    grader reads the snapshot from the folder of the record it grades (grading.snapshot_in) and
    keeps its own files there, so the copy is what lets an extra grade run like any other."""
    directory = store.record_dir(record["run"], record["agent"], record["id"])
    directory.mkdir(parents=True)
    snapshot = snapshot_in(source)
    if snapshot.is_dir():
        shutil.copytree(snapshot, directory / snapshot.name)
    else:
        shutil.copyfile(snapshot, directory / snapshot.name)
    store.save(record)


def load_submission(store: RecordStore, run: str, agent: str, submission_id: str) -> dict | None:
    return store.load(run, agent, submission_id) if is_submission(submission_id) else None


def load_call(store: RecordStore, run: str, agent: str, call_id: str) -> dict | None:
    return store.load(run, agent, call_id) if call_id.startswith("t") else None


class LoopWatchdog:
    """Calls `on_stall` once when the event loop has not run for `limit` seconds, or when a
    blocking call made through the judge (`enter` and `leave`) has run past its own limit. A task
    on the loop beats every WATCHDOG_BEAT_SECONDS, and a thread of its own looks at the last beat
    and at the calls in flight, so it still acts when the loop is blocked or a worker thread never
    returns. A limit of 0 turns it off."""

    def __init__(self, limit: float, on_stall: Callable[[], None]) -> None:
        self.limit = limit
        self.on_stall = on_stall
        self.last_beat = time.monotonic()
        self.stopping = threading.Event()
        self.started = False
        self.calls: dict[int, tuple[float, float, str]] = {}
        self.calls_lock = threading.Lock()
        self.next_call = 0

    def enter(self, name: str, limit: float) -> int:
        with self.calls_lock:
            self.next_call += 1
            self.calls[self.next_call] = (time.monotonic(), limit, name)
            return self.next_call

    def leave(self, call: int) -> None:
        with self.calls_lock:
            self.calls.pop(call, None)

    def stuck_call(self) -> str | None:
        """A blocking call in flight past its limit, by name and age, or None."""
        now = time.monotonic()
        with self.calls_lock:
            for started, limit, name in self.calls.values():
                if now - started > limit:
                    return f"{name} has run for {now - started:.0f} s"
        return None

    def start(self) -> None:
        """Start beating and watching, once, from a coroutine on the loop to watch."""
        if self.started or self.limit <= 0:
            return
        self.started = True
        self.last_beat = time.monotonic()
        asyncio.get_running_loop().create_task(self.beat())
        threading.Thread(target=self.watch, name="judge-watchdog", daemon=True).start()

    def stop(self) -> None:
        self.stopping.set()

    async def beat(self) -> None:
        while not self.stopping.is_set():
            self.last_beat = time.monotonic()
            await asyncio.sleep(WATCHDOG_BEAT_SECONDS)

    def watch(self) -> None:
        interval = min(WATCHDOG_BEAT_SECONDS, self.limit / 4)
        while not self.stopping.wait(interval):
            stalled = time.monotonic() - self.last_beat
            reason = None
            if stalled > self.limit:
                reason = f"the event loop has not run for {stalled:.0f} s"
            else:
                reason = self.stuck_call()
            if reason:
                print(
                    f"judge watchdog: {reason}, so this process ends and a fresh one takes over "
                    "from the saved state",
                    flush=True,
                )
                self.stopping.set()
                self.on_stall()
                return


def create_app(
    settings: JudgeSettings,
    grader: Grader,
    persist: Callable[[], None] = lambda: None,
    watchdog_seconds: float = 0.0,
    on_stall: Callable[[], None] = lambda: os._exit(1),
) -> FastAPI:
    """The judge's web app. `persist` runs after every change (Modal commits its volume there).

    Every call that can block (a file of the state directory, `persist`) runs in a worker thread,
    so one slow call never stops the server from answering. With `watchdog_seconds` set, a thread
    calls `on_stall` (by default, ends the process) when the event loop has not run for that long
    or a blocking call has run past its own limit (FILE_CALL_SECONDS, PERSIST_SECONDS): a web
    container then starts fresh, its state being on the volume, instead of hanging until each
    request runs out its time limit."""
    store = RecordStore(settings.state_dir)
    lock = asyncio.Lock()
    watchdog = LoopWatchdog(watchdog_seconds, on_stall)

    async def off_loop(function: Callable[..., Any], *args: Any) -> Any:
        """A blocking call, made in a worker thread, with the watchdog told how long it may take."""
        limit = PERSIST_SECONDS if function is persist else FILE_CALL_SECONDS
        name = getattr(function, "__qualname__", repr(function))
        call = watchdog.enter(name, limit)
        try:
            return await asyncio.to_thread(function, *args)
        finally:
            watchdog.leave(call)

    async def advance(wait: bool = True) -> None:
        """Check grades in flight, then start queued ones while there is room. Runs from a
        background loop and from every read, so grading moves even where the loop does not run
        (a web container that skips startup hooks, or one that was just woken). A read passes
        `wait=False`: when a pass is already under way it answers from the records as they are,
        rather than queueing behind it (with many grades in flight, readers that each waited for
        a full pass backed up until even /health could not be served)."""
        watchdog.start()
        if not wait and lock.locked():
            return
        async with lock:
            records = await off_loop(store.records)
            calls = await off_loop(store.calls)
            regrades = await off_loop(store.regrades)
            everything = records + calls + regrades
            grading = [record for record in everything if record["status"] == "grading"]

            # Each check is a call to the grader (Modal's API), so they go side by side.
            checked = await asyncio.gather(*(_check(record) for record in grading))
            changed = any(checked)

            # The limit is each run's own: runs sharing a judge (a Modal one serves every run of
            # its task version) never wait on each other's grades, unless a launcher capped them
            # all together (max_total). Then the oldest go first, whichever run they are from, so
            # runs sharing the slots take them in the order they asked. An extra grade waits in
            # its run's line with the submissions.
            current = await off_loop(store.records) + await off_loop(store.regrades)
            in_flight = Counter(
                record["run"] for record in current if record["status"] == "grading"
            )
            total = sum(in_flight.values())
            queued = sorted(
                (record for record in records + regrades if record["status"] == "queued"),
                key=lambda record: (record["submitted_at"], record["run"], record["id"]),
            )
            for record in queued:
                if settings.max_total and total >= settings.max_total:
                    break
                if in_flight[record["run"]] >= settings.max_parallel:
                    continue
                await _start(record)
                in_flight[record["run"]] += 1
                total += 1
                changed = True

            # Tool calls have lanes of their own, one per run and tool, so a tool never waits
            # behind the submissions' grades nor holds them up.
            current_calls = await off_loop(store.calls)
            calls_in_flight = Counter(
                (record["run"], record["tool"])
                for record in current_calls
                if record["status"] == "grading"
            )
            queued_calls = sorted(
                (record for record in calls if record["status"] == "queued"),
                key=lambda record: (record["submitted_at"], record["run"], record["id"]),
            )
            for record in queued_calls:
                tool = settings.tool(record["tool"])
                lane = (record["run"], record["tool"])
                if tool is None:
                    _fail(record, f"the judge has no tool {record['tool']}")
                    await off_loop(store.save, record)
                    changed = True
                    continue
                if calls_in_flight[lane] >= tool.max_parallel:
                    continue
                await _start(record)
                calls_in_flight[lane] += 1
                changed = True
            if changed:
                await off_loop(persist)

    async def _start(record: dict) -> None:
        """Hand a queued record to the grader and mark it grading; a grader that cannot start
        it fails the record instead of raising, so one bad grade never stops the queue."""
        directory = store.record_dir(record["run"], record["agent"], record["id"])
        env = None
        if "tool" in record:
            env = {"ARX_TOOL": record["tool"], "ARX_TOOL_PARAMS": json.dumps(record["params"])}
        try:
            record["handle"] = await asyncio.to_thread(grader.start, directory, env)
            record["status"] = "grading"
            record["started_at"] = now()
            record["started_epoch"] = time.time()
        except Exception as error:  # noqa: BLE001  a grading fault is recorded, not raised
            _fail(record, f"could not start grading: {error}")
        await off_loop(store.save, record)

    async def _check(record: dict) -> bool:
        """Ask the grader about one grade in flight and record its answer; True when the record
        changed (finished, failed or timed out), so the pass knows to persist."""
        directory = store.record_dir(record["run"], record["agent"], record["id"])
        try:
            result = await asyncio.to_thread(grader.check, directory, record["handle"])
        except Exception as error:  # noqa: BLE001
            _fail(record, str(error)[-1000:])
            if isinstance(error, GradeError):
                # What the failed grade's grader wrote is kept all the same: these are notes of it.
                record.update(error.kept)
            await off_loop(store.save, record)
            return True

        if result is None:
            # The cap counts from the start of the grade's current container when the grader
            # knows it (ModalGrader.container_started): Modal runs a grade again from the start
            # when it loses its container, and that new start gets the whole cap. The grader
            # bounds how many times that can happen.
            began = record.get("started_epoch", time.time())
            container_started = getattr(grader, "container_started", None)
            if container_started is not None:
                latest = await asyncio.to_thread(container_started, directory, record["handle"])
                began = max(began, latest or 0)
            if time.time() - began > settings.timeout_sec + 600:
                # The grade is stopped too. A box's grading container has no time limit of its
                # own, so it would run on, holding its GPU, after the judge had given up on it.
                try:
                    await asyncio.to_thread(grader.cancel, directory, record["handle"])
                except Exception as error:  # noqa: BLE001  the grade has failed either way
                    record["cancel_error"] = str(error)[-500:]
                _fail(record, "grading did not finish in time")
                await off_loop(store.save, record)
                return True
            return False

        reward = result["reward"]
        unscored = settings.public_key not in reward
        if "tool" not in record and settings.scored and reward.get("valid", 1) and unscored:
            # A valid submission is one with a score: a grader whose score came out not finite
            # (a submission's numbers that overflow, say) leaves only `valid`, since read_reward
            # keeps finite numbers alone. Scored with no score, it would be passed over in silence.
            reward = {**reward, "valid": 0}
            note = f"invalid: the grade gave no finite {settings.public_key} score"
            result["shown_text"] = f"{note}\n{result.get('shown_text', '')}".rstrip("\n")
        record["reward"] = reward
        record["log_tail"] = result.get("log_tail", "")
        if result.get("shown_text"):
            record["shown_text"] = result["shown_text"]
        if result.get("report"):
            # Whether the report is kept beside this record, never the report itself.
            record["report"] = result["report"]
        if result.get("verifier"):
            # What the verifier folder kept beside this record holds, never the folder itself.
            record["verifier"] = result["verifier"]
        if result.get("timing"):
            # How long the grade itself ran and how many hosts it was started on, for whoever
            # reads the record: no view of the agent's carries it.
            record["timing"] = result["timing"]
        record["status"] = "scored" if reward.get("valid", 1) else "invalid"
        record["finished_at"] = now()
        await off_loop(store.save, record)
        return True

    def _fail(record: dict, error: str) -> None:
        record["status"] = "failed"
        record["error"] = error
        record["finished_at"] = now()

    async def loop() -> None:
        while True:
            try:
                await advance()
            except Exception as error:  # noqa: BLE001  keep the loop alive
                print(f"judge loop: {error}", flush=True)
            await asyncio.sleep(LOOP_SECONDS)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        watchdog.start()
        task = asyncio.create_task(loop())
        yield
        task.cancel()
        watchdog.stop()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def require(authorization: str, admin_only: bool = False) -> None:
        """Refuse a request whose bearer token is not one of the judge's, compared in constant
        time; `admin_only` admits the admin token alone."""
        token = authorization.removeprefix("Bearer ").strip()
        allowed = (
            [settings.admin_token] if admin_only else [settings.admin_token, settings.submit_token]
        )
        if not any(hmac.compare_digest(token, expected) for expected in allowed if expected):
            raise HTTPException(status_code=401, detail="bad token")

    def check_names(*names: str) -> None:
        for name in names:
            if not NAME_PATTERN.match(name):
                raise HTTPException(status_code=400, detail=f"bad name {name!r}")

    @app.get("/health")
    async def health() -> dict:
        return {"ok": True}

    def upload_dir(upload: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", upload):
            raise HTTPException(status_code=400, detail="bad upload id")
        return settings.state_dir / UPLOADS / upload

    def no_free_slot(run: str) -> str:
        """Why a new submission of `run` is refused, or "" when it is not. Without a queue
        (queue = false) it is refused whenever its grade could not start at once, so none waits:
        the grades holding or waiting for slots are counted as advance counts them (the run's
        submissions and extra grades against max_parallel, every run's against max_total)."""
        if settings.queue:
            return ""
        everything = store.records() + store.regrades()
        waiting = [record for record in everything if record["status"] in ("queued", "grading")]
        own = sum(record["run"] == run for record in waiting)
        if own < settings.max_parallel and not (
            settings.max_total and len(waiting) >= settings.max_total
        ):
            return ""
        return (
            "every grading place is taken (your submissions waiting or being graded are in "
            "submit --list): send this again once a grade has finished"
        )

    @app.post("/uploads")
    async def open_upload(run: str, agent: str, authorization: str = Header("")) -> dict:
        """Start an upload of a snapshot too large for one request; its parts follow. One that
        would be refused for want of a grading slot is refused here, before its parts are sent."""
        require(authorization)
        check_names(run, agent)
        refused = await off_loop(no_free_slot, run)
        if refused:
            raise HTTPException(status_code=429, detail=refused)
        upload = secrets.token_hex(16)
        await off_loop(open_upload_dir, upload_dir(upload), run, agent)
        return {"upload": upload}

    @app.post("/uploads/{upload}")
    async def upload_part(
        upload: str,
        request: Request,
        run: str,
        agent: str,
        part: int,
        authorization: str = Header(""),
    ) -> dict:
        """One part of an upload, streamed to disk as it arrives."""
        require(authorization)
        check_names(run, agent)
        directory = upload_dir(upload)
        if not await off_loop(owns_upload, directory, run, agent):
            raise HTTPException(status_code=404, detail="no such upload")
        if not 0 <= part < 10_000:
            raise HTTPException(status_code=400, detail="bad part number")
        size = 0
        target = directory / f"part-{part:05d}"
        pending = bytearray()
        handle = await off_loop(open, target, "wb")
        try:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_PART_BYTES:
                    break
                pending += chunk
                if len(pending) >= UPLOAD_WRITE_BYTES:
                    await off_loop(handle.write, bytes(pending))
                    pending.clear()
            if pending and size <= MAX_PART_BYTES:
                await off_loop(handle.write, bytes(pending))
        finally:
            await off_loop(handle.close)
        if size > MAX_PART_BYTES:
            await off_loop(remove_file, target)
            raise HTTPException(status_code=400, detail="part over 512 MB")
        return {"part": part, "bytes": size}

    @app.post("/submit")
    async def submit(
        request: Request,
        run: str,
        agent: str,
        label: str = "",
        notes: str = "",
        upload: str = "",
        sha256: str = "",
        authorization: str = Header(""),
    ) -> dict:
        """One submission: the snapshot in the body, or a finished upload of it in parts (with the
        sha256 the client computed, used to recognise a repeat)."""
        require(authorization)
        check_names(run, agent)
        parts: list[Path] = []
        if upload:
            directory = upload_dir(upload)
            if not await off_loop(owns_upload, directory, run, agent):
                raise HTTPException(status_code=404, detail="no such upload")
            parts, size = await off_loop(upload_parts, directory)
            if not parts or size > settings.max_submission_bytes:
                raise HTTPException(status_code=400, detail="empty or oversized submission")
            if not re.fullmatch(r"[0-9a-f]{64}", sha256):
                raise HTTPException(status_code=400, detail="an upload needs its sha256")
            body = b""
            digest = sha256
        else:
            body = await request.body()
            size = len(body)
            if not body or size > settings.max_submission_bytes:
                raise HTTPException(status_code=400, detail="empty or oversized submission")
            digest = hashlib.sha256(body).hexdigest()

        async with lock:
            earlier = await off_loop(store.records, run, agent)

            # A grade that failed (a judge fault) or was cancelled is no answer, so the same
            # bytes may be graded again, and neither counts toward the grade limit.
            same = [
                record
                for record in earlier
                if record.get("sha256") == digest and record["status"] not in NO_ANSWER
            ]
            if same:
                if upload:
                    await off_loop(remove_tree, upload_dir(upload))
                return {
                    **public_view(same[-1], settings.public_key, settings.shown_keys),
                    "duplicate": True,
                }
            counted = [record for record in earlier if record["status"] not in NO_ANSWER]
            if settings.max_grades and len(counted) >= settings.max_grades:
                raise HTTPException(
                    status_code=429,
                    detail=f"limit of {settings.max_grades} grades",
                )
            refused = await off_loop(no_free_slot, run)
            if refused:
                # The upload's parts can never be submitted now, so they are not kept.
                if upload:
                    await off_loop(remove_tree, upload_dir(upload))
                raise HTTPException(status_code=429, detail=refused)

            record = {
                "id": await off_loop(store.next_id, run, agent),
                "run": run,
                "agent": agent,
                "label": label[:80],
                "notes": notes[:MAX_NOTES],
                "sha256": digest,
                "size_bytes": size,
                "status": "queued",
                "submitted_at": now(),
            }
            directory = store.record_dir(run, agent, record["id"])
            upload_directory = upload_dir(upload) if upload else None
            await off_loop(
                write_submission,
                store,
                record,
                directory,
                parts,
                upload_directory,
                body,
            )
            await off_loop(persist)
        asyncio.create_task(advance())
        return public_view(record, settings.public_key, settings.shown_keys)

    @app.get("/submissions")
    async def list_submissions(run: str, agent: str, authorization: str = Header("")) -> dict:
        require(authorization)
        check_names(run, agent)
        await advance(wait=False)
        records = await off_loop(store.records, run, agent)
        return {"submissions": [view(record, records) for record in records]}

    @app.get("/submissions/{submission_id}")
    async def get_submission(
        submission_id: str,
        run: str,
        agent: str,
        authorization: str = Header(""),
    ) -> dict:
        require(authorization)
        check_names(run, agent, submission_id)
        await advance(wait=False)
        record = await off_loop(load_submission, store, run, agent, submission_id)
        if record is None:
            raise HTTPException(status_code=404, detail="no such submission")
        records = await off_loop(store.records, run, agent)
        return view(record, records)

    @app.post("/submissions/{submission_id}/cancel")
    async def cancel_submission(
        submission_id: str,
        run: str,
        agent: str,
        authorization: str = Header(""),
    ) -> dict:
        """Stop a grade that is queued or running. It never gets a score and its place goes to the
        next queued grade. Its snapshot, label and notes are kept, so it can still be graded later
        by hand. A grade that has finished cannot be cancelled."""
        require(authorization)
        check_names(run, agent, submission_id)
        async with lock:
            record = await off_loop(load_submission, store, run, agent, submission_id)
            if record is None:
                raise HTTPException(status_code=404, detail="no such submission")
            if record["status"] not in ("queued", "grading"):
                detail = f"{submission_id} has already finished ({record['status']})"
                raise HTTPException(status_code=400, detail=detail)
            if record["status"] == "grading":
                directory = store.record_dir(run, agent, submission_id)
                try:
                    await asyncio.to_thread(grader.cancel, directory, record["handle"])
                except Exception as error:  # noqa: BLE001  the grade is cancelled either way
                    record["cancel_error"] = str(error)[-500:]
            record["status"] = "cancelled"
            record["finished_at"] = now()
            await off_loop(store.save, record)
            await off_loop(persist)
        await advance(wait=False)
        records = await off_loop(store.records, run, agent)
        return view(record, records)

    @app.post("/submissions/{submission_id}/regrade")
    async def regrade_submission(
        submission_id: str,
        run: str,
        agent: str,
        times: int = 1,
        authorization: str = Header(""),
    ) -> dict:
        """Grade a stored submission `times` more times (`arx regrade`): the admin token only,
        since what an extra grade measures is never the agent's to see. Each is a record of its
        own, queued in the run's line, graded from a copy of the snapshot the submission was
        graded from. Only a submission whose grade answered (scored or invalid) is graded again:
        one still in flight has nothing to compare with, and a failed or cancelled one was never
        graded."""
        require(authorization, admin_only=True)
        check_names(run, agent, submission_id)
        if not 1 <= times <= MAX_REGRADES:
            raise HTTPException(status_code=400, detail=f"times must be 1 to {MAX_REGRADES}")
        async with lock:
            original = await off_loop(load_submission, store, run, agent, submission_id)
            if original is None:
                raise HTTPException(status_code=404, detail="no such submission")
            if original["status"] not in ("scored", "invalid"):
                detail = f"{submission_id} has no finished grade to repeat ({original['status']})"
                raise HTTPException(status_code=400, detail=detail)
            source = store.record_dir(run, agent, submission_id)
            made = []
            for _ in range(times):
                record = {
                    "id": await off_loop(store.next_regrade_id, run, agent),
                    "run": run,
                    "agent": agent,
                    "regrade_of": submission_id,
                    "sha256": original.get("sha256"),
                    "size_bytes": original.get("size_bytes"),
                    "status": "queued",
                    "submitted_at": now(),
                }
                await off_loop(write_regrade, store, record, source)
                made.append(record)
            await off_loop(persist)
        asyncio.create_task(advance())
        return {"regrades": made}

    @app.post("/choose")
    async def choose(
        run: str,
        agent: str,
        submission: str,
        note: str = "",
        authorization: str = Header(""),
    ) -> dict:
        """Designate a submission as the agent's best. Only one that was scored and passed every
        gate can be chosen; choosing again replaces the current choice and keeps the history."""
        require(authorization)
        check_names(run, agent, submission)
        await advance(wait=False)
        async with lock:
            record = await off_loop(load_submission, store, run, agent, submission)
            if record is None:
                raise HTTPException(status_code=404, detail="no such submission")
            if not passed(record):
                reason = f"{submission} did not pass grading ({record['status']})"
                raise HTTPException(status_code=400, detail=f"{reason}; choose one that did")
            choice = {"at": now(), "at_epoch": time.time(), "note": note[:500]}
            record["choices"] = [*record.get("choices", []), choice]
            await off_loop(store.save, record)
            await off_loop(persist)
        records = await off_loop(store.records, run, agent)
        return current_choice(records)

    @app.get("/choice")
    async def get_choice(run: str, agent: str, authorization: str = Header("")) -> dict:
        require(authorization)
        check_names(run, agent)
        records = await off_loop(store.records, run, agent)
        return current_choice(records)

    def view(record: dict, records: list[dict]) -> dict:
        chosen = chosen_record(records)
        chosen_id = chosen["id"] if chosen else None
        return public_view(record, settings.public_key, settings.shown_keys, chosen_id)

    def current_choice(records: list[dict]) -> dict:
        chosen = chosen_record(records)
        return {
            "current": view(chosen, records) if chosen else None,
            "history": choice_history(records),
        }

    @app.get("/records")
    async def all_records(run: str = "*", authorization: str = Header("")) -> dict:
        """Everything, private scores included: for the CLI and the dashboard, never the agent.
        Tool calls come apart from the submissions, under "calls", and extra grades under
        "regrades"."""
        require(authorization, admin_only=True)
        if run != "*":
            check_names(run)
        await advance(wait=False)
        records = await off_loop(store.records, run)
        calls = await off_loop(store.calls, run)
        regrades = await off_loop(store.regrades, run)
        return {"records": records, "calls": calls, "regrades": regrades}

    @app.post("/tools/{tool_name}")
    async def call_tool(
        tool_name: str,
        request: Request,
        run: str,
        agent: str,
        params: str = "{}",
        notes: str = "",
        authorization: str = Header(""),
    ) -> dict:
        """One call of an `evaluate` tool on the snapshot in the body: graded like a submission,
        never counted as one. The same snapshot with the same options returns the earlier call."""
        require(authorization)
        check_names(run, agent)
        tool = settings.tool(tool_name)
        if tool is None:
            raise HTTPException(status_code=404, detail=f"this task has no tool {tool_name!r}")
        try:
            options = tool.resolve(json.loads(params))
        except (ValueError, TypeError, AttributeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
        body = await request.body()
        if not body or len(body) > MAX_SUBMISSION_BYTES:
            raise HTTPException(status_code=400, detail="empty or oversized snapshot")

        digest = hashlib.sha256(body).hexdigest()
        async with lock:
            existing = await off_loop(store.calls, run, agent)
            earlier = [
                record
                for record in existing
                if record["tool"] == tool.name and record["status"] != "failed"
            ]
            same = [
                record
                for record in earlier
                if record.get("sha256") == digest and record.get("params") == options
            ]
            if same:
                return {
                    **public_view(same[-1], settings.public_key, settings.shown_keys),
                    "duplicate": True,
                }
            if tool.budget_calls and len(earlier) >= tool.budget_calls:
                raise HTTPException(
                    status_code=429,
                    detail=f"{tool.name} has used all {tool.budget_calls} of this run's calls",
                )

            record = {
                "id": await off_loop(store.next_call_id, run, agent),
                "run": run,
                "agent": agent,
                "tool": tool.name,
                "params": options,
                "notes": notes[:MAX_NOTES],
                "sha256": digest,
                "size_bytes": len(body),
                "status": "queued",
                "submitted_at": now(),
            }
            directory = store.record_dir(run, agent, record["id"])
            await off_loop(write_submission, store, record, directory, [], None, body)
            await off_loop(persist)
        asyncio.create_task(advance())
        answer = public_view(record, settings.public_key, settings.shown_keys)
        if tool.budget_calls:
            answer["calls_left"] = tool.budget_calls - len(earlier) - 1
        return answer

    @app.get("/tools/{tool_name}/calls")
    async def list_calls(
        tool_name: str,
        run: str,
        agent: str,
        authorization: str = Header(""),
    ) -> dict:
        require(authorization)
        check_names(run, agent)
        await advance(wait=False)
        existing = await off_loop(store.calls, run, agent)
        calls = [record for record in existing if record["tool"] == tool_name]
        views = [public_view(record, settings.public_key, settings.shown_keys) for record in calls]
        return {"calls": views}

    @app.get("/tools/calls/{call_id}")
    async def get_call(call_id: str, run: str, agent: str, authorization: str = Header("")) -> dict:
        require(authorization)
        check_names(run, agent, call_id)
        await advance(wait=False)
        record = await off_loop(load_call, store, run, agent, call_id)
        if record is None:
            raise HTTPException(status_code=404, detail="no such tool call")
        return public_view(record, settings.public_key, settings.shown_keys)

    return app
