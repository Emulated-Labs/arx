"""A run's transcript, `logs/agent.jsonl`, as events and as the rows the document draws.

The file interleaves two streams: the agent CLI's own transcript (Claude Code's stream-json,
Codex's JSONL events, ...), read into one event model by the agent's reader
(arx.agents.transcripts), and the supervisor's own `{"type": "arx", ...}` lines that mark where a
session started, continued, exited, waited or paused, and when the budget ran out. Lines that are
not JSON (an oracle's output, a crash) are kept as raw lines.

Events are the flat list: one per content block, so a message with text and two tool calls is
three events. Rows are what the viewer draws: a tool call absorbs its result, its heartbeat and
its background-task notices by id; heartbeats, thinking-token counts and rate-limit checks that
let the work go on are not drawn at all, as Claude Code's own interface does not draw them; and
a run of any other bookkeeping lines folds into one group.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any

from arx.agents.transcripts import EventReader, claude_events, reader_for

BASH_TOOLS = frozenset({"bash", "bashoutput", "killshell"})
TODO_TOOLS = frozenset({"todowrite"})
INFO_GROUP_MIN = 2

# Supervisor events that begin an agent session; the transcript numbers sessions by them.
SESSION_STARTS = frozenset({"start", "continue"})

# Rate-limit states that let work continue; any other state means the agent was held up.
RATE_LIMIT_OK = frozenset({"allowed", "allowed_warning"})


@dataclass(frozen=True)
class Event:
    """One content block or one line: `type` is session, text, thinking, withheld (a thinking
    block whose text Claude did not include), tool_call, tool_result, prompt, result, arx,
    progress (a heartbeat or a thinking-token count), task, rate_limit, raw or other; `data` is
    its JSON, flattened a little."""

    index: int
    line: int
    type: str
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        value = self.data.get("text") or self.data.get("thinking") or self.data.get("content")
        return value if isinstance(value, str) else ""

    @property
    def tool(self) -> str:
        name = self.data.get("name")
        return name if isinstance(name, str) else ""

    @property
    def tool_use_id(self) -> str:
        value = self.data.get("id") if self.type == "tool_call" else self.data.get("tool_use_id")
        return value if isinstance(value, str) else ""

    @property
    def is_bash(self) -> bool:
        return self.type == "tool_call" and self.tool.lower() in BASH_TOOLS

    @property
    def family(self) -> str:
        """thinking, message, bash, tool, error, session or info: what the filter chips hide."""
        if self.type == "thinking":
            return "thinking"
        if self.type in ("text", "prompt"):
            return "message"
        if self.type == "tool_call":
            return "bash" if self.is_bash else "tool"
        if self.type in ("session", "result", "arx"):
            return "session"
        return "info"

    @property
    def is_error(self) -> bool:
        if self.type == "tool_result":
            return bool(self.data.get("is_error"))
        if self.type == "result":
            return bool(self.data.get("is_error")) or self.data.get("subtype") != "success"
        return False


def parse_line(
    raw_line: str,
    read: EventReader = claude_events,
) -> list[tuple[str, dict[str, Any]]]:
    """One transcript line as (type, data) pairs: none for a blank line, several for a message
    with several blocks, a `raw` pair for anything that is not a JSON object. The supervisor's
    own lines are read here; every other JSON line goes to the agent's reader (`read`)."""
    stripped = raw_line.strip()
    if not stripped:
        return []
    try:
        raw = json.loads(stripped)
    except ValueError:
        return [("raw", {"text": raw_line.rstrip("\n")})]
    if not isinstance(raw, dict):
        return [("raw", {"text": stripped})]
    if raw.get("type") == "arx":
        return [("arx", raw)]
    return read(raw)


class TranscriptReader:
    """Turns the bytes of agent.jsonl into events as they arrive.

    A follower feeds it whatever was written since its last read; a line cut off at the end of
    one read is held until the rest of it comes, so every line is parsed exactly once and whole.
    """

    def __init__(self, transcript: str = "claude") -> None:
        self.read = reader_for(transcript)
        self.events: list[Event] = []
        self.byte_count = 0
        self.line_count = 0
        self._pending = b""

    def feed(self, data: bytes) -> int:
        """Parse the complete lines in `data` (plus what was held back); returns how many new
        events there are."""
        self.byte_count += len(data)
        buffer = self._pending + data
        complete, _, self._pending = buffer.rpartition(b"\n")
        if not complete and not buffer.endswith(b"\n"):
            return 0

        before = len(self.events)
        for raw_line in complete.decode("utf-8", errors="replace").split("\n"):
            for kind, payload in parse_line(raw_line, self.read):
                event = Event(len(self.events), self.line_count, kind, payload)
                self.events.append(event)
            self.line_count += 1
        return len(self.events) - before


def parse_transcript(data: bytes, transcript: str = "claude") -> list[Event]:
    """A whole transcript at once; a last line without its newline still counts."""
    reader = TranscriptReader(transcript)
    reader.feed(data if data.endswith(b"\n") or not data else data + b"\n")
    return reader.events


@dataclass(frozen=True)
class Row:
    """What the document draws: one event, a tool call with its result, or a folded group.

    `kind` is session, prose, prompt, thinking, tool, result, arx, rate_limit, raw, line or
    info_group. `session` numbers the agent session the row belongs to (0 before the first
    start). A tool row also carries the task notices Claude Code sent about it and, while it
    runs, how long its last heartbeat said it had been going.
    """

    kind: str
    event: Event
    result: Event | None = None
    events: tuple[Event, ...] = ()
    revisions: int = 0
    session: int = 0
    tasks: tuple[Event, ...] = ()
    elapsed_seconds: int | None = None

    @property
    def row_id(self) -> int:
        """What identifies the row while it changes: the index of its first event."""
        return self.event.index

    @property
    def family(self) -> str:
        if self.kind == "info_group":
            return "info"
        return self.event.family

    @property
    def is_error(self) -> bool:
        if self.result is not None and self.result.is_error:
            return True
        return self.event.is_error


def _kind_for(event: Event) -> str:
    """The row kind an event is drawn as; any event type not listed is a plain line."""
    kinds = {
        "session": "session",
        "text": "prose",
        "prompt": "prompt",
        "thinking": "thinking",
        "tool_call": "tool",
        "result": "result",
        "arx": "arx",
        "raw": "raw",
        "rate_limit": "rate_limit",
    }
    return kinds.get(event.type, "line")


def build_rows(events: list[Event]) -> list[Row]:
    """Pair results with their calls by id, attach heartbeats and task notices to the call they
    are about, keep only the latest of a run of todo-list rewrites, number the sessions, drop
    what is not worth a row, and fold runs of other bookkeeping lines."""
    rows: list[Row] = []
    calls: dict[str, int] = {}
    session = 0
    for event in events:
        if event.type == "arx" and event.data.get("event") in SESSION_STARTS:
            session += 1

        if event.type in ("tool_result", "task", "progress"):
            call_id = event.tool_use_id
            if event.type == "progress":
                call_id = str(event.data.get("parent_tool_use_id") or "")
            position = calls.get(call_id, -1)
            if position >= 0:
                rows[position] = _with(rows[position], event)
            elif event.type in ("tool_result", "task"):
                rows.append(Row("line", event, session=session))
            continue

        if event.type == "withheld":
            continue
        if event.type == "rate_limit":
            info = event.data.get("rate_limit_info") or {}
            if info.get("status") not in RATE_LIMIT_OK:
                rows.append(Row("rate_limit", event, session=session))
            continue

        kind = _kind_for(event)
        if kind != "tool":
            rows.append(Row(kind, event, session=session))
            continue

        previous = rows[-1] if rows else None
        rewrites_todos = (
            event.tool.lower() in TODO_TOOLS
            and previous is not None
            and previous.kind == "tool"
            and previous.event.tool.lower() in TODO_TOOLS
        )
        revisions = 0
        if rewrites_todos and previous is not None:
            rows.pop()
            calls.pop(previous.event.tool_use_id, None)
            revisions = previous.revisions + 1
        rows.append(Row("tool", event, revisions=revisions, session=session))
        if event.tool_use_id:
            calls[event.tool_use_id] = len(rows) - 1
    return _fold_info(rows)


def _with(call: Row, event: Event) -> Row:
    """A tool row with one more thing Claude Code said about it: its result, a task notice, or
    a heartbeat (only the latest heartbeat's elapsed time is kept)."""
    if event.type == "tool_result":
        return replace(call, result=event, elapsed_seconds=None)
    if event.type == "task":
        return replace(call, tasks=(*call.tasks, event))
    if call.result is not None:
        return call
    elapsed = event.data.get("elapsed_time_seconds")
    return replace(call, elapsed_seconds=int(elapsed) if isinstance(elapsed, int | float) else None)


def _fold_info(rows: list[Row]) -> list[Row]:
    """Fold each run of at least INFO_GROUP_MIN bookkeeping lines into one info group row, so
    a burst of them reads as one collapsible row instead of a wall."""
    folded: list[Row] = []
    pending: list[Row] = []

    def flush() -> None:
        if len(pending) >= INFO_GROUP_MIN:
            events = tuple(row.event for row in pending)
            group = Row("info_group", pending[0].event, events=events, session=pending[0].session)
            folded.append(group)
        else:
            folded.extend(pending)
        pending.clear()

    for row in rows:
        if row.kind == "line" and row.event.type == "other":
            pending.append(row)
        else:
            flush()
            folded.append(row)
    flush()
    return folded


def summarize_other(event: Event) -> str:
    """A short label for a bookkeeping line: its type and subtype, as Claude Code names them."""
    kind = str(event.data.get("type") or "event")
    subtype = event.data.get("subtype")
    return f"{kind} {subtype}" if isinstance(subtype, str) and subtype else kind


@dataclass(frozen=True)
class Metrics:
    """What the transcript header reports, summed over every session of the run."""

    model: str = ""
    sessions: int = 0
    turns: int = 0
    cost_usd: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    withheld_thinking: int = 0


def transcript_metrics(events: list[Event]) -> Metrics:
    """The model from the first init line, sessions from the supervisor's starts, and turns,
    cost and tokens added up over Claude's `result` lines; also how many thinking blocks came
    without their text, so the header can say so rather than show empty entries."""
    model = ""
    sessions = 0
    turns = 0
    cost: float | None = None
    input_tokens = 0
    output_tokens = 0
    withheld = 0
    for event in events:
        data = event.data
        if event.type == "withheld":
            withheld += 1
        elif event.type == "session" and not model:
            model = str(data.get("model") or "")
        elif event.type == "arx" and data.get("event") in SESSION_STARTS:
            sessions += 1
        elif event.type == "result":
            turns += int(data.get("num_turns") or 0)
            if isinstance(data.get("total_cost_usd"), (int, float)):
                cost = (cost or 0.0) + float(data["total_cost_usd"])
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            input_tokens += int(usage.get("input_tokens") or 0)
            output_tokens += int(usage.get("output_tokens") or 0)
    return Metrics(model, sessions, turns, cost, input_tokens, output_tokens, withheld)
