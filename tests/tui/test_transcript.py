"""Reading agent.jsonl: Claude Code's stream-json and the supervisor's events into events, and
events into the rows the document draws."""

import json
from collections import Counter

from arx.tui.transcript import (
    TranscriptReader,
    build_rows,
    parse_line,
    parse_transcript,
    transcript_metrics,
)
from tests.tui.fakes import REAL_TRANSCRIPT, TRANSCRIPT


def line(value: dict) -> bytes:
    return (json.dumps(value) + "\n").encode()


def call(tool_id: str, name: str, inputs: dict) -> bytes:
    content = [{"type": "tool_use", "id": tool_id, "name": name, "input": inputs}]
    return line({"type": "assistant", "message": {"content": content}})


def answer(tool_id: str, text: str, structured: dict | None = None) -> bytes:
    content = [{"type": "tool_result", "tool_use_id": tool_id, "content": text}]
    value = {"type": "user", "message": {"content": content}}
    if structured is not None:
        value["tool_use_result"] = structured
    return line(value)


def test_an_assistant_message_becomes_one_event_per_block() -> None:
    message = {
        "type": "assistant",
        "message": {
            "content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "Looking."},
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
            ]
        },
    }

    parts = parse_line(json.dumps(message))

    assert [kind for kind, _ in parts] == ["thinking", "text", "tool_call"]
    assert parts[2][1] == {"id": "t1", "name": "Bash", "input": {"command": "ls"}}


def test_a_tool_result_carries_claudes_structured_result() -> None:
    raw = answer("t1", "out", {"stdout": "out", "stderr": "warn", "interrupted": False})

    [(kind, data)] = parse_line(raw.decode())

    assert kind == "tool_result"
    assert data["stdout"] == "out"
    assert data["stderr"] == "warn"
    assert data["result"]["stdout"] == "out"


def test_supervisor_events_raw_lines_and_bookkeeping_are_kept() -> None:
    arx_event = {"type": "arx", "event": "continue", "used_seconds": 60, "at": "x", "detail": ""}

    assert parse_line(json.dumps(arx_event)) == [("arx", arx_event)]
    assert parse_line("Traceback (most recent call last):") == [
        ("raw", {"text": "Traceback (most recent call last):"})
    ]
    assert parse_line(json.dumps({"type": "system", "subtype": "status"}))[0][0] == "other"
    assert parse_line("   ") == []


def test_the_reader_holds_a_cut_line_until_the_rest_arrives() -> None:
    data = line({"type": "arx", "event": "start"}) + line({"type": "arx", "event": "exit"})
    reader = TranscriptReader()

    first = reader.feed(data[:40])
    second = reader.feed(data[40:])

    assert (first, second) == (1, 1)
    assert [event.data["event"] for event in reader.events] == ["start", "exit"]
    assert reader.byte_count == len(data)
    assert reader.line_count == 2


def test_a_call_absorbs_its_result_and_todo_rewrites_collapse() -> None:
    data = (
        line({"type": "arx", "event": "start"})
        + call("t1", "Bash", {"command": "ls"})
        + call("t2", "TodoWrite", {"todos": []})
        + call("t3", "TodoWrite", {"todos": [{"content": "a", "status": "pending"}]})
        + answer("t1", "file")
        + answer("t3", "ok")
        + answer("t9", "orphan")
    )

    rows = build_rows(parse_transcript(data))

    assert [row.kind for row in rows] == ["arx", "tool", "tool", "line"]
    bash, todos = rows[1], rows[2]
    assert bash.result is not None and bash.result.text == "file"
    assert todos.revisions == 1 and todos.result is not None
    assert rows[3].event.type == "tool_result"


def test_sessions_are_numbered_by_the_supervisors_starts() -> None:
    data = (
        line({"type": "arx", "event": "start"})
        + line({"type": "assistant", "message": {"content": [{"type": "text", "text": "a"}]}})
        + line({"type": "arx", "event": "exit", "detail": "0"})
        + line({"type": "arx", "event": "continue"})
        + line({"type": "assistant", "message": {"content": [{"type": "text", "text": "b"}]}})
    )

    rows = build_rows(parse_transcript(data))

    assert [(row.kind, row.session) for row in rows] == [
        ("arx", 1),
        ("prose", 1),
        ("arx", 1),
        ("arx", 2),
        ("prose", 2),
    ]


def test_runs_of_bookkeeping_lines_fold_into_one_group() -> None:
    data = line({"type": "system", "subtype": "compact_boundary"}) + line(
        {"type": "system", "subtype": "status"}
    )

    rows = build_rows(parse_transcript(data))

    assert [row.kind for row in rows] == ["info_group"]
    assert len(rows[0].events) == 2


def test_the_fixture_covers_every_row_kind_and_its_metrics_add_up() -> None:
    events = parse_transcript(TRANSCRIPT)
    rows = build_rows(events)
    metrics = transcript_metrics(events)

    kinds = {row.kind for row in rows}
    assert kinds >= {"arx", "session", "thinking", "prose", "prompt", "tool", "result"}
    assert kinds >= {"raw", "info_group", "rate_limit"}
    assert metrics.model == "claude-opus-5-5"
    assert metrics.sessions == 3
    assert metrics.turns == 24
    assert metrics.cost_usd == 3.42
    failed = [row for row in rows if row.is_error]
    assert [row.event.data["input"]["description"] for row in failed] == ["Run the unit tests"]


def test_claude_codes_status_lines_are_classified() -> None:
    heartbeat = {"type": "tool_progress", "parent_tool_use_id": "t1", "elapsed_time_seconds": 30}
    tokens = {"type": "system", "subtype": "thinking_tokens", "estimated_tokens": 50}
    task = {"type": "system", "subtype": "task_started", "tool_use_id": "t1", "task_id": "b1"}
    withheld = {"type": "assistant", "message": {"content": [{"type": "thinking", "thinking": ""}]}}

    assert parse_line(json.dumps(heartbeat))[0][0] == "progress"
    assert parse_line(json.dumps(tokens))[0][0] == "progress"
    assert parse_line(json.dumps(task))[0][0] == "task"
    assert parse_line(json.dumps({"type": "rate_limit_event"}))[0][0] == "rate_limit"
    assert parse_line(json.dumps(withheld)) == [("withheld", {})]


def test_heartbeats_and_task_notices_belong_to_their_call() -> None:
    started = {"type": "system", "subtype": "task_started", "task_id": "b1", "tool_use_id": "t1"}
    ended = {
        "type": "system",
        "subtype": "task_notification",
        "task_id": "b1",
        "tool_use_id": "t1",
        "status": "completed",
    }
    heartbeat = {"type": "tool_progress", "parent_tool_use_id": "t1", "elapsed_time_seconds": 60}
    running = call("t1", "Bash", {"command": "sleep 99"}) + line(started) + line(heartbeat)

    while_running = build_rows(parse_transcript(running))
    done = build_rows(parse_transcript(running + answer("t1", "ok") + line(ended)))

    assert [row.kind for row in while_running] == ["tool"]
    assert while_running[0].elapsed_seconds == 60
    assert [row.kind for row in done] == ["tool"]
    assert done[0].elapsed_seconds is None
    assert [task.data["subtype"] for task in done[0].tasks] == ["task_started", "task_notification"]


def test_a_rate_limit_is_a_row_only_when_it_held_the_agent_up() -> None:
    allowed = {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed"}}
    warning = {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed_warning"}}
    rejected = {"type": "rate_limit_event", "rate_limit_info": {"status": "rejected"}}

    rows = build_rows(parse_transcript(line(allowed) + line(warning) + line(rejected)))

    assert [row.kind for row in rows] == ["rate_limit"]


def test_a_real_claude_code_transcript_reads_as_its_steps() -> None:
    """The real run: 18 shell calls, withheld thinking, and dozens of heartbeats, token counts,
    task notices and rate-limit checks. Only the steps are rows."""
    events = parse_transcript(REAL_TRANSCRIPT)
    rows = build_rows(events)
    metrics = transcript_metrics(events)

    assert Counter(row.kind for row in rows) == {"tool": 18, "arx": 3, "session": 2}
    assert metrics.withheld_thinking == 16
    assert metrics.model == "claude-opus-5-5"
    notified = [row for row in rows if row.tasks]
    assert len(notified) == 10
    assert sum(len(row.tasks) for row in rows) == 19
    answered = [row for row in rows if row.kind == "tool" and row.result is not None]
    assert len(answered) == 17
