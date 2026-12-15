"""Readable lines from an agent's transcript and the supervisor's events, for `arx logs`.

Each line is read into the event model every agent shares (arx.agents.transcripts), so this one
formatter serves Claude Code, Codex and every other agent.
"""

from __future__ import annotations

import json
import shutil
from typing import Any

from arx.agents.transcripts import EventReader, claude_events
from arx.tui.transcript import parse_line

TOOL_ARGUMENT = {
    "Bash": "command",
    "Read": "file_path",
    "Write": "file_path",
    "Edit": "file_path",
    "MultiEdit": "file_path",
    "Grep": "pattern",
    "Glob": "pattern",
    "WebFetch": "url",
    "WebSearch": "query",
    "Task": "description",
}


def one_line(text: str, width: int) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def format_line(
    line: str,
    width: int | None = None,
    read: EventReader = claude_events,
) -> list[str]:
    """The printable lines for one transcript line, read with the agent's reader (`read`);
    non-JSON lines pass through unchanged."""
    width = width or shutil.get_terminal_size((120, 20)).columns
    body_width = max(40, width - 12)
    printed = [_format_event(kind, data, body_width) for kind, data in parse_line(line, read)]
    return [text for text in printed if text is not None]


def _format_event(kind: str, data: dict[str, Any], width: int) -> str | None:
    if kind == "raw":
        return data.get("text", "")
    if kind == "arx":
        minutes = int(data.get("used_seconds", 0)) // 60
        detail = f" {data['detail']}" if data.get("detail") else ""
        return f"--- {data['event']}{detail} at {minutes // 60}h{minutes % 60:02d}m of budget ---"
    if kind == "session":
        model = f" model {data['model']}" if data.get("model") else ""
        return f"{'session':10s} {data.get('agent', 'agent')}{model}"
    if kind == "text":
        return f"{'assistant':10s} {one_line(data.get('text', ''), width)}"
    if kind == "thinking":
        return f"{'thinking':10s} {one_line(data.get('thinking', ''), width)}"
    if kind == "tool_call":
        name = data.get("name", "tool")
        arguments = data.get("input", {})
        key = TOOL_ARGUMENT.get(name)
        shown = arguments.get(key) if key else json.dumps(arguments)
        return f"{name.lower()[:10]:10s} {one_line(shown or '', width)}"
    if kind == "tool_result":
        label = "error" if data.get("is_error") else "output"
        return f"{label:10s} {one_line(data.get('content', ''), width)}"
    if kind == "result":
        cost = data.get("total_cost_usd")
        cost_text = f", ${cost:.2f}" if isinstance(cost, (int, float)) else ""
        turns = data.get("num_turns")
        turns_text = f", {turns} turns" if turns is not None else ""
        return f"{'end':10s} {data.get('subtype', '')}{turns_text}{cost_text}"
    return None
