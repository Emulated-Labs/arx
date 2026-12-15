"""Every agent's transcript as one kind of event, so one viewer and one log formatter serve all.

Each agent's CLI writes its own format into a run's agent.jsonl. A reader turns one of its JSON
lines into (type, data) pairs of the event model the viewer draws (arx.tui.transcript.Event):

    session      a session began (agent, model, cwd when the CLI says)
    text         the agent's words; thinking: its reasoning; withheld: reasoning it did not show
    tool_call    {id, name, input}: a shell command is named Bash with input {command}, so every
                 agent's shell calls are drawn alike
    tool_result  {tool_use_id, content, is_error}, and stdout/stderr when the CLI gives them apart
    prompt       words sent to the agent; result: a session's end, with its usage
    progress, task, rate_limit, other    bookkeeping

A manifest's `transcript` names its reader. The supervisor's own `{"type": "arx"}` lines, blank
lines and lines that are not JSON are handled before any reader sees a line.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

Pair = tuple[str, dict[str, Any]]
EventReader = Callable[[dict[str, Any]], list[Pair]]

# Claude Code's system lines about a tool's task (a long or backgrounded shell command).
TASK_SUBTYPES = frozenset({"task_started", "task_progress", "task_notification"})

# The name Grok shows the model for its shell tool, and the keys of a Grok tool result that hold
# the text the model was shown, most specific first.
GROK_SHELL = "run_terminal_command"
GROK_RESULT_TEXT = ("output_for_prompt", "tool_output_for_prompt", "summary", "content")

# The name of Muse's shell tool.
MUSE_SHELL = "bash"

# Antigravity's tools named the way Claude's are, each with its parameter and the input key that
# parameter becomes, so the viewer and `arx logs` draw them alike; and the lines its shell tool's
# result carries the exit code and the output under.
ANTIGRAVITY_TOOLS = {
    "run_command": ("Bash", "CommandLine", "command"),
    "search_web": ("WebSearch", "query", "query"),
}

# The states a step ends in; any other (ACTIVE) means more updates of it follow.
ANTIGRAVITY_ENDED = frozenset({"DONE", "ERROR", "CANCELED", "CANCELLED"})
ANTIGRAVITY_EXIT = re.compile(r"Command exited with code (-?\d+)\.")
ANTIGRAVITY_OUTPUT = "Command output:\n"

# Kimi Code's file tools, whose `path` the viewer and `arx logs` read as Claude's `file_path`.
KIMI_FILE_TOOLS = frozenset({"Read", "Write", "Edit"})

# Kimi's records of its own bookkeeping (the session's setup, the tools and reminders it gives the
# model, its token counts), read as progress: kept, not drawn.
KIMI_BOOKKEEPING = frozenset(
    {
        "metadata",
        "environment.set_binding",
        "changeNotifier.snapshot",
        "permission.set_mode",
        "plugin.session_start",
        "context.append_message",
        "tool_select.initialized",
        "llm.tools_snapshot",
        "token_counting.measured",
        "token_counting.turn_recorded",
        "prompt.completed",
    }
)


def flatten(content: Any) -> str:
    """A tool result's content, which Claude sends as a string or as a list of text blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item.get("text", "") if item.get("type") == "text" else f"[{item.get('type')}]"
            for item in content
            if isinstance(item, dict)
        ]
        return "\n".join(parts)
    return "" if content is None else json.dumps(content)


def _blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message.get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        return []
    return [block for block in content if isinstance(block, dict)]


def _assistant_events(raw: dict[str, Any]) -> list[Pair]:
    parts: list[Pair] = []
    for block in _blocks(raw.get("message") or {}):
        kind = block.get("type")
        if kind == "text" and str(block.get("text", "")).strip():
            parts.append(("text", {"text": block["text"]}))
        elif kind == "thinking" and str(block.get("thinking", "")).strip():
            parts.append(("thinking", {"thinking": block["thinking"]}))
        elif kind in ("thinking", "redacted_thinking"):
            parts.append(("withheld", {}))
        elif kind == "tool_use":
            inputs = block.get("input")
            call = {
                "id": block.get("id", ""),
                "name": block.get("name", "tool"),
                "input": inputs if isinstance(inputs, dict) else {},
            }
            parts.append(("tool_call", call))
    return parts


def _user_events(raw: dict[str, Any]) -> list[Pair]:
    """Tool results, with Claude Code's structured `tool_use_result` (a Bash call's stdout and
    stderr, a Read's file, an Edit's patch) under `result` when the line carries one result."""
    blocks = _blocks(raw.get("message") or {})
    results = [block for block in blocks if block.get("type") == "tool_result"]
    structured = raw.get("tool_use_result") if len(results) == 1 else None
    parts: list[Pair] = []
    for block in blocks:
        if block.get("type") == "tool_result":
            data: dict[str, Any] = {
                "tool_use_id": block.get("tool_use_id", ""),
                "content": flatten(block.get("content")),
                "is_error": bool(block.get("is_error")),
            }
            if isinstance(structured, dict):
                data["result"] = structured
                for key in ("stdout", "stderr", "interrupted"):
                    if key in structured:
                        data[key] = structured[key]
            parts.append(("tool_result", data))
        elif block.get("type") == "text" and str(block.get("text", "")).strip():
            parts.append(("prompt", {"text": block["text"]}))
    return parts


def claude_events(raw: dict[str, Any]) -> list[Pair]:
    """Claude Code's stream-json: assistant and user messages, init, result and system lines."""
    kind = raw.get("type")
    if kind == "system" and raw.get("subtype") == "init":
        return [("session", {**raw, "agent": "Claude Code"})]
    if kind == "assistant":
        return _assistant_events(raw)
    if kind == "user":
        return _user_events(raw)
    if kind == "result":
        return [("result", raw)]
    if kind == "tool_progress" or (kind == "system" and raw.get("subtype") == "thinking_tokens"):
        return [("progress", raw)]
    if kind == "system" and raw.get("subtype") in TASK_SUBTYPES:
        return [("task", raw)]
    if kind == "rate_limit_event":
        return [("rate_limit", raw)]
    return [("other", raw)]


class CodexEvents:
    """Codex's `exec --json` lines: thread.started, turn.* and item.* (started, updated,
    completed). A command is drawn once from its start and given its result when it completes;
    an item that only ever completes gets its call and its result together."""

    def __init__(self) -> None:
        self.started: set[str] = set()

    def __call__(self, raw: dict[str, Any]) -> list[Pair]:
        kind = raw.get("type")
        if kind == "thread.started":
            return [("session", {"agent": "Codex", "session_id": raw.get("thread_id", "")})]
        if kind == "turn.started":
            return [("progress", raw)]
        if kind == "turn.completed":
            return [("result", _codex_result(raw.get("usage") or {}))]
        if kind == "turn.failed":
            message = (raw.get("error") or {}).get("message", "")
            return [("result", {"subtype": "error", "is_error": True, "result": message})]
        if kind in ("item.started", "item.updated", "item.completed"):
            return self.item(kind, raw.get("item") or {})
        return [("other", raw)]

    def item(self, kind: str, item: dict[str, Any]) -> list[Pair]:
        """One item.* line: words and reasoning once complete, a tool call drawn when it starts
        (remembered, so its completion adds only the result)."""
        item_type = item.get("type")
        item_id = str(item.get("id", ""))
        completed = kind == "item.completed"
        if item_type == "agent_message":
            return [("text", {"text": item.get("text", "")})] if completed else []
        if item_type == "reasoning":
            return [("thinking", {"thinking": item.get("text", "")})] if completed else []
        if item_type == "error":
            return [("other", {"type": "error", "message": item.get("message", "")})]

        call = _codex_call(item_id, item_type, item)
        if call is None:
            return [("other", {"type": f"codex {item_type}", **item})] if completed else []
        if kind == "item.started":
            self.started.add(item_id)
            return [("tool_call", call)]
        if not completed:
            return []
        pairs: list[Pair] = [] if item_id in self.started else [("tool_call", call)]
        return [*pairs, ("tool_result", _codex_result_of(item_id, item_type, item))]


def _codex_call(
    item_id: str,
    item_type: str | None,
    item: dict[str, Any],
) -> dict[str, Any] | None:
    """The tool call a Codex item stands for, named the way Claude's are (a command is Bash) so
    the viewer draws them alike; None for an item that is not a call."""
    if item_type == "command_execution":
        return {"id": item_id, "name": "Bash", "input": {"command": item.get("command", "")}}
    if item_type == "file_change":
        return {"id": item_id, "name": "apply_patch", "input": {"changes": item.get("changes", [])}}
    if item_type == "mcp_tool_call":
        name = f"{item.get('server', 'mcp')}.{item.get('tool', 'tool')}"
        arguments = item.get("arguments")
        return {
            "id": item_id,
            "name": name,
            "input": arguments if isinstance(arguments, dict) else {},
        }
    if item_type == "web_search":
        return {"id": item_id, "name": "WebSearch", "input": {"query": item.get("query", "")}}
    if item_type == "todo_list":
        todos = [
            {
                "content": entry.get("text", ""),
                "status": "completed" if entry.get("completed") else "pending",
            }
            for entry in item.get("items", [])
            if isinstance(entry, dict)
        ]
        return {"id": item_id, "name": "TodoWrite", "input": {"todos": todos}}
    return None


def _codex_result_of(item_id: str, item_type: str | None, item: dict[str, Any]) -> dict[str, Any]:
    """A completed call item's tool result: a command's output, an MCP call's result or error, or
    for the rest only its status."""
    if item_type == "command_execution":
        output = item.get("aggregated_output") or ""
        exit_code = item.get("exit_code")
        return {
            "tool_use_id": item_id,
            "content": output,
            "stdout": output,
            "is_error": exit_code not in (0, None) or item.get("status") == "failed",
        }
    if item_type == "mcp_tool_call":
        error = item.get("error")
        content = (
            error.get("message", "") if isinstance(error, dict) else flatten(item.get("result"))
        )
        return {"tool_use_id": item_id, "content": content, "is_error": bool(error)}
    return {
        "tool_use_id": item_id,
        "content": str(item.get("status", "")),
        "is_error": item.get("status") == "failed",
    }


def _codex_result(usage: dict[str, Any]) -> dict[str, Any]:
    """A Codex turn's end in the shape of Claude Code's result line, with its usage renamed to
    Claude's keys so token counts read the same for every agent."""
    return {
        "subtype": "success",
        "is_error": False,
        "num_turns": 1,
        "usage": {
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "cache_read_input_tokens": usage.get("cached_input_tokens"),
        },
    }


def grok_events(raw: dict[str, Any]) -> list[Pair]:
    """Grok's `--output-format streaming-messages-json`: the Messages API stream Claude Code writes
    too, so Claude's reader serves it, with Grok's shell tool named Bash and each tool result
    (a JSON object of Grok's own) read down to the text the model was shown."""
    pairs: list[Pair] = []
    for kind, data in claude_events(raw):
        if kind == "session":
            data = {**data, "agent": "Grok"}
        elif kind == "tool_call" and data["name"] == GROK_SHELL:
            data = {**data, "name": "Bash"}
        elif kind == "tool_result":
            data = _grok_result(data)
        pairs.append((kind, data))
    return pairs


def _grok_result(data: dict[str, Any]) -> dict[str, Any]:
    """A tool result with the text the model was shown as its content: a shell's exit code and
    output, an edit's summary, a listing. Grok wraps it in an object named for the tool, at the
    top or one level down ({"type": "ListDir", "Content": {"content": ...}}); a search keeps its
    output as a list of bytes ({"type": "GrepSearch", "stdout": [60, 119, ...]})."""
    try:
        result = json.loads(data["content"])
    except ValueError:
        return data
    if not isinstance(result, dict):
        return data
    nested = [value for value in result.values() if isinstance(value, dict)]
    texts = [
        layer[key]
        for layer in (result, *nested)
        for key in GROK_RESULT_TEXT
        if isinstance(layer.get(key), str)
    ]
    output = result.get("stdout")
    if not texts and isinstance(output, list) and all(isinstance(byte, int) for byte in output):
        texts = [bytes(output).decode("utf-8", "replace")]
    if not texts:
        return data
    failed = result.get("exit_code") not in (0, None) or bool(result.get("timed_out"))
    return {**data, "content": texts[0], "is_error": data["is_error"] or failed}


def muse_events(raw: dict[str, Any]) -> list[Pair]:
    """Muse's session log (sessions/.../<id>/session.jsonl), which its adapter follows into the
    transcript: the model a run uses, the agent's messages, its tool calls with their arguments,
    their results and each model call's usage. Muse stores the agent's reasoning encrypted, so it
    shows as withheld. Muse's bookkeeping (tasks, reminders, diagnostics) is kept as other."""
    payload = raw.get("payload")
    kind = raw.get("payload_type")
    if not isinstance(payload, dict):
        return [("other", raw)]
    if kind == "run.model.configured":
        record = payload.get("record") or payload
        return [("session", {"agent": "Muse", "model": record.get("model_id", "")})]
    event = payload.get("event")
    if kind != "runtime.session" or payload.get("kind") != "run" or not isinstance(event, dict):
        return [("other", raw)]
    return _muse_run_events(event) or [("other", raw)]


def _muse_run_events(event: dict[str, Any]) -> list[Pair]:
    kind = event.get("kind")
    if kind == "started":
        return [("prompt", {"text": event.get("prompt", "")})]
    if kind == "reasoning_committed":
        text = str(event.get("text") or "")
        return [("thinking", {"thinking": text})] if text.strip() else [("withheld", {})]
    if kind == "assistant_message_committed":
        return [("text", {"text": event.get("text", "")})]
    if kind == "assistant_tool_calls_committed":
        return [("tool_call", _muse_call(call)) for call in event.get("tool_calls", [])]
    if kind == "tool_result_batch_committed":
        return [("tool_result", _muse_result(result)) for result in event.get("results", [])]
    if kind == "model_completed":
        return [("progress", event)]
    if kind == "terminal":
        ending = event.get("terminal", "")
        return [("result", {"subtype": ending, "is_error": ending != "completed"})]
    return []


def _muse_call(call: dict[str, Any]) -> dict[str, Any]:
    try:
        arguments = json.loads(call.get("args") or "{}")
    except ValueError:
        arguments = {"args": call.get("args")}
    name = call.get("name", "tool")
    return {
        "id": call.get("call_id", ""),
        "name": "Bash" if name == MUSE_SHELL else name,
        "input": arguments if isinstance(arguments, dict) else {},
    }


def _muse_result(result: dict[str, Any]) -> dict[str, Any]:
    """A tool result; a shell's (a JSON object with its command, exit code and output) as its
    exit code and output, as the model was shown them."""
    text = str(result.get("text", ""))
    data = {"tool_use_id": result.get("tool_call_id", ""), "content": text, "is_error": False}
    try:
        shell = json.loads(text)
    except ValueError:
        return data
    if not isinstance(shell, dict) or not isinstance(shell.get("output"), str):
        return data
    exit_code = shell.get("exit_code")
    exit_line = f"exit: {exit_code}\n" if exit_code is not None else ""
    return {**data, "content": exit_line + shell["output"], "is_error": exit_code not in (0, None)}


class AntigravityEvents:
    """Antigravity's `--output-format stream-json`: init, step_update and result lines. A step
    comes as ACTIVE updates and then one that ends it (DONE, ERROR, CANCELED): the agent's words
    arrive in pieces (`text_delta`) and are drawn whole once their step has ended, and a tool step
    is drawn as a call when first seen and given its result when it ends. Its reasoning is never
    in the stream, only counted, so a response that reasoned shows it as withheld."""

    def __init__(self) -> None:
        self.pieces: dict[str, list[str]] = {}
        self.started: set[str] = set()

    def __call__(self, raw: dict[str, Any]) -> list[Pair]:
        kind = raw.get("event")
        if kind == "init":
            init = raw.get("init") or {}
            session = {
                "agent": "Antigravity",
                "model": init.get("model", ""),
                "cwd": init.get("cwd", ""),
                "session_id": raw.get("conversation_id", ""),
            }
            return [("session", session)]
        if kind == "step_update":
            return self.step(raw.get("step_update") or {})
        if kind == "result":
            return [("result", _antigravity_result(raw.get("result") or {}))]
        return [("other", raw)]

    def step(self, step: dict[str, Any]) -> list[Pair]:
        """One step_update: words joined until their step is done, tool calls and results,
        subagents as tasks, and agy's bookkeeping steps (the user's input, system messages,
        checkpoints) as progress."""
        step_type = step.get("step_type")
        step_id = f"{step.get('conversation_id', '')}:{step.get('step_index', '')}"
        state = step.get("state")
        done = state in ANTIGRAVITY_ENDED

        if step_type == "agent_response":
            self.pieces.setdefault(step_id, []).append(str(step.get("text_delta") or ""))
            if not done:
                return []
            text = "".join(self.pieces.pop(step_id))
            usage = step.get("usage") or {}
            pairs: list[Pair] = [("withheld", {})] if usage.get("thinking_tokens") else []
            if text.strip():
                pairs.append(("text", {"text": text}))
            return pairs
        if step_type == "tool":
            return self.tool(step_id, step, state)
        if step.get("subagent_info"):
            return [("task", step)]
        if step_type in ("user_input", "system_message", "checkpoint", "finish"):
            return [("progress", step)]
        return [("other", step)]

    def tool(self, step_id: str, step: dict[str, Any], state: str | None) -> list[Pair]:
        """A tool step's call, drawn once from its first update (remembered, so its end adds only
        the result); a step that is only ever seen ended gets its call and result together. One
        that ends in ERROR or CANCELED (a denied or stopped tool) is a failed result."""
        info = step.get("tool_info") or {}
        name = str(step.get("tool_name") or info.get("name") or "tool")
        parameters = info.get("parameters")
        parameters = parameters if isinstance(parameters, dict) else {}
        call = {"id": step_id, "name": name, "input": parameters}
        if name in ANTIGRAVITY_TOOLS:
            shown_name, parameter, key = ANTIGRAVITY_TOOLS[name]
            inputs = {key: parameters.get(parameter, "")}
            call = {"id": step_id, "name": shown_name, "input": inputs}

        pairs: list[Pair] = []
        if step_id not in self.started:
            self.started.add(step_id)
            pairs.append(("tool_call", call))
        if state in ANTIGRAVITY_ENDED:
            result = _antigravity_tool_result(step_id, name, info)
            if state != "DONE":
                result["is_error"] = True
            pairs.append(("tool_result", result))
        return pairs


def _antigravity_tool_result(step_id: str, name: str, info: dict[str, Any]) -> dict[str, Any]:
    """A finished tool step's result: its error, or its output; a shell command's as its exit
    code and output, as Grok's and Muse's are drawn, without agy's timestamps."""
    error = info.get("error")
    if error:
        return {"tool_use_id": step_id, "content": flatten(error), "is_error": True}
    output = flatten(info.get("output"))
    data = {"tool_use_id": step_id, "content": output, "is_error": False}
    exit_line = ANTIGRAVITY_EXIT.search(output) if name == "run_command" else None
    if exit_line is None:
        return data
    exit_code = int(exit_line.group(1))
    _, _, shown = output.partition(ANTIGRAVITY_OUTPUT)
    return {**data, "content": f"exit: {exit_code}\n{shown}", "is_error": exit_code != 0}


def _antigravity_result(result: dict[str, Any]) -> dict[str, Any]:
    """A session's end in the shape of Claude Code's result line, its usage (the conversation's
    whole, so far) renamed to Claude's keys, and why it ended early when it did."""
    usage = result.get("usage") or {}
    status = str(result.get("status") or "")
    return {
        "subtype": status.lower() or "unknown",
        "is_error": status != "SUCCESS",
        "num_turns": result.get("num_turns"),
        "result": result.get("error") or result.get("response", ""),
        "finished_reason": result.get("finished_reason", ""),
        "usage": {
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "cache_read_input_tokens": usage.get("cache_read_tokens"),
        },
    }


class KimiEvents:
    """Kimi Code's session record (sessions/<workspace>/<id>/agents/main/wire.jsonl), which its
    adapter follows into the transcript: the model the session is bound to, each turn's prompt,
    the agent's reasoning, words, tool calls and their results, and what every model call used.
    A turn's calls are added up and given with its end, as the result Claude Code writes, so token
    counts read the same for every agent."""

    def __init__(self) -> None:
        self.usage: dict[str, int] = {}

    def __call__(self, raw: dict[str, Any]) -> list[Pair]:
        kind = raw.get("type")
        if kind == "profile.bind":
            session = {
                "agent": "Kimi Code",
                "model": raw.get("modelAlias", ""),
                "effort": raw.get("thinkingEffort", ""),
            }
            return [("session", session)]
        if kind == "turn.prompt":
            # A prompt is a list of parts, as a tool result's content is.
            return [("prompt", {"text": flatten(raw.get("input"))})]
        if kind == "context.append_loop_event":
            return _kimi_loop_events(raw.get("event") or {}) or [("other", raw)]
        if kind == "usage.record":
            for key, count in (raw.get("usage") or {}).items():
                if isinstance(count, int):
                    self.usage[key] = self.usage.get(key, 0) + count
            return [("progress", raw)]
        if kind == "turn.ended":
            return [("result", self.turn_result(raw))]
        if kind in KIMI_BOOKKEEPING:
            return [("progress", raw)]
        return [("other", raw)]

    def turn_result(self, ended: dict[str, Any]) -> dict[str, Any]:
        """A turn's end in the shape of Claude Code's result line: why it ended, its error when it
        failed, and the usage of every model call since the last turn ended, in Claude's keys."""
        usage, self.usage = self.usage, {}
        reason = str(ended.get("reason") or "")
        error = ended.get("error") if isinstance(ended.get("error"), dict) else {}
        error_text = str(error.get("message") or error.get("code") or "")
        return {
            "subtype": reason or "unknown",
            "is_error": reason != "completed",
            "num_turns": 1,
            "result": error_text,
            "usage": {
                "input_tokens": usage.get("inputOther", 0),
                "output_tokens": usage.get("output", 0),
                "cache_read_input_tokens": usage.get("inputCacheRead", 0),
                "cache_creation_input_tokens": usage.get("inputCacheCreation", 0),
            },
        }


def _kimi_loop_events(event: dict[str, Any]) -> list[Pair]:
    """One event of the agent's loop: a block of reasoning or words, a tool call or its result;
    a step's start and end as progress."""
    kind = event.get("type")
    if kind == "content.part":
        part = event.get("part") or {}
        if part.get("type") == "text" and str(part.get("text", "")).strip():
            return [("text", {"text": part["text"]})]
        if part.get("type") == "think":
            thought = str(part.get("think") or "")
            hidden = part.get("hidden") or not thought.strip()
            return [("withheld", {})] if hidden else [("thinking", {"thinking": thought})]
        return []
    if kind == "tool.call":
        return [("tool_call", _kimi_call(event))]
    if kind == "tool.result":
        result = event.get("result") or {}
        data = {
            "tool_use_id": event.get("toolCallId", ""),
            "content": flatten(result.get("output")),
            "is_error": bool(result.get("isError")),
        }
        return [("tool_result", data)]
    if kind in ("step.begin", "step.end"):
        return [("progress", event)]
    return []


def _kimi_call(event: dict[str, Any]) -> dict[str, Any]:
    """A tool call, its shell already named Bash with a `command`; a file tool's `path` is given
    as `file_path` too."""
    name = str(event.get("name") or "tool")
    arguments = event.get("args")
    inputs = dict(arguments) if isinstance(arguments, dict) else {}
    if name in KIMI_FILE_TOOLS and "path" in inputs:
        inputs["file_path"] = inputs["path"]
    return {"id": event.get("toolCallId", ""), "name": name, "input": inputs}


def raw_events(raw: dict[str, Any]) -> list[Pair]:
    """An agent with no reader of its own: each line shown as it is."""
    return [("other", raw)]


READERS: dict[str, Callable[[], EventReader]] = {
    "antigravity": AntigravityEvents,
    "claude": lambda: claude_events,
    "codex": CodexEvents,
    "grok": lambda: grok_events,
    "kimi": KimiEvents,
    "muse": lambda: muse_events,
    "raw": lambda: raw_events,
}


def reader_for(transcript: str) -> EventReader:
    """A fresh reader for one transcript (readers may keep state from line to line)."""
    return READERS.get(transcript, READERS["raw"])()
