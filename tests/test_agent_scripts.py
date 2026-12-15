"""Adapter scripts run against a stand-in for their CLI: what the Antigravity `session` passes agy,
the conversation id it keeps for `continue`, the 79 when there is nothing to continue, the Gemini
API key it falls back to without a sign-in, and the session it ends when agy calls a web tool on a
task without public network; and how its `credential` script keeps a sign-in agy has refreshed.

The Kimi Code `session` the same way, in a plain Linux container as on a box (its GNU tail and
stat are not this machine's): the configuration it writes Kimi from the run's environment, the
record it follows into the transcript, the session id it keeps for `continue`, the session it
ends when Kimi calls a web tool on a task without public network, and the one it ends when Kimi has
ended its turn but not exited with no work left. Those tests need Docker and are skipped without
it."""

import base64
import json
import os
import subprocess
import time
import tomllib
from pathlib import Path

import pytest

from arx.agents import NO_SESSION_EXIT, load_agent
from tests.test_supervisor import IMAGE, docker_available

CONVERSATION = "ff37e4b1-507d-4d3b-8568-97aa6034342b"
INIT = {"event": "init", "conversation_id": CONVERSATION, "init": {"model": "gemini-3.8-flash-low"}}
SEARCH = {
    "event": "step_update",
    "step_update": {
        "conversation_id": CONVERSATION,
        "step_index": 2,
        "state": "ACTIVE",
        "step_type": "tool",
        "tool_name": "search_web",
        "tool_info": {"name": "search_web", "parameters": {"query": "today's news"}},
    },
}
RESULT = {"event": "result", "result": {"conversation_id": CONVERSATION, "status": "SUCCESS"}}

# Prints its arguments into the home, writes the stream it was given, then waits as long as it
# is told to: long enough, in the web tool test, that only being ended makes it stop.
FAKE_AGY = """#!/usr/bin/env bash
printf '%s\\n' "$@" > "$HOME/agy-arguments"
cat "$FAKE_STREAM"
exec sleep "${FAKE_SLEEP:-0}"
"""


def compact(event: dict) -> str:
    """An event as agy writes it: JSON with no spaces."""
    return json.dumps(event, separators=(",", ":"))


def write_stream(path: Path, *events: dict) -> Path:
    path.write_text("".join(compact(event) + "\n" for event in events))
    return path


@pytest.fixture
def tools(tmp_path: Path) -> Path:
    folder = tmp_path / "tools"
    folder.mkdir()
    agy = folder / "agy"
    agy.write_text(FAKE_AGY)
    agy.chmod(0o755)
    return folder


@pytest.fixture
def home(tmp_path: Path) -> Path:
    folder = tmp_path / "home"
    folder.mkdir()
    return folder


def session(
    mode: str,
    home: Path,
    tools: Path,
    stream: Path,
    message: str = "the instruction",
    **environment: str,
) -> subprocess.CompletedProcess[str]:
    script = load_agent("antigravity").script("session")
    assert script is not None
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home),
        "ARX_TOOLS": str(tools),
        "FAKE_STREAM": str(stream),
        **environment,
    }
    return subprocess.run(
        ["bash", str(script), mode],
        input=message,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )


def arguments(home: Path) -> list[str]:
    return (home / "agy-arguments").read_text().splitlines()


def settings_given(home: Path) -> dict:
    """The session-only settings the script passed agy (--settings, inline JSON)."""
    given = arguments(home)
    return json.loads(given[given.index("--settings") + 1])


def test_a_session_starts_with_the_runs_settings_and_keeps_the_conversation_id(
    home: Path,
    tools: Path,
    tmp_path: Path,
) -> None:
    stream = write_stream(tmp_path / "stream.jsonl", INIT, RESULT)

    result = session(
        "start",
        home,
        tools,
        stream,
        ARX_MODEL="gemini-3.8-flash-low",
        ARX_EFFORT="high",
        ARX_SECONDS_LEFT="3600",
    )

    assert result.returncode == 0
    assert result.stdout == stream.read_text()
    assert (home / ".arx" / "agy-session").read_text().strip() == CONVERSATION
    given = arguments(home)
    assert given[-1] == "--print=the instruction"
    for flag, value in [
        ("--model", "gemini-3.8-flash-low"),
        ("--effort", "high"),
        ("--print-timeout", "3600s"),
        ("--output-format", "stream-json"),
    ]:
        assert given[given.index(flag) + 1] == value
    assert "--dangerously-skip-permissions" in given
    assert given[given.index("--agent") + 1] == "arx"
    assert "--conversation" not in given


def test_continue_resumes_the_kept_conversation_or_exits_79(
    home: Path,
    tools: Path,
    tmp_path: Path,
) -> None:
    stream = write_stream(tmp_path / "stream.jsonl", INIT, RESULT)

    assert session("continue", home, tools, stream).returncode == NO_SESSION_EXIT
    (home / ".arx" / "agy-session").write_text(f"{CONVERSATION}\n")
    assert session("continue", home, tools, stream).returncode == NO_SESSION_EXIT

    conversations = home / ".gemini" / "antigravity-cli" / "conversations"
    conversations.mkdir(parents=True)
    (conversations / f"{CONVERSATION}.db").write_bytes(b"")
    result = session("continue", home, tools, stream, message="go on")

    assert result.returncode == 0
    given = arguments(home)
    assert given[given.index("--conversation") + 1] == CONVERSATION
    assert given[-1] == "--print=go on"


# The tools agy 1.5.13 gives its default agent, as the model names them, less its multi-agent
# tool, which arx's agent leaves out; and those arx's agent keeps on a task without public network.
# agy also knows the URL reader, which it offers no account of ours.
DEFAULT_AGENT_TOOLS = {
    "ask_question",
    "define_subagent",
    "edit_file",
    "invoke_subagent",
    "manage_subagents",
    "manage_task",
    "read_file",
    "run_command",
    "run_workflow",
    "schedule",
    "search_web",
    "send_message",
    "write_file",
}
LOCAL_TOOLS = {"run_command", "manage_task", "read_file", "edit_file", "write_file", "finish"}
BACKGROUND_NOTE = (
    "A command still running when your turn ends keeps your session waiting on it, and after 5 "
    "minutes arx ends the session, which closes the command's terminal (a command that writes to "
    "it then fails). To keep working while a long job runs, start it in a session of its own "
    "(setsid) with its output written to a file, and check that file."
)


def installed_agent(home: Path) -> tuple[list[str], str]:
    """The tools and the prompt of the agent the session installed for agy."""
    installed = home / ".gemini" / "config" / "agents" / "arx" / "agent.md"
    _, front_matter, prompt = installed.read_text().split("---\n", 2)
    listed = front_matter.split("tools:\n", 1)[1].split("mainAgent:", 1)[0]
    return [line.removeprefix("  - ") for line in listed.splitlines()], prompt


@pytest.mark.parametrize("network_mode", ["no-network", "public"])
def test_every_session_runs_arxs_own_agent_with_the_background_note(
    home: Path,
    tools: Path,
    tmp_path: Path,
    network_mode: str,
) -> None:
    stream = write_stream(tmp_path / "stream.jsonl", INIT, RESULT)
    (home / ".arx").mkdir()
    (home / ".arx" / "agy-session").write_text(f"{CONVERSATION}\n")
    conversations = home / ".gemini" / "antigravity-cli" / "conversations"
    conversations.mkdir(parents=True)
    (conversations / f"{CONVERSATION}.db").write_bytes(b"")

    for mode in ["start", "continue"]:
        session(mode, home, tools, stream, ARX_NETWORK_MODE=network_mode)

        given = arguments(home)
        assert given[given.index("--agent") + 1] == "arx"
        _, prompt = installed_agent(home)
        assert BACKGROUND_NOTE in " ".join(prompt.split())


def test_without_public_network_the_agent_has_local_tools_only(
    home: Path,
    tools: Path,
    tmp_path: Path,
) -> None:
    stream = write_stream(tmp_path / "stream.jsonl", INIT, RESULT)

    session("start", home, tools, stream, ARX_NETWORK_MODE="no-network")

    listed, _ = installed_agent(home)
    assert set(listed) == LOCAL_TOOLS and len(listed) == len(LOCAL_TOOLS)


def test_on_a_public_task_the_agent_keeps_every_tool_of_agys_default_agent(
    home: Path,
    tools: Path,
    tmp_path: Path,
) -> None:
    stream = write_stream(tmp_path / "stream.jsonl", INIT, RESULT)

    session("start", home, tools, stream)

    listed, _ = installed_agent(home)
    expected = DEFAULT_AGENT_TOOLS | LOCAL_TOOLS | {"read_url_content"}
    assert set(listed) == expected and len(listed) == len(expected)


def test_a_session_that_calls_web_search_without_public_network_is_ended(
    home: Path,
    tools: Path,
    tmp_path: Path,
) -> None:
    stream = write_stream(tmp_path / "stream.jsonl", INIT, SEARCH)
    started = time.monotonic()

    result = session(
        "start",
        home,
        tools,
        stream,
        ARX_NETWORK_MODE="no-network",
        FAKE_SLEEP="30",
    )

    assert result.returncode == 77
    assert time.monotonic() - started < 15
    assert "search_web" in result.stderr
    assert result.stdout.splitlines()[-1] == compact(SEARCH)


def test_web_search_on_a_public_task_is_left_alone(
    home: Path,
    tools: Path,
    tmp_path: Path,
) -> None:
    stream = write_stream(tmp_path / "stream.jsonl", INIT, SEARCH, RESULT)

    result = session("start", home, tools, stream, ARX_NETWORK_MODE="public")

    assert result.returncode == 0
    assert result.stdout == stream.read_text()


def test_a_gemini_api_key_is_used_only_without_a_google_sign_in(
    home: Path,
    tools: Path,
    tmp_path: Path,
) -> None:
    stream = write_stream(tmp_path / "stream.jsonl", INIT, RESULT)

    session("start", home, tools, stream, GEMINI_API_KEY="key")
    with_key = settings_given(home)

    sign_in = home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
    sign_in.parent.mkdir(parents=True)
    sign_in.write_text("{}")
    session("start", home, tools, stream, GEMINI_API_KEY="key")
    signed_in = settings_given(home)

    assert with_key["modelProvider"] == "gemini"
    assert "modelProvider" not in signed_in
    assert signed_in["toolPermission"] == "always-proceed" and not signed_in["useG1Credits"]


def install_sign_in(home: Path, line: str) -> None:
    """Run the adapter's `credential` script here, as the supervisor does on the box."""
    script = load_agent("antigravity").script("credential")
    assert script is not None
    environment = {**os.environ, "HOME": str(home)}
    subprocess.run(["bash", str(script)], input=f"{line}\n", text=True, env=environment, check=True)


def test_a_sign_in_agy_refreshed_is_kept_until_another_is_given(home: Path) -> None:
    sign_in = home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
    first = base64.b64encode(b'{"sign-in": 1}').decode()
    second = base64.b64encode(b'{"sign-in": 2}').decode()

    install_sign_in(home, first)
    installed = sign_in.read_text()
    sign_in.write_text('{"refreshed by agy": true}')
    install_sign_in(home, first)
    kept = sign_in.read_text()
    install_sign_in(home, second)

    assert installed == '{"sign-in": 1}'
    assert kept == '{"refreshed by agy": true}'
    assert sign_in.read_text() == '{"sign-in": 2}'
    assert oct(sign_in.stat().st_mode & 0o777) == "0o600"


# A Kimi session's id, and records of Kimi's own shape (the session's wire.jsonl): the bound model,
# a turn's prompt, a FetchURL call, a turn's end.
KIMI_SESSION = "session_0a1b2c3d-0000-4000-8000-000000000001"
KIMI_BOUND = {"type": "profile.bind", "agentId": "main", "modelAlias": "moonshotai/Kimi-K3.1-Pro"}
KIMI_PROMPT = {"type": "turn.prompt", "agentId": "main", "input": [{"type": "text", "text": "Go."}]}
KIMI_FETCH = {
    "type": "context.append_loop_event",
    "agentId": "main",
    "event": {
        "type": "tool.call",
        "toolCallId": "call_1",
        "name": "FetchURL",
        "args": {"url": "https://example.com"},
    },
}
KIMI_ENDED = {"type": "turn.ended", "agentId": "main", "turnId": 0, "reason": "completed"}

# Keeps its arguments and the API key it would send in the home, adds the record it is given to its
# session's record (a new session unless --session names one), then waits as long as it is told to,
# with a background command of its own running all along, or an idle connection open, when told
# to. The connection's listener is not its child: the subshell that starts it exits at once.
FAKE_KIMI = """#!/usr/bin/env bash
printf '%s\\n' "$@" > "$HOME/kimi-arguments"
printf '%s' "$MODAL_PROXY_TOKEN" > "$HOME/kimi-key"
id=FAKE_ID
previous=""
for argument in "$@"; do
  [ "$previous" = --session ] && id=$argument
  previous=$argument
done
record="$HOME/.kimi-code/sessions/wd_app_0123456789ab/$id/agents/main/wire.jsonl"
mkdir -p "$(dirname "$record")"
cat /fake/record.jsonl >> "$record"
[ -n "${FAKE_BACKGROUND:-}" ] && sleep "$FAKE_BACKGROUND" &
if [ -n "${FAKE_CONNECTION:-}" ]; then
  (perl -MIO::Socket::INET -e '$listener = IO::Socket::INET->new(Listen => 1,
    LocalAddr => "127.0.0.1", LocalPort => 7777, ReuseAddr => 1) or die;
    $connection = $listener->accept; sleep 600' &)
  until exec 3<> /dev/tcp/127.0.0.1/7777; do sleep 0.2; done 2> /dev/null
fi
exec sleep "${FAKE_SLEEP:-0}"
""".replace("FAKE_ID", KIMI_SESSION)

needs_docker = pytest.mark.skipif(not docker_available(), reason="needs Docker")


@pytest.fixture
def kimi_tools(tmp_path: Path) -> Path:
    folder = tmp_path / "kimi-tools"
    folder.mkdir()
    for name, text in (("kimi", FAKE_KIMI), ("rg", "#!/bin/sh\n")):
        (folder / name).write_text(text)
        (folder / name).chmod(0o755)
    return folder


def kimi_session(
    mode: str,
    home: Path,
    tools: Path,
    record: Path,
    message: str = "the instruction",
    **environment: str,
) -> subprocess.CompletedProcess[str]:
    """The Kimi adapter's `session` in a container, as the agent's user, with `record` as what
    the stand-in adds to its session's record."""
    adapter = load_agent("kimi").directory
    env = {
        "HOME": "/arx/home",
        "ARX_TOOLS": "/arx/tools",
        "MODAL_MODEL_API_URL": "https://endpoint.us-west.modal.direct/v1",
        "MODAL_PROXY_TOKEN_ID": "wk-the-id",
        "MODAL_PROXY_TOKEN_SECRET": "ws-the-secret",
        "ARX_MODEL": "moonshotai/Kimi-K3.1-Pro",
        **environment,
    }
    argv = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{adapter}:/arx/bin/agent:ro",
        "-v",
        f"{tools}:/arx/tools:ro",
        "-v",
        f"{home}:/arx/home",
        "-v",
        f"{record}:/fake/record.jsonl:ro",
    ]
    for key, value in env.items():
        argv += ["-e", f"{key}={value}"]
    argv += [IMAGE, "bash", "/arx/bin/agent/session", mode]
    return subprocess.run(
        argv,
        input=message,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def kimi_arguments(home: Path) -> list[str]:
    return (home / "kimi-arguments").read_text().splitlines()


@needs_docker
def test_a_kimi_session_starts_on_the_runs_endpoint_and_keeps_the_session_id(
    home: Path,
    kimi_tools: Path,
    tmp_path: Path,
) -> None:
    record = write_stream(tmp_path / "record.jsonl", KIMI_BOUND, KIMI_PROMPT, KIMI_ENDED)

    result = kimi_session("start", home, kimi_tools, record, ARX_EFFORT="max")

    assert result.returncode == 0, result.stderr
    assert result.stdout == record.read_text()
    assert (home / ".arx" / "kimi-session").read_text().strip() == KIMI_SESSION
    given = kimi_arguments(home)
    assert given[given.index("--output-format") + 1] == "stream-json"
    assert given[given.index("--prompt") + 1] == "the instruction"
    assert "--session" not in given and "--model" not in given

    config = tomllib.loads((home / ".kimi-code" / "config.toml").read_text())
    provider = config["providers"]["endpoint"]
    assert provider["type"] == "openai" and provider["api_key_env"] == "MODAL_PROXY_TOKEN"
    assert provider["base_url"] == "https://endpoint.us-west.modal.direct/v1"
    assert provider["custom_headers"]["Modal-Routing-Affinity-Key"]
    assert config["default_model"] == "moonshotai/Kimi-K3.1-Pro"
    assert config["models"]["moonshotai/Kimi-K3.1-Pro"]["provider"] == "endpoint"
    assert config["thinking"]["effort"] == "max"
    assert config["tools"]["disabled"] == []

    # The endpoint's key is the proxy token's id and secret joined, given to Kimi and never written
    # into its configuration.
    assert (home / "kimi-key").read_text() == "wk-the-id.ws-the-secret"
    assert "the-secret" not in (home / ".kimi-code" / "config.toml").read_text()


@needs_docker
def test_a_kimi_continue_resumes_the_kept_session_from_where_it_left_off_or_exits_79(
    home: Path,
    kimi_tools: Path,
    tmp_path: Path,
) -> None:
    first = write_stream(tmp_path / "first.jsonl", KIMI_BOUND, KIMI_PROMPT, KIMI_ENDED)
    second = write_stream(tmp_path / "second.jsonl", KIMI_PROMPT, KIMI_ENDED)

    nothing_yet = kimi_session("continue", home, kimi_tools, first)
    kimi_session("start", home, kimi_tools, first)
    routing_key = (home / ".arx" / "kimi-routing-key").read_text()
    result = kimi_session("continue", home, kimi_tools, second, message="go on")

    assert nothing_yet.returncode == NO_SESSION_EXIT
    assert result.returncode == 0
    assert result.stdout == second.read_text()
    given = kimi_arguments(home)
    assert given[given.index("--session") + 1] == KIMI_SESSION
    assert given[given.index("--prompt") + 1] == "go on"
    assert (home / ".arx" / "kimi-routing-key").read_text() == routing_key


@needs_docker
def test_a_kimi_session_without_an_effort_asks_for_high(
    home: Path,
    kimi_tools: Path,
    tmp_path: Path,
) -> None:
    record = write_stream(tmp_path / "record.jsonl", KIMI_BOUND, KIMI_ENDED)

    kimi_session("start", home, kimi_tools, record)

    config = tomllib.loads((home / ".kimi-code" / "config.toml").read_text())
    assert config["thinking"]["effort"] == "high"


@needs_docker
def test_a_kimi_session_whose_record_is_gone_exits_79(
    home: Path,
    kimi_tools: Path,
    tmp_path: Path,
) -> None:
    record = write_stream(tmp_path / "record.jsonl", KIMI_BOUND, KIMI_ENDED)
    (home / ".arx").mkdir()
    (home / ".arx" / "kimi-session").write_text(f"{KIMI_SESSION}\n")

    result = kimi_session("continue", home, kimi_tools, record)

    assert result.returncode == NO_SESSION_EXIT


@needs_docker
def test_without_public_network_kimi_has_no_web_tools_and_a_call_ends_the_session(
    home: Path,
    kimi_tools: Path,
    tmp_path: Path,
) -> None:
    record = write_stream(tmp_path / "record.jsonl", KIMI_BOUND, KIMI_PROMPT, KIMI_FETCH)
    started = time.monotonic()

    result = kimi_session(
        "start",
        home,
        kimi_tools,
        record,
        ARX_NETWORK_MODE="no-network",
        FAKE_SLEEP="60",
    )

    assert result.returncode == 77
    assert time.monotonic() - started < 30
    assert "FetchURL" in result.stderr
    assert result.stdout.splitlines()[-1] == compact(KIMI_FETCH)
    config = tomllib.loads((home / ".kimi-code" / "config.toml").read_text())
    assert config["tools"]["disabled"] == ["WebSearch", "FetchURL"]


@needs_docker
def test_kimi_fetching_a_url_on_a_public_task_is_left_alone(
    home: Path,
    kimi_tools: Path,
    tmp_path: Path,
) -> None:
    record = write_stream(tmp_path / "record.jsonl", KIMI_BOUND, KIMI_FETCH, KIMI_ENDED)

    result = kimi_session("start", home, kimi_tools, record, ARX_NETWORK_MODE="public")

    assert result.returncode == 0
    assert result.stdout == record.read_text()


# The guard against a Kimi that has ended its turn but not exited, checked every second: it ends
# Kimi after three seconds with no work, or eight with no process or record whatever its
# connections.
QUICK_GUARD = {
    "ARX_KIMI_GRACE_SECONDS": "3",
    "ARX_KIMI_BACKSTOP_SECONDS": "8",
    "ARX_KIMI_POLL_SECONDS": "1",
}
GUARD_ENDED = "arx ended the session"


@needs_docker
def test_a_kimi_that_ends_its_turn_and_never_exits_is_ended_as_a_normal_end(
    home: Path,
    kimi_tools: Path,
    tmp_path: Path,
) -> None:
    record = write_stream(tmp_path / "record.jsonl", KIMI_BOUND, KIMI_PROMPT, KIMI_ENDED)
    started = time.monotonic()

    result = kimi_session("start", home, kimi_tools, record, FAKE_SLEEP="600", **QUICK_GUARD)

    assert result.returncode == 0, result.stderr
    assert time.monotonic() - started < 60
    assert GUARD_ENDED in result.stderr and "did not exit" in result.stderr
    assert result.stdout == record.read_text()
    assert (home / ".arx" / "kimi-session").read_text().strip() == KIMI_SESSION


@needs_docker
def test_a_kimi_with_a_background_command_running_after_its_turn_is_left_alone(
    home: Path,
    kimi_tools: Path,
    tmp_path: Path,
) -> None:
    record = write_stream(tmp_path / "record.jsonl", KIMI_BOUND, KIMI_PROMPT, KIMI_ENDED)
    started = time.monotonic()

    result = kimi_session(
        "start",
        home,
        kimi_tools,
        record,
        FAKE_SLEEP="12",
        FAKE_BACKGROUND="600",
        **QUICK_GUARD,
    )

    assert result.returncode == 0, result.stderr
    assert time.monotonic() - started >= 12
    assert GUARD_ENDED not in result.stderr


@needs_docker
def test_a_kimi_holding_an_idle_connection_after_its_turn_is_ended_by_the_backstop(
    home: Path,
    kimi_tools: Path,
    tmp_path: Path,
) -> None:
    record = write_stream(tmp_path / "record.jsonl", KIMI_BOUND, KIMI_PROMPT, KIMI_ENDED)
    started = time.monotonic()

    result = kimi_session(
        "start",
        home,
        kimi_tools,
        record,
        FAKE_SLEEP="600",
        FAKE_CONNECTION="1",
        **QUICK_GUARD,
    )

    # The connection counts as work past the grace, and only the backstop ends Kimi.
    elapsed = time.monotonic() - started
    assert result.returncode == 0, result.stderr
    assert 8 <= elapsed < 60
    assert GUARD_ENDED in result.stderr and "the connection it held" in result.stderr
    assert result.stdout == record.read_text()


@needs_docker
def test_a_kimi_still_in_its_turn_is_left_alone(
    home: Path,
    kimi_tools: Path,
    tmp_path: Path,
) -> None:
    record = write_stream(tmp_path / "record.jsonl", KIMI_BOUND, KIMI_PROMPT)
    started = time.monotonic()

    result = kimi_session("start", home, kimi_tools, record, FAKE_SLEEP="8", **QUICK_GUARD)

    assert result.returncode == 0, result.stderr
    assert time.monotonic() - started >= 8
    assert GUARD_ENDED not in result.stderr


@needs_docker
def test_a_kimi_that_exits_after_its_turn_is_unaffected_by_the_guard(
    home: Path,
    kimi_tools: Path,
    tmp_path: Path,
) -> None:
    record = write_stream(tmp_path / "record.jsonl", KIMI_BOUND, KIMI_PROMPT, KIMI_ENDED)
    started = time.monotonic()

    result = kimi_session("start", home, kimi_tools, record, FAKE_SLEEP="1", **QUICK_GUARD)

    assert result.returncode == 0, result.stderr
    assert time.monotonic() - started < 30
    assert result.stderr == ""
    assert result.stdout == record.read_text()


@needs_docker
@pytest.mark.parametrize(
    ("missing", "named"),
    [
        ("MODAL_MODEL_API_URL", "MODAL_MODEL_API_URL"),
        ("MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_ID"),
        ("MODAL_PROXY_TOKEN_SECRET", "MODAL_PROXY_TOKEN_SECRET"),
        ("ARX_MODEL", "--model"),
    ],
)
def test_a_kimi_session_without_its_endpoint_or_model_says_what_is_missing(
    missing: str,
    named: str,
    home: Path,
    kimi_tools: Path,
    tmp_path: Path,
) -> None:
    record = write_stream(tmp_path / "record.jsonl", KIMI_BOUND)

    result = kimi_session("start", home, kimi_tools, record, **{missing: ""})

    assert result.returncode == 2
    assert named in result.stderr
    assert not (home / "kimi-arguments").exists()


# agy's wait on background tasks, as its stderr announces it once its turn has ended, and the
# notice of a task that ended, which starts its next turn.
AGY_WAITING = "root agent idle; waiting up to 10h0m0s for 1 background task(s)"
TASK_ENDED = {
    "event": "step_update",
    "step_update": {
        "conversation_id": CONVERSATION,
        "step_index": 4,
        "state": "DONE",
        "step_type": "system_message",
    },
}

# Writes its arguments and the stream it was given, then, with FAKE_JOB, starts a job in its own
# process group (so only a signal to the whole group would reach it) and says on stderr that it
# waits for it; with FAKE_TURN_AFTER, writes a later stream that many seconds on; then waits as
# long as it is told to. The streams are written line by line: cat from a file Docker Desktop
# shares into the pipe now and then fails ("Bad file descriptor").
FAKE_WAITING_AGY = """#!/usr/bin/env bash
printf '%s\\n' "$@" > "$HOME/agy-arguments"
write() { while IFS= read -r line; do printf '%s\\n' "$line"; done < "$1"; }
write /fake/stream.jsonl
if [ -n "${FAKE_JOB:-}" ]; then
  sleep 600 < /dev/null > /dev/null 2>&1 &
  echo $! > "$HOME/job-pid"
  echo "AGY_WAITING" >&2
fi
if [ -n "${FAKE_TURN_AFTER:-}" ]; then
  sleep "$FAKE_TURN_AFTER"
  write /fake/later.jsonl
fi
exec sleep "${FAKE_SLEEP:-0}"
""".replace("AGY_WAITING", AGY_WAITING)

# The session as the box runs it, followed by a look, a second later, at the job the stand-in
# started: its process state (S while it sleeps) or "gone", in the home's job-state.
SESSION_THEN_JOB = """bash /arx/bin/agent/session "$0"
code=$?
sleep 1
state=gone
if [ -s "$HOME/job-pid" ] && [ -r "/proc/$(cat "$HOME/job-pid")/stat" ]; then
  state=$(cut -d ' ' -f 3 "/proc/$(cat "$HOME/job-pid")/stat")
fi
echo "$state" > "$HOME/job-state"
exit "$code"
"""

# The guard against an agy waiting on its background tasks, checked every second: it ends agy
# after three seconds of waiting with no new output.
QUICK_WAIT_GUARD = {"ARX_AGY_GRACE_SECONDS": "3", "ARX_AGY_POLL_SECONDS": "1"}


@pytest.fixture
def waiting_agy_tools(tmp_path: Path) -> Path:
    folder = tmp_path / "waiting-agy-tools"
    folder.mkdir()
    agy = folder / "agy"
    agy.write_text(FAKE_WAITING_AGY)
    agy.chmod(0o755)
    return folder


def agy_session_in_container(
    mode: str,
    home: Path,
    tools: Path,
    stream: Path,
    later: Path | None = None,
    message: str = "the instruction",
    **environment: str,
) -> subprocess.CompletedProcess[str]:
    """The Antigravity adapter's `session` in a container, as the agent's user (its guard reads
    /proc), with `stream` as what the stand-in writes and `later` as what it writes after
    FAKE_TURN_AFTER seconds."""
    adapter = load_agent("antigravity").directory
    env = {"HOME": "/arx/home", "ARX_TOOLS": "/arx/tools", **environment}
    argv = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{adapter}:/arx/bin/agent:ro",
        "-v",
        f"{tools}:/arx/tools:ro",
        "-v",
        f"{home}:/arx/home",
        "-v",
        f"{stream}:/fake/stream.jsonl:ro",
    ]
    if later is not None:
        argv += ["-v", f"{later}:/fake/later.jsonl:ro"]
    for key, value in env.items():
        argv += ["-e", f"{key}={value}"]
    argv += [IMAGE, "bash", "-c", SESSION_THEN_JOB, mode]
    return subprocess.run(
        argv,
        input=message,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@needs_docker
def test_an_agy_waiting_on_its_background_job_is_ended_and_the_job_left_running(
    home: Path,
    waiting_agy_tools: Path,
    tmp_path: Path,
) -> None:
    stream = write_stream(tmp_path / "stream.jsonl", INIT)
    started = time.monotonic()

    result = agy_session_in_container(
        "start",
        home,
        waiting_agy_tools,
        stream,
        FAKE_JOB="1",
        FAKE_SLEEP="600",
        **QUICK_WAIT_GUARD,
    )

    job = (home / "job-pid").read_text().strip()
    assert result.returncode == 0, result.stderr
    assert time.monotonic() - started < 60
    assert AGY_WAITING in result.stderr
    assert "arx ended the session" in result.stderr and f"pid {job}: sleep 600" in result.stderr
    assert (home / "job-state").read_text().strip() == "S"
    assert result.stdout == stream.read_text()
    assert (home / ".arx" / "agy-session").read_text().strip() == CONVERSATION

    # The next `continue` names the job to the agent once, before the supervisor's message.
    conversations = home / ".gemini" / "antigravity-cli" / "conversations"
    conversations.mkdir(parents=True)
    (conversations / f"{CONVERSATION}.db").write_bytes(b"")
    resumed = agy_session_in_container("continue", home, waiting_agy_tools, stream, message="go on")
    prompt = (home / "agy-arguments").read_text().split("--print=", 1)[1]
    agy_session_in_container("continue", home, waiting_agy_tools, stream, message="go on again")
    prompt_again = (home / "agy-arguments").read_text().split("--print=", 1)[1]

    assert resumed.returncode == 0, resumed.stderr
    assert prompt.startswith("arx ended your last session: its turn had ended")
    assert prompt.endswith(f"Still running then:\npid {job}: sleep 600\n\ngo on\n")
    assert prompt_again == "go on again\n"


@needs_docker
def test_an_agy_whose_job_ends_and_starts_a_turn_within_the_grace_is_left_alone(
    home: Path,
    waiting_agy_tools: Path,
    tmp_path: Path,
) -> None:
    stream = write_stream(tmp_path / "stream.jsonl", INIT)
    later = write_stream(tmp_path / "later.jsonl", TASK_ENDED, RESULT)
    started = time.monotonic()

    result = agy_session_in_container(
        "start",
        home,
        waiting_agy_tools,
        stream,
        later,
        FAKE_JOB="1",
        FAKE_TURN_AFTER="1",
        FAKE_SLEEP="12",
        **{**QUICK_WAIT_GUARD, "ARX_AGY_GRACE_SECONDS": "6"},
    )

    # The turn the job's end starts, a second into the wait, ends it: the twelve seconds agy
    # then takes in its turn are past the grace.
    assert result.returncode == 0, result.stderr
    assert time.monotonic() - started >= 13
    assert "arx ended the session" not in result.stderr
    assert result.stdout == stream.read_text() + later.read_text()
    assert not (home / ".arx" / "agy-left-running").exists()


@needs_docker
def test_an_agy_quiet_in_its_turn_is_left_alone(
    home: Path,
    waiting_agy_tools: Path,
    tmp_path: Path,
) -> None:
    stream = write_stream(tmp_path / "stream.jsonl", INIT, RESULT)
    started = time.monotonic()

    result = agy_session_in_container(
        "start",
        home,
        waiting_agy_tools,
        stream,
        FAKE_SLEEP="6",
        **QUICK_WAIT_GUARD,
    )

    assert result.returncode == 0, result.stderr
    assert time.monotonic() - started >= 6
    assert result.stderr == ""
    assert result.stdout == stream.read_text()
