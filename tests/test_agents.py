"""Agents: the adapters load, sign-ins become credentials that last the run (access-only for
Codex, whole for Grok and Antigravity, which refresh on the box), a run signs in with one
credential or an API key, and every agent's transcript reads into the one event model."""

import base64
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from arx import runs
from arx.agents import NO_SESSION_EXIT, Agent, agent_names, load_agent, transcript_format
from arx.agents.credentials import (
    Credential,
    CredentialError,
    account_credential,
    antigravity_login,
    choose_credential,
    codex_login,
    grok_login,
    muse_login,
)
from arx.agents.transcripts import AntigravityEvents, CodexEvents, KimiEvents, reader_for
from arx.box_files.proxy import is_allowed
from arx.logs import format_line
from arx.tui.transcript import parse_transcript
from tests.test_checkpoint_tasks import CopyBox
from tests.test_task_and_compose import make_plan

FIXTURES = Path(__file__).parent / "fixtures"
BUILT_IN = ("antigravity", "claude-code", "codex", "grok", "kimi", "muse")

# Each agent's API key and the host its CLI sends it to, as checked against each pinned CLI
# (2026-11-20): Claude Code 2.1.322, Codex 0.169.0, Grok 1.0.70, Muse 1.4.12, Kimi Code 2.7.2
# (the hosts of Modal's Model APIs, where Kimi K3.1 Pro is served).
API_KEYS = {
    "antigravity": ("GEMINI_API_KEY", "generativelanguage.googleapis.com"),
    "claude-code": ("ANTHROPIC_API_KEY", "api.anthropic.com"),
    "codex": ("OPENAI_API_KEY", "api.openai.com"),
    "grok": ("XAI_API_KEY", "api.x.ai"),
    "kimi": ("MODAL_PROXY_TOKEN_SECRET", "*.us-west.modal.direct"),
    "muse": ("META_API_KEY", "api.meta.ai"),
}


@pytest.fixture(autouse=True)
def arx_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ARX_HOME", str(tmp_path / "arx-home"))
    return tmp_path / "arx-home"


def jwt(expires_at: float) -> str:
    claims = base64.urlsafe_b64encode(json.dumps({"exp": expires_at}).encode()).decode()
    return f"header.{claims.rstrip('=')}.signature"


def codex_account(arx_home: Path, name: str, expires_at: float, refresh_token: str) -> Path:
    account = arx_home / "accounts" / "codex" / name
    (account / ".codex").mkdir(parents=True)
    tokens = {
        "id_token": "id",
        "access_token": jwt(expires_at),
        "refresh_token": refresh_token,
        "account_id": "acct",
    }
    auth = {"auth_mode": "chatgpt", "OPENAI_API_KEY": None, "tokens": tokens, "last_refresh": "x"}
    (account / ".codex" / "auth.json").write_text(json.dumps(auth))
    return account


@pytest.mark.parametrize("name", BUILT_IN)
def test_every_built_in_adapter_loads_with_executable_scripts(name: str) -> None:
    agent = load_agent(name)

    assert agent.hosts and agent.title
    for script in ("install", "session", "chat"):
        path = agent.script(script)
        assert path is not None and os.access(path, os.X_OK), f"{name}/{script}"


def test_the_agents_are_the_built_in_ones_plus_your_own(arx_home: Path) -> None:
    mine = arx_home / "agents" / "mine"
    mine.mkdir(parents=True)
    (mine / "agent.toml").write_text('title = "Mine"\nhosts = ["example.com"]\n')
    for script in ("install", "session"):
        (mine / script).write_text("#!/usr/bin/env bash\n")

    assert agent_names() == sorted([*BUILT_IN, "mine"])
    assert load_agent("mine").transcript == "raw"
    assert transcript_format("oracle") == "raw"
    assert transcript_format("codex") == "codex"


def test_the_no_session_exit_matches_the_supervisor() -> None:
    supervisor = Path(__file__).parents[1] / "src" / "arx" / "box_files" / "supervise.sh"

    assert f"NO_SESSION_EXIT={NO_SESSION_EXIT}" in supervisor.read_text()


def test_a_codex_credential_never_carries_the_refresh_token(arx_home: Path) -> None:
    expires_at = time.time() + 240 * 3600
    account = codex_account(arx_home, "main", expires_at, "the-refresh-token")

    login = codex_login(account)

    sent = json.loads(base64.b64decode(login.value))
    assert sent["tokens"]["refresh_token"] == ""
    assert sent["tokens"]["access_token"] == jwt(expires_at)
    assert login.refreshable and abs(login.expires_at - expires_at) < 1


def test_a_grok_credential_is_the_whole_sign_in_with_its_refresh_token(
    arx_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    account = arx_home / "accounts" / "grok" / "main"
    (account / ".grok").mkdir(parents=True)
    entry = {"key": "access", "refresh_token": "refresh", "expires_at": "2020-01-02T03:04:05Z"}
    (account / ".grok" / "auth.json").write_text(json.dumps({"https://auth.x.ai::client": entry}))
    refreshed: list[Path] = []
    monkeypatch.setattr(
        "arx.agents.credentials.refresh_account",
        lambda agent, account: refreshed.append(account),
    )

    login = grok_login(account)
    credential = account_credential(load_agent("grok"), "main", 24 * 3600)

    sent = json.loads(base64.b64decode(login.value))
    assert sent["https://auth.x.ai::client"]["refresh_token"] == "refresh"
    assert login.expires_at is None and not login.refreshable

    # An expired access token is no reason to refresh here: Grok refreshes it on the box.
    assert credential.value == login.value and credential.expires_at is None
    assert refreshed == []


def install_grok_sign_in(home: Path, line: str) -> None:
    """Run the adapter's `credential` script on this machine, as the supervisor does on the box."""
    script = load_agent("grok").script("credential")
    environment = {**os.environ, "HOME": str(home)}
    subprocess.run(["bash", str(script)], input=f"{line}\n", text=True, env=environment, check=True)


def test_a_grok_sign_in_refreshed_on_the_box_is_kept_until_another_is_given(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    auth = home / ".grok" / "auth.json"
    first = base64.b64encode(b'{"sign-in": 1}').decode()
    second = base64.b64encode(b'{"sign-in": 2}').decode()

    install_grok_sign_in(home, first)
    installed = auth.read_text()
    auth.write_text('{"refreshed by grok": true}')
    install_grok_sign_in(home, first)
    kept = auth.read_text()
    install_grok_sign_in(home, second)

    assert installed == '{"sign-in": 1}'
    assert kept == '{"refreshed by grok": true}'
    assert auth.read_text() == '{"sign-in": 2}'
    assert oct(auth.stat().st_mode & 0o777) == "0o600"


def muse_account(arx_home: Path, name: str) -> Path:
    account = arx_home / "accounts" / "muse" / name
    (account / ".config" / "muse").mkdir(parents=True)
    meta = {"access_token": "the-sign-in-token", "api_key": "LLM|the-key", "mechanism": "oauth"}
    auth = {"schema_version": 1, "providers": {"meta": meta}}
    (account / ".config" / "muse" / "auth.json").write_text(json.dumps(auth))
    return account


def test_a_muse_credential_is_the_api_key_alone(arx_home: Path) -> None:
    account = muse_account(arx_home, "main")

    login = muse_login(account)

    assert login.value == "LLM|the-key"
    assert login.expires_at is None and not login.refreshable


def test_a_sign_in_with_no_expiry_is_sent_without_a_refresh(
    arx_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    muse_account(arx_home, "main")
    refreshed: list[Path] = []
    monkeypatch.setattr(
        "arx.agents.credentials.refresh_account",
        lambda agent, account: refreshed.append(account),
    )

    credential = account_credential(load_agent("muse"), "main", 24 * 3600)

    assert credential.value == "LLM|the-key" and credential.expires_at is None
    assert refreshed == []


def test_an_account_is_refreshed_only_when_it_would_not_outlast_the_run(
    arx_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    account = codex_account(arx_home, "main", time.time() + 2 * 3600, "refresh")
    agent = load_agent("codex")
    refreshed: list[Path] = []

    def refresh(agent_seen: Agent, account_seen: Path) -> None:
        refreshed.append(account_seen)
        auth = json.loads((account_seen / ".codex" / "auth.json").read_text())
        auth["tokens"]["access_token"] = jwt(time.time() + 240 * 3600)
        (account_seen / ".codex" / "auth.json").write_text(json.dumps(auth))

    monkeypatch.setattr("arx.agents.credentials.refresh_account", refresh)

    short_run = account_credential(agent, "main", 600)
    long_run = account_credential(agent, "main", 12 * 3600)

    assert refreshed == [account]
    assert short_run.expires_at is not None and long_run.expires_at is not None
    assert long_run.expires_at > time.time() + 200 * 3600


def test_an_expired_sign_in_that_cannot_refresh_asks_for_a_new_one(arx_home: Path) -> None:
    codex_account(arx_home, "old", time.time() - 60, "")

    with pytest.raises(CredentialError, match="arx login codex old"):
        account_credential(load_agent("codex"), "old", 600)


def test_a_run_signs_in_with_its_only_account_or_the_one_it_names(arx_home: Path) -> None:
    agent = load_agent("codex")
    codex_account(arx_home, "main", time.time() + 240 * 3600, "")

    assert choose_credential(agent, 600).label == "main"

    codex_account(arx_home, "second", time.time() + 240 * 3600, "")
    with pytest.raises(CredentialError, match="choose one with --account"):
        choose_credential(agent, 600)
    assert choose_credential(agent, 600, account="second").label == "second"


def test_an_api_key_takes_the_place_of_an_account_unless_one_is_named(arx_home: Path) -> None:
    agent = load_agent("codex")
    codex_account(arx_home, "main", time.time() + 240 * 3600, "")
    environment = {"OPENAI_API_KEY": "sk-test"}

    assert choose_credential(agent, 600, environment=environment) is None
    assert choose_credential(agent, 600, "main", environment).label == "main"


def test_a_claude_run_takes_its_one_token_out_of_the_agents_environment() -> None:
    agent = load_agent("claude-code")
    environment = {"CLAUDE_CODE_OAUTH_TOKEN": "the-token", "ARX_EFFORT": "high"}

    credential = choose_credential(agent, 600, environment=environment)

    assert credential is not None and credential.value == "the-token"
    assert environment == {"ARX_EFFORT": "high"}
    assert choose_credential(agent, 600, environment={"ANTHROPIC_API_KEY": "sk-ant"}) is None


def test_a_claude_run_pointed_at_another_endpoint_may_reach_its_host() -> None:
    # ANTHROPIC_BASE_URL in --env-file sends Claude Code elsewhere (an Anthropic-compatible
    # endpoint): its host joins the allowlist, and an endpoint that is not https stops the run.
    agent = load_agent("claude-code")
    endpoint = {"ANTHROPIC_BASE_URL": "https://models.example.com/v1/anthropic/api"}

    assert agent.model_hosts({}) == ("api.anthropic.com",)
    assert agent.model_hosts(endpoint) == ("api.anthropic.com", "models.example.com")
    assert load_agent("codex").model_hosts(endpoint) == load_agent("codex").hosts
    with pytest.raises(ValueError, match="https URL"):
        agent.model_hosts({"ANTHROPIC_BASE_URL": "http://models.example.com"})


@pytest.mark.parametrize("name", BUILT_IN)
def test_every_agent_can_run_on_an_api_key_alone(name: str) -> None:
    # No account and no token: the key from --env-file is all the run needs, and the run's proxy
    # lets the CLI reach the API the key is for.
    agent = load_agent(name)
    key, host = API_KEYS[name]
    request = runs.RunRequest(task_dir=Path("task"), agent_kind=name)

    assert key in agent.api_key_env and host in agent.hosts
    assert runs.run_credential(request, agent, {key: "the-key"}, 600) is None
    with pytest.raises((CredentialError, ValueError)):
        runs.run_credential(request, agent, {}, 600)


def test_codex_signs_in_with_an_openai_api_key(tmp_path: Path) -> None:
    # `codex exec` reads its key from CODEX_API_KEY only; a stand-in CLI shows what it was given.
    tools = tmp_path / "tools"
    (tools / "bin").mkdir(parents=True)
    (tools / "bin" / "codex").write_text('#!/bin/sh\necho "key=$CODEX_API_KEY"\n')
    (tools / "bin" / "codex").chmod(0o755)
    session = load_agent("codex").script("session")
    environment = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "ARX_TOOLS": str(tools),
        "OPENAI_API_KEY": "sk-from-env-file",
    }

    result = subprocess.run(
        [str(session), "start"],
        input="Do the task.\n",
        capture_output=True,
        text=True,
        env=environment,
        check=True,
    )

    assert result.stdout.strip() == "key=sk-from-env-file"


def test_a_runs_credential_is_one_root_only_line(tmp_path: Path) -> None:
    box = CopyBox(tmp_path)
    plan = make_plan()
    credential = Credential("main", "the-token")

    runs.write_run_files(box, plan, {}, None, "Do it.", {}, credential, "tok", "adm")

    secrets = tmp_path / plan.run_dir.strip("/") / "secrets"
    assert (secrets / "credential").read_text() == "the-token\n"
    assert (secrets / "label").read_text() == "main\n"
    assert (secrets / "credential").stat().st_mode & 0o777 == 0o600


def test_a_codex_run_reads_into_the_event_model() -> None:
    events = parse_transcript((FIXTURES / "codex-run.jsonl").read_bytes(), "codex")
    kinds = [event.type for event in events]

    assert kinds[:4] == ["arx", "session", "progress", "text"]
    calls = [event for event in events if event.type == "tool_call"]
    results = [event for event in events if event.type == "tool_result"]
    assert len(calls) == len(results) == 4
    assert all(call.is_bash for call in calls)
    assert calls[0].data["input"]["command"].startswith("/bin/sh -lc")
    assert results[0].tool_use_id == calls[0].tool_use_id
    assert "public=1.0" in results[0].text


def test_a_codex_item_that_only_completes_gets_its_call_and_result() -> None:
    read = CodexEvents()
    item = {"id": "i9", "type": "file_change", "status": "completed", "changes": [{"path": "a"}]}

    pairs = read({"type": "item.completed", "item": item})

    assert [kind for kind, _ in pairs] == ["tool_call", "tool_result"]
    assert pairs[0][1]["name"] == "apply_patch"


def test_arx_logs_formats_a_codex_line() -> None:
    line = (FIXTURES / "codex-run.jsonl").read_text().splitlines()[4]

    printed = format_line(line, width=80, read=CodexEvents())

    assert printed[0].startswith("bash       /bin/sh -lc")


def test_a_grok_run_reads_into_the_event_model() -> None:
    events = parse_transcript((FIXTURES / "grok-run.jsonl").read_bytes(), "grok")
    sessions = [event for event in events if event.type == "session"]
    calls = [event for event in events if event.type == "tool_call"]
    results = {event.tool_use_id: event for event in events if event.type == "tool_result"}

    assert sessions[0].data["agent"] == "Grok" and sessions[0].data["model"] == "grok-4.7"
    shell = [call for call in calls if call.is_bash]
    assert shell and all(call.data["input"]["command"] for call in shell)

    # Grok's own result objects are read down to the text the model was shown.
    assert results[shell[0].tool_use_id].text.startswith("exit: 0")
    listing = next(call for call in calls if call.data["name"] == "list_dir")
    assert results[listing.tool_use_id].text.startswith("- /app/")
    assert any(event.type == "result" for event in events)


def test_a_muse_run_reads_into_the_event_model() -> None:
    events = parse_transcript((FIXTURES / "muse-run.jsonl").read_bytes(), "muse")
    kinds = {event.type for event in events}
    calls = [event for event in events if event.type == "tool_call"]
    results = {event.tool_use_id: event for event in events if event.type == "tool_result"}

    session = next(event for event in events if event.type == "session")
    assert session.data == {"agent": "Muse", "model": "muse-wonder-1.0-contributor"}
    assert {"prompt", "withheld", "text", "result"} <= kinds
    assert calls[0].is_bash and calls[0].data["input"]["command"].startswith("ls -R /app")
    assert results[calls[0].tool_use_id].text.startswith("exit: 0")
    assert "finish --note" in calls[-1].data["input"]["command"]


def test_arx_logs_formats_a_muse_session() -> None:
    read = reader_for("muse")
    printed = [
        text
        for line in (FIXTURES / "muse-run.jsonl").read_text().splitlines()
        for text in format_line(line, width=80, read=read)
    ]

    assert printed[0] == "session    Muse model muse-wonder-1.0-contributor"
    assert printed[1].startswith("bash       ls -R /app")
    assert printed[-1] == "end        completed"


def test_a_grok_search_result_kept_as_bytes_reads_as_text() -> None:
    result = {"type": "GrepSearch", "stdout": list(b"a.txt:1:found\n"), "exit_code": 0}
    block = {"type": "tool_result", "tool_use_id": "call-1", "content": json.dumps(result)}
    line = {"type": "user", "message": {"role": "user", "content": [block]}}

    pairs = reader_for("grok")(line)

    assert pairs == [
        ("tool_result", {"tool_use_id": "call-1", "content": "a.txt:1:found\n", "is_error": False})
    ]


def antigravity_account(arx_home: Path, name: str, refresh_token: str) -> Path:
    account = arx_home / "accounts" / "antigravity" / name
    store = account / ".gemini" / "antigravity-cli"
    store.mkdir(parents=True)
    token = {
        "access_token": "access",
        "token_type": "Bearer",
        "refresh_token": refresh_token,
        "expiry": "2026-11-20T09:28:08.035768327Z",
        "expires_in": 3599,
    }
    sign_in = {"token": token, "auth_method": "consumer", "id_token_email": "someone@example.com"}
    (store / "antigravity-oauth-token").write_text(json.dumps(sign_in))
    return account


def test_an_antigravity_credential_is_the_whole_sign_in_and_never_expires_here(
    arx_home: Path,
) -> None:
    account = antigravity_account(arx_home, "main", "the-refresh-token")

    login = antigravity_login(account)

    sent = json.loads(base64.b64decode(login.value))
    assert sent["token"]["refresh_token"] == "the-refresh-token"
    assert login.expires_at is None and not login.refreshable

    # The access token in the account expired long ago: agy refreshes it on the box.
    credential = account_credential(load_agent("antigravity"), "main", 12 * 3600)
    assert credential.value == login.value and credential.expires_at is None


def test_an_antigravity_sign_in_agy_cannot_refresh_asks_for_a_new_one(arx_home: Path) -> None:
    antigravity_account(arx_home, "old", "")

    with pytest.raises(CredentialError, match="agy can refresh"):
        account_credential(load_agent("antigravity"), "old", 600)


def test_an_antigravity_run_reads_into_the_event_model() -> None:
    events = parse_transcript((FIXTURES / "antigravity-run.jsonl").read_bytes(), "antigravity")
    kinds = {event.type for event in events}
    calls = [event for event in events if event.type == "tool_call"]
    results = {event.tool_use_id: event for event in events if event.type == "tool_result"}

    session = next(event for event in events if event.type == "session")
    assert session.data["agent"] == "Antigravity"
    assert session.data["model"] == "gemini-3.8-flash-low"
    assert {"text", "result", "progress"} <= kinds

    # The shell tool is Bash, its result the exit code and output without agy's timestamps.
    curl = calls[0]
    assert curl.is_bash and curl.data["input"]["command"].startswith("curl")
    assert results[curl.tool_use_id].text.startswith("exit: 127")
    assert results[curl.tool_use_id].is_error
    assert "public=1.0" in results[calls[3].tool_use_id].text
    assert "finish --note" in calls[-1].data["input"]["command"]

    # Words that arrive in pieces are drawn once, whole.
    texts = [event.text for event in events if event.type == "text"]
    assert any(text.startswith("### Summary") and "NO_SEARCH_TOOL" in text for text in texts)


def test_arx_logs_formats_an_antigravity_session() -> None:
    read = reader_for("antigravity")
    printed = [
        text
        for line in (FIXTURES / "antigravity-run.jsonl").read_text().splitlines()
        for text in format_line(line, width=80, read=read)
    ]

    assert printed[1] == "session    Antigravity model gemini-3.8-flash-low"
    assert printed[2].startswith("bash       curl -sS")
    assert printed[3].startswith("error      exit: 127")
    assert "end        success, 2 turns" in printed


def test_an_antigravity_tool_denied_or_stopped_is_a_failed_result() -> None:
    read = AntigravityEvents()
    tool_info = {"name": "run_command", "parameters": {"CommandLine": "ls /"}, "error": "denied"}
    step = {"step_index": 4, "state": "ERROR", "step_type": "tool", "tool_name": "run_command"}

    pairs = read({"event": "step_update", "step_update": {**step, "tool_info": tool_info}})

    assert [kind for kind, _ in pairs] == ["tool_call", "tool_result"]
    assert pairs[0][1]["name"] == "Bash" and pairs[0][1]["input"] == {"command": "ls /"}
    assert pairs[1][1]["is_error"] and pairs[1][1]["content"] == "denied"


def test_an_antigravity_response_that_reasoned_shows_it_withheld_then_its_words() -> None:
    read = AntigravityEvents()
    step = {"step_index": 3, "step_type": "agent_response"}
    usage = {"output_tokens": 9, "thinking_tokens": 40}

    active = {**step, "state": "ACTIVE", "text_delta": "o"}
    done = {**step, "state": "DONE", "text_delta": "k\n", "usage": usage}

    first = read({"event": "step_update", "step_update": active})
    last = read({"event": "step_update", "step_update": done})

    assert first == []
    assert last == [("withheld", {}), ("text", {"text": "ok\n"})]


def test_a_kimi_run_needs_only_a_proxy_token_and_reaches_its_modal_endpoint() -> None:
    agent = load_agent("kimi")
    token = {"MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"}

    assert agent.credential == "none" and set(agent.api_key_env) == token
    assert is_allowed("my-workspace--ep-a-server.us-west.modal.direct", list(agent.hosts))
    assert is_allowed("inference.us-west.modal.direct", list(agent.hosts))
    assert not is_allowed("api.moonshot.ai", list(agent.hosts))


def test_a_kimi_run_reads_into_the_event_model() -> None:
    events = parse_transcript((FIXTURES / "kimi-run.jsonl").read_bytes(), "kimi")
    kinds = {event.type for event in events}
    calls = [event for event in events if event.type == "tool_call"]
    results = {event.tool_use_id: event for event in events if event.type == "tool_result"}

    session = next(event for event in events if event.type == "session")
    assert session.data["agent"] == "Kimi Code"
    assert session.data["model"] == "moonshotai/Kimi-K3.1-Pro"
    assert {"prompt", "thinking", "text", "result"} <= kinds

    # A file tool's path is also its file_path; the shell is Bash, as Claude's is.
    read, shell = calls
    assert read.data["name"] == "Read" and read.data["input"]["file_path"] == "/work/notes.txt"
    assert results[read.tool_use_id].text == "1\tremember 42"
    assert shell.is_bash and shell.data["input"]["command"].startswith("echo 42")
    assert results[shell.tool_use_id].text == "42\n"

    # Each turn's model calls are added up into its result, in Claude's keys.
    ends = [event for event in events if event.type == "result"]
    assert [end.data["usage"]["input_tokens"] for end in ends] == [1476, 1476]
    assert [end.data["usage"]["cache_read_input_tokens"] for end in ends] == [1024, 1024]
    assert [end.data["usage"]["output_tokens"] for end in ends] == [52, 52]


def test_arx_logs_formats_a_kimi_session() -> None:
    read = reader_for("kimi")
    printed = [
        text
        for line in (FIXTURES / "kimi-run.jsonl").read_text().splitlines()
        for text in format_line(line, width=80, read=read)
    ]

    assert printed[1] == "session    Kimi Code model moonshotai/Kimi-K3.1-Pro"
    assert printed[2] == "thinking   I should look at the files first."
    assert printed[4] == "read       /work/notes.txt"
    assert "bash       echo 42 > /work/answer.txt && cat /work/answer.txt" in printed
    assert printed.count("end        completed, 1 turns") == 2


def test_a_kimi_turn_that_failed_ends_in_an_error_with_its_usage() -> None:
    read = KimiEvents()
    usage = {"inputOther": 900, "output": 30, "inputCacheRead": 100, "inputCacheCreation": 0}
    error = {"code": "provider.rate_limit", "message": "429 Too Many Requests"}

    read({"type": "usage.record", "usage": usage, "usageScope": "turn"})
    pairs = read({"type": "turn.ended", "turnId": 3, "reason": "failed", "error": error})

    assert [kind for kind, _ in pairs] == ["result"]
    result = pairs[0][1]
    assert result["is_error"] and result["subtype"] == "failed"
    assert result["result"] == "429 Too Many Requests"
    assert result["usage"]["input_tokens"] == 900 and result["usage"]["output_tokens"] == 30


def test_kimi_reasoning_kept_hidden_shows_as_withheld() -> None:
    read = KimiEvents()
    part = {"type": "think", "think": "", "hidden": True}
    event = {"type": "content.part", "part": part}

    pairs = read({"type": "context.append_loop_event", "event": event})

    assert pairs == [("withheld", {})]
