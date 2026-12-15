"""`arx chat`: a chat copies only the pulled run's sessions into a home of its own, works where the
run's agent worked, signs in like a run, and reopens the session in a container through the
adapter's `chat` script with the tools off; opening it again continues it, and the run's own files
are never written to."""

import base64
import json
import time
from pathlib import Path

import pytest

from arx.agents import load_agent
from arx.chat import DEFAULT_WORKDIR, OPENING, prepare_chat
from arx.settings import Settings

SESSION = "0ac7a2fd-6841-45f8-b62a-9b188fdc8638"


def pulled_run(runs_dir: Path, agent_kind: str, workdir: str | None = "/app") -> Path:
    run_dir = runs_dir / "r1"
    (run_dir / "home").mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"run": "r1", "agent_kind": agent_kind}))
    if workdir:
        (run_dir / "state").mkdir()
        (run_dir / "state" / "workdir").write_text(f"{workdir}\n")
    return run_dir


@pytest.fixture
def runs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ARX_HOME", str(tmp_path / "arx-home"))
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "test-token")
    return tmp_path / "runs"


def claude_run(runs_dir: Path, workdir: str | None = "/app") -> Path:
    run_dir = pulled_run(runs_dir, "claude-code", workdir)
    sessions = run_dir / "home" / ".claude" / "projects" / "-app"
    sessions.mkdir(parents=True)
    (sessions / f"{SESSION}.jsonl").write_text('{"type":"user"}\n')
    (run_dir / "home" / "work-the-agent-left.txt").write_text("not a session\n")
    return run_dir


def test_a_new_chat_copies_only_the_sessions(runs_dir: Path) -> None:
    run_dir = claude_run(runs_dir)
    original = run_dir / "home" / ".claude" / "projects" / "-app" / f"{SESSION}.jsonl"

    chat = prepare_chat("r1", "q1", runs_dir, Settings())

    copy = chat.home / ".claude" / "projects" / "-app" / f"{SESSION}.jsonl"
    assert chat.new and copy.read_text() == original.read_text()
    assert not (chat.home / "work-the-agent-left.txt").exists()
    assert chat.home == run_dir / "chats" / "q1" / "home"
    assert chat.workdir == "/app"
    assert chat.credential is not None and chat.credential.value == "test-token"


def test_opening_a_chat_again_continues_it(runs_dir: Path) -> None:
    claude_run(runs_dir)
    prepare_chat("r1", "q1", runs_dir, Settings())

    again = prepare_chat("r1", "q1", runs_dir, Settings())

    assert not again.new


def test_a_run_from_before_arx_recorded_the_workdir_chats_in_a_folder_of_its_own(
    runs_dir: Path,
) -> None:
    claude_run(runs_dir, workdir=None)

    chat = prepare_chat("r1", "q1", runs_dir, Settings())

    assert chat.workdir == DEFAULT_WORKDIR


def test_a_codex_chat_signs_in_with_an_account(runs_dir: Path, tmp_path: Path) -> None:
    run_dir = pulled_run(runs_dir, "codex")
    (run_dir / "home" / ".codex" / "sessions").mkdir(parents=True)
    claims = base64.urlsafe_b64encode(json.dumps({"exp": time.time() + 86400}).encode()).decode()
    account = tmp_path / "arx-home" / "accounts" / "codex" / "main" / ".codex"
    account.mkdir(parents=True)
    tokens = {"access_token": f"x.{claims}.y", "refresh_token": "", "account_id": "a"}
    (account / "auth.json").write_text(json.dumps({"auth_mode": "chatgpt", "tokens": tokens}))

    chat = prepare_chat("r1", "q1", runs_dir, Settings())

    assert (chat.home / ".codex" / "sessions").is_dir()
    assert chat.credential is not None and chat.credential.label == "main"
    sent = json.loads(base64.b64decode(chat.credential.value))
    assert sent["tokens"]["refresh_token"] == ""


def test_the_chat_runs_the_adapter_in_a_container(
    runs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claude_run(runs_dir)
    chat = prepare_chat("r1", "q1", runs_dir, Settings())
    calls: list[list[str]] = []
    monkeypatch.setattr("arx.agents.local.local_tools", lambda agent: Path("/tools"))
    monkeypatch.setattr(
        "arx.agents.local.subprocess.run",
        lambda argv, **options: calls.append(argv) or type("Done", (), {"returncode": 0})(),
    )
    from arx.chat import open_chat

    returncode = open_chat(chat)

    assert returncode == 0
    argv, removal = calls
    assert argv[:2] == ["docker", "run"]
    assert f"{chat.home}:/arx/home" in argv and "/app" == argv[argv.index("-w") + 1]
    assert f"{load_agent('claude-code').directory}:/arx/bin/agent:ro" in argv
    assert argv[-3:] == ["chat", "new", OPENING]

    # The container is removed afterwards, which a closed terminal would otherwise leave running.
    assert removal == ["docker", "rm", "-f", argv[argv.index("--name") + 1]]


def test_a_run_that_was_not_pulled_says_so(runs_dir: Path) -> None:
    with pytest.raises(LookupError, match="arx pull r2"):
        prepare_chat("r2", "q1", runs_dir, Settings())


def test_an_oracle_run_has_no_agent_to_talk_with(runs_dir: Path) -> None:
    pulled_run(runs_dir, "oracle")

    with pytest.raises(ValueError, match="oracle"):
        prepare_chat("r1", "q1", runs_dir, Settings())


@pytest.mark.parametrize("outcome", ["ends", "fails"])
def test_a_chat_leaves_no_credential_in_the_pulled_run(
    runs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    claude_run(runs_dir)
    chat = prepare_chat("r1", "q1", runs_dir, Settings())
    token = chat.home / ".arx" / "claude-token"
    monkeypatch.setattr("arx.agents.local.local_tools", lambda agent: Path("/tools"))

    def run(argv: list[str], **options: object) -> object:
        if argv[:2] == ["docker", "run"]:
            # What the adapter's `credential` script does in the container.
            token.parent.mkdir(parents=True, exist_ok=True)
            token.write_text("test-token\n")
            if outcome == "fails":
                raise KeyboardInterrupt
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr("arx.agents.local.subprocess.run", run)
    from arx.chat import open_chat

    if outcome == "fails":
        with pytest.raises(KeyboardInterrupt):
            open_chat(chat)
    else:
        open_chat(chat)

    assert not token.exists()


def test_a_grok_chat_takes_the_run_session_but_not_its_tokens(
    runs_dir: Path,
    tmp_path: Path,
) -> None:
    run_dir = pulled_run(runs_dir, "grok")
    home = run_dir / "home"
    (home / ".grok" / "sessions" / "%2Fapp" / SESSION).mkdir(parents=True)
    (home / ".grok" / "auth.json").write_text("{}")
    (home / ".arx").mkdir()
    (home / ".arx" / "grok-session").write_text(f"{SESSION}\n")
    (home / ".arx" / "grok-sign-in").write_text("digest\n")
    account = tmp_path / "arx-home" / "accounts" / "grok" / "main" / ".grok"
    account.mkdir(parents=True)
    expires = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 30 * 3600))
    entry = {"key": "access", "refresh_token": "refresh", "expires_at": expires}
    (account / "auth.json").write_text(json.dumps({"https://auth.x.ai::client": entry}))

    chat = prepare_chat("r1", "q1", runs_dir, Settings())

    assert (chat.home / ".arx" / "grok-session").read_text().strip() == SESSION
    assert (chat.home / ".grok" / "sessions" / "%2Fapp" / SESSION).is_dir()
    assert not (chat.home / ".arx" / "grok-sign-in").exists()
    assert not (chat.home / ".grok" / "auth.json").exists()


def test_an_antigravity_chat_takes_the_run_conversation_but_not_its_sign_in(
    runs_dir: Path,
    tmp_path: Path,
) -> None:
    run_dir = pulled_run(runs_dir, "antigravity")
    home = run_dir / "home"
    store = home / ".gemini" / "antigravity-cli"
    (store / "conversations").mkdir(parents=True)
    (store / "conversations" / f"{SESSION}.db").write_bytes(b"")
    (store / "antigravity-oauth-token").write_text("{}")
    (store / "log").mkdir()
    (store / "log" / "cli.log").write_text("signed in as someone@example.com\n")
    (home / ".arx").mkdir()
    (home / ".arx" / "agy-session").write_text(f"{SESSION}\n")
    account = tmp_path / "arx-home" / "accounts" / "antigravity" / "main"
    (account / ".gemini" / "antigravity-cli").mkdir(parents=True)
    sign_in = {"token": {"access_token": "access", "refresh_token": "refresh"}}
    (account / ".gemini" / "antigravity-cli" / "antigravity-oauth-token").write_text(
        json.dumps(sign_in)
    )

    chat = prepare_chat("r1", "q1", runs_dir, Settings())

    chat_store = chat.home / ".gemini" / "antigravity-cli"
    assert (chat.home / ".arx" / "agy-session").read_text().strip() == SESSION
    assert (chat_store / "conversations" / f"{SESSION}.db").is_file()
    assert not (chat_store / "antigravity-oauth-token").exists()
    assert not (chat_store / "log").exists()
    assert chat.credential is not None and chat.credential.label == "main"


def test_a_kimi_chat_takes_the_run_session_and_signs_in_with_the_key_from_the_shell(
    runs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", "wk-the-id")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", "ws-the-secret")
    run_dir = pulled_run(runs_dir, "kimi")
    home = run_dir / "home"
    session = home / ".kimi-code" / "sessions" / "wd_app_0123456789ab" / f"session_{SESSION}"
    (session / "agents" / "main").mkdir(parents=True)
    (session / "agents" / "main" / "wire.jsonl").write_text('{"type":"metadata"}\n')
    (home / ".kimi-code" / "config.toml").write_text('default_model = "kimi"\n')
    (home / ".arx").mkdir()
    (home / ".arx" / "kimi-session").write_text(f"session_{SESSION}\n")

    chat = prepare_chat("r1", "q1", runs_dir, Settings())

    copied = chat.home / ".kimi-code" / "sessions" / "wd_app_0123456789ab" / f"session_{SESSION}"
    assert (copied / "agents" / "main" / "wire.jsonl").is_file()
    assert (chat.home / ".kimi-code" / "config.toml").is_file()
    assert (chat.home / ".arx" / "kimi-session").read_text().strip() == f"session_{SESSION}"
    assert chat.credential is None
