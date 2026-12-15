"""Talk with a run's agent after the run, about what it did: words only, no tools.

`arx pull` copies the run's directory, the agent's home with its sessions included. A chat copies
the agent's sessions (the paths its adapter lists under `sessions`) into a home of its own and
reopens the run's session there with the adapter's `chat` script, interactively, in a container on
this machine running the same build of the CLI the run did, every tool off. The run's own
transcript and sessions are never written to.

    runs/<run>/chats/<name>/home/    the chat's home: the copied sessions, then the chat's own

Opening a chat that exists continues it. It signs in like a run: Claude from
CLAUDE_CODE_OAUTH_TOKEN, every other agent from its arx account, or an API key from the shell.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from arx.agents import ORACLE, Agent, load_agent
from arx.agents.credentials import Credential, CredentialError, account_names, choose_credential
from arx.agents.local import container_command, container_name, run_container
from arx.settings import Settings

OPENING = (
    "Your run has ended; nothing you do now changes it. This is a conversation with the "
    "researcher who ran it, who wants to understand your experience of the task. Your tools are "
    "turned off, so answer in words, from what you remember. Say briefly that you are ready."
)

# A chat's sign-in must last this long.
CHAT_SECONDS = 4 * 3600

# Where the chat works when the run did not record where its agent did (runs from before arx
# recorded it); the Claude adapter files the copied session under it.
DEFAULT_WORKDIR = "/arx/chat"


@dataclass(frozen=True)
class Chat:
    agent: Agent
    home: Path
    workdir: str
    model: str | None
    credential: Credential | None
    new: bool


def prepare_chat(run: str, name: str, runs_dir: Path, settings: Settings) -> Chat:
    """The chat `name` with a pulled run's agent: created (sessions copied) when it is new."""
    run_dir = (runs_dir / run).resolve()
    record_path = run_dir / "run.json"
    if not record_path.is_file():
        raise LookupError(f"{run_dir} is not a pulled run; `arx pull {run}` first")
    record = json.loads(record_path.read_text())
    if record["agent_kind"] == ORACLE:
        raise ValueError(f"{run} ran the oracle; there is no agent to talk with")
    agent = load_agent(record["agent_kind"])
    if agent.script("chat") is None:
        raise ValueError(f"{agent.title} has no chat script")

    home = run_dir / "chats" / name / "home"
    new = not home.is_dir()
    if new:
        copy_sessions(agent, run_dir / "home", home)

    workdir_file = run_dir / "state" / "workdir"
    workdir = workdir_file.read_text().strip() if workdir_file.is_file() else DEFAULT_WORKDIR
    return Chat(
        agent=agent,
        home=home,
        workdir=workdir or DEFAULT_WORKDIR,
        model=record.get("model"),
        credential=chat_credential(agent),
        new=new,
    )


def copy_sessions(agent: Agent, run_home: Path, chat_home: Path) -> None:
    """The agent's sessions from the run's home into the chat's, nothing else of the run."""
    copied = 0
    chat_home.mkdir(parents=True)
    for relative in agent.sessions:
        source = run_home / relative
        target = chat_home / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, symlinks=True)
            copied += 1
        elif source.is_file() and relative not in agent.secrets:
            shutil.copy2(source, target)
            copied += 1
    if not copied:
        shutil.rmtree(chat_home.parent)
        raise LookupError(f"no {agent.title} session under {run_home}; was the run pulled?")
    remove_secrets(agent, chat_home)


def remove_secrets(agent: Agent, home: Path) -> None:
    """Delete the agent's secrets, files or folders, from a chat's home."""
    for relative in agent.secrets:
        path = home / relative
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def chat_credential(agent: Agent) -> Credential | None:
    """What the chat signs in with: for Claude CLAUDE_CODE_OAUTH_TOKEN when set; for the others
    their first account, or an API key from the shell when there is none."""
    environment = dict(os.environ)
    has_key = any(environment.get(name) for name in agent.api_key_env)
    names = account_names(agent)
    account = names[0] if names else None
    try:
        credential = choose_credential(agent, CHAT_SECONDS, account, environment)
    except CredentialError:
        if has_key:
            return None
        raise
    if credential is None and not has_key:
        raise CredentialError(f"no {agent.title} sign-in for the chat")
    return credential


def open_chat(chat: Chat) -> int:
    """Run the chat in this terminal until it ends; returns the CLI's exit code. The credential the
    adapter installed in the chat's home is removed afterwards, so a pulled run keeps none; that
    holds when arx is stopped or its terminal closes too."""
    try:
        return _run_chat(chat)
    finally:
        remove_secrets(chat.agent, chat.home)


def _run_chat(chat: Chat) -> int:
    """The chat's container. The sign-in reaches it as a read-only file mounted from a temporary
    folder that is gone once the chat ends, not on the docker command line; API keys from the
    shell go in as variables."""
    mode = ["new", OPENING] if chat.new else ["continue"]
    install = (
        "[ -s /arx/secrets/credential ] && /arx/bin/agent/credential < /arx/secrets/credential"
    )
    script = f'{install}; exec /arx/bin/agent/chat "$@"'
    environment = {"ARX_MODEL": chat.model or ""}
    api_keys = {name: os.environ[name] for name in chat.agent.api_key_env if os.environ.get(name)}
    environment.update(api_keys)

    with tempfile.TemporaryDirectory() as temporary:
        credential_file = Path(temporary) / "credential"
        credential_file.write_text(f"{chat.credential.value}\n" if chat.credential else "")
        credential_file.chmod(0o600)
        name = container_name(chat.agent, "chat")
        argv = container_command(
            chat.agent,
            ["bash", "-c", script, "chat", *mode],
            chat.home,
            name,
            workdir=chat.workdir,
            env=environment,
            mounts=((credential_file, "/arx/secrets/credential:ro"),),
            tty=True,
        )
        return run_container(argv, name).returncode
