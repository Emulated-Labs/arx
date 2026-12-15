"""Agents: the coding-agent CLIs arx runs, each described by an adapter folder.

arx knows an agent only through its adapter: a manifest and a few shell scripts. The scripts are
the one place a CLI's flags appear; everything else in arx (the supervisor, the judge, the clock,
the tools the agent is given) is the same for every agent.

    agent.toml   what arx reads on this machine: title, hosts, transcript format, credential
                 source, where sessions live, which files hold the credential, extra environment,
                 and which --env-file variable may point the CLI at another endpoint (base_url_env)
    install      in a throwaway container with network (`/out` mounted): put the CLI, and anything
                 it needs that a task image may lack, into /out; write its version to /out/VERSION
    credential   as the agent, before each session: take the run's credential (one line) on
                 stdin and put it where the CLI reads it
    session      as the agent: `session start` (the instruction on stdin) or `session continue`
                 (the resume message on stdin); the CLI's transcript on stdout. `continue` exits
                 NO_SESSION_EXIT when the run has no session to continue
    login        on this machine, in a container: the vendor's own sign-in, into an account folder
    refresh      on this machine, in a container: refresh the account's sign-in now
    chat         on this machine, in a container: reopen the run's session interactively with
                 every tool off (`chat new "<opening>"` the first time, `chat continue` after)

Scripts run with HOME set to the agent's home, ARX_TOOLS to where `install` put the CLI, and
ARX_MODEL and ARX_NETWORK_MODE from the run. Adapters ship with arx (this folder); more can be
added in ~/.config/arx/agents/<name>/, in the same shape, without changing arx.
"""

from __future__ import annotations

import hashlib
import tomllib
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from arx.settings import home

BUILTIN_DIR = Path(__file__).parent

# The exit code of `session continue` when there is no session to continue: the supervisor then
# starts a new session from the instruction. Unusual on purpose, so no CLI's own code collides.
NO_SESSION_EXIT = 79

# The agent kind that runs the task's solution/solve.sh instead of a CLI.
ORACLE = "oracle"
REQUIRED_SCRIPTS = ("install", "session")
CREDENTIAL_SOURCES = ("antigravity", "claude", "codex", "grok", "muse", "none")


@dataclass(frozen=True)
class Agent:
    name: str
    directory: Path
    title: str
    hosts: tuple[str, ...]
    transcript: str
    credential: str
    sessions: tuple[str, ...]
    api_key_env: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)

    # Variables of --env-file that may point the CLI at another API endpoint (Claude Code's
    # ANTHROPIC_BASE_URL): the host of each one set joins `hosts` in the run's allowlist.
    base_url_env: tuple[str, ...] = ()

    # Paths (files or folders) under the agent's home where `credential` puts what it is given,
    # and anything else of the agent's that names the account: never copied off the box by
    # `arx pull`, nor into a chat.
    secrets: tuple[str, ...] = ()

    def model_hosts(self, agent_env: Mapping[str, str]) -> tuple[str, ...]:
        """The hosts the agent's CLI talks to in a run given `agent_env` (the run's --env-file):
        `hosts`, then the host of each base_url_env variable it sets. A value that is not an
        https URL with a host stops the run here rather than leaving the CLI unable to connect."""
        extra = []
        for name in self.base_url_env:
            value = agent_env.get(name)
            if not value:
                continue
            url = urllib.parse.urlparse(value)
            if url.scheme != "https" or not url.hostname:
                raise ValueError(f"{name} must be an https URL with a host, not {value!r}")
            extra.append(url.hostname)
        return tuple(dict.fromkeys((*self.hosts, *extra)))

    def script(self, name: str) -> Path | None:
        """The adapter's script `name`, or None when the adapter does not provide it."""
        path = self.directory / name
        return path if path.is_file() else None

    @property
    def install_hash(self) -> str:
        """Changes when the install script changes, so the CLI is installed again then."""
        return hashlib.sha256((self.directory / "install").read_bytes()).hexdigest()[:12]

    @property
    def tools_name(self) -> str:
        """The folder name of this agent's installed CLI on a box (and on this machine)."""
        return f"{self.name}-{self.install_hash}"


def transcript_format(agent_kind: str) -> str:
    """The transcript reader for runs of `agent_kind` (arx.agents.transcripts): the oracle's
    output and agents arx no longer knows are shown line by line."""
    if agent_kind == ORACLE:
        return "raw"
    try:
        return load_agent(agent_kind).transcript
    except ValueError:
        return "raw"


def agent_dirs() -> list[Path]:
    """Where adapters are looked up: your own (~/.config/arx/agents) first, then arx's."""
    return [home() / "agents", BUILTIN_DIR]


def agent_names() -> list[str]:
    names: set[str] = set()
    for directory in agent_dirs():
        if directory.is_dir():
            names.update(path.parent.name for path in directory.glob("*/agent.toml"))
    return sorted(names)


def load_agent(name: str) -> Agent:
    """The adapter `name`; one of your own shadows arx's of the same name."""
    for directory in agent_dirs():
        manifest = directory / name / "agent.toml"
        if manifest.is_file():
            return _agent(manifest)
    known = ", ".join([*agent_names(), ORACLE])
    raise ValueError(f"no agent {name!r}; known agents: {known}")


def _agent(manifest: Path) -> Agent:
    """The adapter whose agent.toml is `manifest`, checked up front so a broken adapter fails
    when it is loaded rather than partway into a run."""
    directory = manifest.parent
    values = tomllib.loads(manifest.read_text())

    for script in REQUIRED_SCRIPTS:
        if not (directory / script).is_file():
            raise ValueError(f"agent {directory.name} has no {script} script")
    credential = values.get("credential", "none")
    if credential not in CREDENTIAL_SOURCES:
        raise ValueError(f"agent {directory.name}: credential must be one of {CREDENTIAL_SOURCES}")

    return Agent(
        name=directory.name,
        directory=directory,
        title=str(values.get("title", directory.name)),
        hosts=tuple(values.get("hosts", ())),
        transcript=str(values.get("transcript", "raw")),
        credential=credential,
        sessions=tuple(values.get("sessions", ())),
        api_key_env=tuple(values.get("api_key_env", ())),
        env={key: str(value) for key, value in values.get("env", {}).items()},
        base_url_env=tuple(values.get("base_url_env", ())),
        secrets=tuple(values.get("secrets", ())),
    )
