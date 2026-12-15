"""Running an adapter's scripts on this machine, in a container: login, refresh and chat.

The CLI is the same Linux build a run uses, installed into arx's local box by
images.install_agent. So a session written on a box is reopened here by the version that wrote it,
and a sign-in lands in an account folder of arx's, never in this machine's own keychain or the
CLI's usual home. Each container is named and removed when arx is done with it, even when arx is
stopped or its terminal closes first: the docker client going away leaves its container running.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from arx.agents import Agent
from arx.box import LocalBox, prepare_box
from arx.images import install_agent

# CA certificates and python3, which login, refresh and chat scripts may use.
LOCAL_IMAGE = "python:3.12-slim"
CONTAINER_HOME = "/arx/home"


def local_tools(agent: Agent) -> Path:
    """The agent's CLI installed on this machine (once per version of its install script)."""
    box = LocalBox()
    prepare_box(box)
    return Path(install_agent(box, agent))


def container_name(agent: Agent, purpose: str) -> str:
    return f"arx-{purpose}-{agent.name}-{uuid.uuid4().hex[:8]}"


def container_command(
    agent: Agent,
    command: list[str],
    home: Path,
    name: str,
    workdir: str = CONTAINER_HOME,
    env: dict[str, str] | None = None,
    mounts: tuple[tuple[Path, str], ...] = (),
    tty: bool = False,
) -> list[str]:
    """`docker run` for `command` with the agent's CLI at /arx/tools, its adapter at
    /arx/bin/agent and `home` as HOME, as this machine's user so what it writes stays ours."""
    argv = ["docker", "run", "--rm", "--name", name, "-i"]
    if tty and sys.stdin.isatty():
        argv.append("-t")
    argv += [
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{home}:{CONTAINER_HOME}",
        "-v",
        f"{local_tools(agent)}:/arx/tools:ro",
        "-v",
        f"{agent.directory}:/arx/bin/agent:ro",
        "-w",
        workdir,
    ]
    environment = {**agent.env, **(env or {}), "HOME": CONTAINER_HOME, "ARX_TOOLS": "/arx/tools"}
    for key, value in environment.items():
        argv += ["-e", f"{key}={value}"]
    for source, target in mounts:
        argv += ["-v", f"{source}:{target}"]
    return [*argv, LOCAL_IMAGE, *command]


def run_script(
    agent: Agent,
    script: str,
    home: Path,
    args: tuple[str, ...] = (),
    tty: bool = False,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run the adapter's `script` here; stdin, stdout and stderr are this terminal's unless
    `capture`."""
    if agent.script(script) is None:
        raise ValueError(f"{agent.title} has no {script} script")
    home.mkdir(parents=True, exist_ok=True)
    command = ["bash", f"/arx/bin/agent/{script}", *args]
    name = container_name(agent, script)
    argv = container_command(agent, command, home, name, tty=tty)
    return run_container(argv, name, capture=capture)


def run_container(
    argv: list[str],
    name: str,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run the container `name` (from container_command) to its end, then make sure it is gone."""
    try:
        with stopped_by_signals():
            return subprocess.run(argv, capture_output=capture, text=True, check=False)
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)


@contextmanager
def stopped_by_signals() -> Iterator[None]:
    """Inside, SIGTERM and SIGHUP (arx stopped, its terminal closed) end arx the way an exception
    does, so the cleanup around it runs."""

    def stop(number: int, frame: object) -> None:
        raise SystemExit(128 + number)

    previous = {number: signal.signal(number, stop) for number in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
