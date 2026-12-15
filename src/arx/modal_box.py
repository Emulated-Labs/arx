"""A run's Modal sandbox as a Box: commands run in it through `modal_exec` as they run on an EC2 box
through ssh, so status, logs, the prompt and pull read a sandbox with the code that reads a box.

A sandbox holds one run. Its files are laid out as a box's are, under the same root:

    /arx                 the run directory (bin/, state/, logs/, home/, secrets/, run.json), where
                         the main container of an EC2 run has its mounts; /arx/tools (the agent's
                         CLI) and /arx/models (the task's models) are read-only volume mounts in it
    /srv/arx/runs/<run>  a link to /arx, so the paths a box's run has are the paths here too

While the run goes on, commands run in its sandbox. Once it has ended (the supervisor exits when
the run is over, and a sandbox can also end by its timeout or a fault), its files are in its exit
snapshot: commands then run in a reader sandbox started from that snapshot, a copy that nothing of
the run's still writes to.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

from arx.box import BOX_ROOT, Box

MODAL_BOX = "modal"
SANDBOX_RUN_DIR = "/arx"

# The volume mounts inside the run directory: never part of a copy of the run.
RUN_DIR_MOUNTS = ("tools", "models")

# Names a local copy of a run leaves out, as rsync does on a box.
UPLOAD_SKIPPED = ("__pycache__", ".DS_Store")


def run_dir_of(run: str) -> str:
    """Where a run's directory is in its sandbox, by the path a box would give it."""
    return f"{BOX_ROOT}/runs/{run}"


class ModalBox(Box):
    """A run's sandbox (`live`), or a reader sandbox of its exit snapshot."""

    def __init__(
        self,
        run: str,
        sandbox_id: str,
        live: bool,
        env: dict[str, str] | None = None,
        source: str = "sandbox",
    ) -> None:
        self.name = MODAL_BOX
        self.run_name = run
        self.sandbox_id = sandbox_id
        self.live = live
        self.root = BOX_ROOT

        # The environment its modal commands run in (settings.modal_env: the configured profile).
        self.env = env

        # What its files are: the run's own "sandbox", a reader of its exit "snapshot", or a
        # reader of its "mirror" (logs, state and transcripts only, read-only).
        self.source = source

    def command_argv(self, command: str, tty: bool = False) -> list[str]:
        if tty:
            return [sys.executable, "-m", "modal", "shell", self.sandbox_id, "--pty", "-c", command]
        return [sys.executable, "-m", "arx.modal_exec", self.sandbox_id, command]

    def stdin_argv(self, command: str) -> list[str]:
        """command_argv for a command that reads this process's stdin."""
        return [sys.executable, "-m", "arx.modal_exec", "--stdin", self.sandbox_id, command]

    def containers_command(self) -> str:
        """The run's main container is up while its sandbox is: a reader sandbox runs nothing."""
        return f"echo {shlex.quote(self.run_name + '-main')}" if self.live else "true"

    def run(
        self,
        command: str,
        check: bool = True,
        capture: bool = True,
        input_text: str | None = None,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        argv = self.command_argv(command) if input_text is None else self.stdin_argv(command)
        try:
            result = subprocess.run(
                argv,
                capture_output=capture,
                text=True,
                input=input_text if input_text is not None else "",
                timeout=timeout,
                env=self.env,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"in sandbox {self.sandbox_id}: `{command}` timed out after {timeout:g}s"
            ) from error
        if check and result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()[-2000:] if capture else ""
            raise RuntimeError(
                f"in sandbox {self.sandbox_id}: `{command}` exited {result.returncode}\n{detail}"
            )
        return result

    def upload(self, local: Path, remote: str) -> None:
        """A local directory's files into `remote`, root's (a box's upload is the box user's,
        and the supervisor makes what must be root's root's either way)."""
        command = (
            f"mkdir -p {shlex.quote(remote)} && tar -xzf - --no-same-owner -C {shlex.quote(remote)}"
        )
        process = subprocess.Popen(self.stdin_argv(command), stdin=subprocess.PIPE, env=self.env)
        with tarfile.open(fileobj=process.stdin, mode="w|gz") as archive:
            for path in sorted(local.iterdir()):
                archive.add(path, arcname=path.name, filter=skip_noise)
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"in sandbox {self.sandbox_id}: copying {local} to {remote} failed")

    def download(
        self,
        remote: str,
        local: Path,
        excludes: tuple[str, ...] = (),
        max_file_bytes: int | None = None,
    ) -> None:
        """`remote` to `local`, without what `excludes` names (rsync's patterns, as a box's
        download takes them), without the volume mounts of a run directory, and with
        `max_file_bytes` without any file larger than that. `remote` is read through a trailing
        slash, since a run's box path is a link to /arx."""
        local.mkdir(parents=True, exist_ok=True)
        command = download_command(remote, excludes, max_file_bytes)
        process = subprocess.Popen(self.command_argv(command), stdout=subprocess.PIPE, env=self.env)
        with tarfile.open(fileobj=process.stdout, mode="r|gz") as archive:
            archive.extractall(local, filter=keep_links)
        if process.wait() != 0:
            raise RuntimeError(f"in sandbox {self.sandbox_id}: copying {remote} here failed")


def keep_links(member: tarfile.TarInfo, path: str) -> tarfile.TarInfo | None:
    """tarfile's filter for a copy of a run, which keeps symlinks as they are, as rsync does on a
    box (a venv's python links to /usr/bin/python3, an adapter's tools to /arx/tools): a link is
    checked only for where it is put (the "tar" filter), anything else also for where it points
    and what it writes through (the "data" filter). A member that would land outside `path` is
    left out with a note, so one stray file never stops a pull."""
    try:
        if member.issym():
            return tarfile.tar_filter(member, path)
        return tarfile.data_filter(member, path)
    except tarfile.FilterError as error:
        print(f"note: {member.name} not copied: {error}", file=sys.stderr)
        return None


def download_command(
    remote: str,
    excludes: tuple[str, ...],
    max_file_bytes: int | None,
) -> str:
    """The tar that streams `remote` out of a sandbox (ModalBox.download)."""
    folder = shlex.quote(remote.rstrip("/") + "/")
    patterns = [*(f"/{mount}" for mount in RUN_DIR_MOUNTS), *excludes]
    flags = " ".join(f"--exclude={shlex.quote(tar_pattern(pattern))}" for pattern in patterns)
    if max_file_bytes is None:
        return f"tar -czf - {flags} -C {folder} ."
    large = "$(mktemp)"
    return (
        f"large={large} && cd {folder} && "
        f'find . -type f -size +{int(max_file_bytes)}c > "$large" && '
        f'tar -czf - {flags} --exclude-from="$large" .'
    )


def skip_noise(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
    return None if Path(member.name).name in UPLOAD_SKIPPED else member


def tar_pattern(pattern: str) -> str:
    """An rsync exclude as GNU tar takes it for an archive of `.`: one anchored at the top
    (a leading /) names its path from `./`; any other matches wherever it is, as in rsync."""
    if pattern.startswith("/"):
        return f"./{pattern.lstrip('/')}"
    return pattern
