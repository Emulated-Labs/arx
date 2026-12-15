"""A box is a machine with Docker that runs tasks: an EC2 instance or a Compute Engine VM over
ssh (clouds.py), or this machine.

Everything a run needs lives on the box under `root`, so a run keeps going when the laptop that
launched it goes away:

    <root>/tasks/<task>-<hash>/   the task, synced from the laptop
    <root>/runs/<run>/            one run: compose file, state, logs, agent home, judge records
    <root>/tools/                 the Claude Code binary mounted into every run
    <root>/models/                the model cache tasks share (see models.py)
"""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from pathlib import Path

from arx import clouds
from arx.instances import GCE, OVER, SSH_USER, BoxInfo
from arx.settings import Settings, home, ssh_dir

LOCAL_BOX = "local"
BOX_ROOT = "/srv/arx"

# Free space a download must leave on the box, for images and runs.
SPARE_BYTES = 10 * 1024**3


class Box:
    """Run commands and move files on a box. Subclasses say how commands reach it."""

    name: str
    root: str

    # The box's cloud and where it is there (an EC2 region, a Compute Engine zone); None for
    # this machine's own Docker.
    cloud: str | None = None
    region: str | None = None

    def command_argv(self, command: str, tty: bool = False) -> list[str]:
        raise NotImplementedError

    def rsync_shell(self) -> list[str]:
        """Extra rsync arguments that say how to reach the box."""
        return []

    def containers_command(self) -> str:
        """A shell command that prints the names of the containers up on the box."""
        return "docker ps --format '{{.Names}}'"

    def rsync_path(self, remote: str) -> str:
        return remote

    def run(
        self,
        command: str,
        check: bool = True,
        capture: bool = True,
        input_text: str | None = None,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run a shell command on the box. `timeout` bounds the whole call, for callers that
        must not wait long on a box that has gone quiet (the TUI); none by default."""
        try:
            result = subprocess.run(
                self.command_argv(command),
                capture_output=capture,
                text=True,
                input=input_text,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"on {self.name}: `{command}` timed out after {timeout:g}s"
            ) from error
        if check and result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()[-2000:] if capture else ""
            raise RuntimeError(f"on {self.name}: `{command}` exited {result.returncode}\n{detail}")
        return result

    def write_file(self, remote: str, text: str, mode: str = "644") -> None:
        quoted = shlex.quote(remote)
        self.run(
            f"mkdir -p $(dirname {quoted}) && cat > {quoted} && chmod {mode} {quoted}",
            input_text=text,
        )

    def read_file(self, remote: str) -> str | None:
        result = self.run(f"cat {shlex.quote(remote)}", check=False)
        return result.stdout if result.returncode == 0 else None

    def upload(self, local: Path, remote: str) -> None:
        """Mirror a local directory onto the box (deleting what the local side no longer has)."""
        self.run(f"mkdir -p {shlex.quote(remote)}")
        subprocess.run(
            [
                "rsync",
                "-a",
                "--delete",
                "--exclude=__pycache__",
                "--exclude=.DS_Store",
                *self.rsync_shell(),
                f"{local}/",
                f"{self.rsync_path(remote)}/",
            ],
            check=True,
        )

    def download(
        self,
        remote: str,
        local: Path,
        excludes: tuple[str, ...] = (),
        max_file_bytes: int | None = None,
    ) -> None:
        """Copy `remote` here, without what `excludes` names and, with `max_file_bytes`, without
        any file larger than that."""
        local.mkdir(parents=True, exist_ok=True)
        exclude_flags = [f"--exclude={pattern}" for pattern in excludes]
        if max_file_bytes is not None:
            exclude_flags.append(f"--max-size={max_file_bytes}")
        subprocess.run(
            [
                "rsync",
                "-a",
                *exclude_flags,
                *self.rsync_shell(),
                f"{self.rsync_path(remote)}/",
                f"{local}/",
            ],
            check=True,
        )


class SshBox(Box):
    def __init__(
        self,
        name: str,
        instance_id: str,
        host: str,
        key: Path,
        connect_timeout: int = 15,
        region: str | None = None,
        cloud: str | None = None,
    ) -> None:
        self.name = name
        self.instance_id = instance_id
        self.host = host
        self.key = key
        self.region = region
        self.cloud = cloud
        self.root = BOX_ROOT
        self.connect_timeout = connect_timeout

    def ssh_options(self) -> list[str]:
        known_hosts = ssh_dir() / f"known_hosts-{self.instance_id}"
        return [
            "-i",
            str(self.key),
            # Only the box's key: a laptop's ssh-agent can hold more keys than the server's
            # MaxAuthTries lets it offer before this one.
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"UserKnownHostsFile={known_hosts}",
            "-o",
            "ControlMaster=auto",
            "-o",
            f"ControlPath={ssh_dir()}/control-%C",
            "-o",
            "ControlPersist=10m",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            f"ConnectTimeout={self.connect_timeout}",
            "-o",
            "LogLevel=ERROR",
        ]

    def command_argv(self, command: str, tty: bool = False) -> list[str]:
        tty_flag = ["-t"] if tty else []
        return ["ssh", *tty_flag, *self.ssh_options(), f"{SSH_USER}@{self.host}", command]

    def rsync_shell(self) -> list[str]:
        return ["-e", shlex.join(["ssh", *self.ssh_options()])]

    def rsync_path(self, remote: str) -> str:
        return f"{SSH_USER}@{self.host}:{remote}"

    def close_connection(self) -> None:
        """Drop the shared ssh connection, so the next command logs in fresh (new groups apply)."""
        subprocess.run(
            ["ssh", *self.ssh_options(), "-O", "exit", f"{SSH_USER}@{self.host}"],
            capture_output=True,
        )


class LocalBox(Box):
    """This machine's own Docker. No GPUs on a laptop, but the whole path can be tried here."""

    def __init__(self) -> None:
        self.name = LOCAL_BOX
        self.root = str(home() / "local-box")

    def command_argv(self, command: str, tty: bool = False) -> list[str]:
        return ["bash", "-c", command]


def ssh_box(info: BoxInfo, connect_timeout: int = 15) -> SshBox:
    """A running box as its cloud lists it, to be reached over ssh with the key it was launched
    with. `clouds.allow_this_machine` opens the way."""
    return SshBox(
        info.name,
        info.instance_id,
        info.public_ip,
        clouds.key_path(info),
        connect_timeout,
        region=info.region,
        cloud=info.cloud,
    )


def connect_box_info(settings: Settings, info: BoxInfo) -> Box:
    """Open ssh access to an already-listed box, checking that it is running with an address."""
    if info.state != "running" or not info.public_ip:
        raise RuntimeError(
            f"box {info.name} is {info.state}; start it with `arx box start {info.name}`"
        )
    clouds.allow_this_machine(settings, info)
    return ssh_box(info)


def connect_box(settings: Settings, name: str) -> Box:
    """The box called `name`: this machine's own Docker for `local`, else the running box of
    that name, found in whichever cloud and place it is, with this machine's address let through
    its firewall."""
    if name == LOCAL_BOX:
        return LocalBox()
    return connect_box_info(settings, clouds.find_box(settings, name))


def wait_for_ssh(box: Box, timeout_sec: int = 600) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if box.run("true", check=False).returncode == 0:
            return
        time.sleep(5)
    raise TimeoutError(f"box {box.name} did not accept ssh within {timeout_sec}s")


def prepare_box(box: Box, space_needed_bytes: int = 0) -> None:
    """Directories, and Docker with Compose that the ssh user can drive. Safe to repeat.
    `space_needed_bytes` is what is about to be downloaded (a task's models): the box must have it
    free, with room to spare, or this stops before any download starts."""
    root = shlex.quote(box.root)
    user_prefix = "" if isinstance(box, LocalBox) else "sudo "
    directories = " ".join(f"{root}/{name}" for name in ("tasks", "runs", "tools", "models"))
    box.run(
        f"{user_prefix}mkdir -p {directories} && "
        f"{user_prefix}chown $(id -u):$(id -g) {root} {directories}"
    )
    if space_needed_bytes:
        check_free_space(box, space_needed_bytes)
    if isinstance(box, LocalBox):
        box.run("docker info > /dev/null && docker compose version > /dev/null")
        return

    if box.run("docker info", check=False).returncode != 0:
        box.run("sudo usermod -aG docker $(id -un)")
        box.close_connection()
    if box.run("docker compose version", check=False).returncode != 0:
        box.run("sudo apt-get update -qq && sudo apt-get install -y -qq docker-compose-plugin")
    box.run("docker info > /dev/null && docker compose version > /dev/null")


def free_bytes(box: Box) -> int:
    """Free space on the file system that holds the box's root."""
    fields = box.run(f"df -Pk {shlex.quote(box.root)} | tail -n 1").stdout.split()
    return int(fields[3]) * 1024


def check_free_space(box: Box, needed_bytes: int) -> None:
    free = free_bytes(box)
    if free >= needed_bytes + SPARE_BYTES:
        return
    resize = (
        f"on Compute Engine: gcloud compute disks resize arx-{box.name} --size <GB> "
        f"--zone {box.region}"
        if box.cloud == GCE
        else "on EC2: aws ec2 modify-volume --size <GB>"
    )
    raise RuntimeError(
        f"box {box.name} has {free / 1e9:.1f} GB free under {box.root}, and this task needs "
        f"{needed_bytes / 1e9:.1f} GB more for its models, "
        f"plus {SPARE_BYTES / 1e9:.0f} GB to spare. "
        f"Run on a new box, which is launched with room for the task's models, or grow this "
        f"one's root volume ({resize}, then on the box "
        f"`sudo growpart /dev/nvme0n1 1 && sudo resize2fs /dev/nvme0n1p1`)."
    )


def gpu_count(box: Box) -> int:
    result = box.run("nvidia-smi -L 2>/dev/null | wc -l", check=False)
    return int(result.stdout.strip() or 0)


def read_runs(box: Box, timeout: float | None = None) -> list[dict]:
    """Every run on the box: its record, its state files, and whether its agent container is up."""
    root = shlex.quote(box.root)
    script = f"""
for dir in {root}/runs/*/; do
  [ -f "$dir/run.json" ] || continue
  status=$(cat "$dir/state/status" 2>/dev/null || echo starting)
  used=$(cat "$dir/state/used_seconds" 2>/dev/null || echo 0)
  record=$(cat "$dir/run.json")
  printf '{{"record": %s, "status": "%s", "used_seconds": %s}}\\n' "$record" "$status" "$used"
done
echo "CONTAINERS $({box.containers_command()} | tr '\\n' ' ')"
"""
    output = box.run(script, timeout=timeout).stdout
    running_containers: set[str] = set()
    runs = []
    for line in output.splitlines():
        if line.startswith("CONTAINERS"):
            running_containers = set(line.split()[1:])
        elif line.strip():
            runs.append(json.loads(line))
    for run in runs:
        run["container_up"] = f"{run['record']['run']}-main" in running_containers
    return runs


def gpus_in_use(runs: list[dict]) -> set[int]:
    """GPUs held by runs that are not over. A paused run keeps its GPUs so it can resume."""
    in_use: set[int] = set()
    for run in runs:
        if run["status"] in OVER:
            continue
        in_use.update(run["record"].get("agent_gpus", []))
        in_use.update(run["record"].get("judge_gpus", []))
    return in_use
