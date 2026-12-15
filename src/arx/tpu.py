"""TPU chips for a run's container: what its box has, and what the container is given.

A task asks for a TPU slice in [environment.tpu] (task.Tpu), and its box is the Compute Engine
machine that is that slice (instances.py, gce.py). The chips have no kernel driver and no
container runtime of their own, as NVIDIA's GPUs have: Google's image binds each chip to vfio-pci,
and libtpu, installed by the task's TPU framework (such as `jax[tpu]`, `torch_tpu`, or
`torch_xla[tpu]`), drives them from user space through their VFIO device nodes. Google's own
runtime container gets all of this by running privileged on the host's network; a run's container
is neither, so it is given each thing libtpu needs by name (measured on ct6e-standard-1t, 4t and
8t machines, 2026-12-03):

    devices    /dev/vfio/vfio and one node for each chip
    memlock    no limit: libtpu pins the memory it shares with the chips
    files      OPEN_FILES open at once, as Google's image allows a user of the host. libtpu
               holds many descriptors for each chip: under Docker's 1024 it starts on four
               chips and aborts on eight ("eventfd() returned -1: Too many open files")
    settings   the slice's shape, in TPU_* variables. libtpu otherwise asks the VM's metadata
               server, which a run's network does not reach, and waits on it without end
    metrics    the ports libtpu serves its runtime metrics on, as the VM's metadata names them
               (TPU_RUNTIME_METRICS_PORTS). Without them it opens none, and `tpu-info` and
               libtpu's own duty_cycle_pct read as if no framework held the chips (one chip)
    memory     MEMORY_POLICY_CAPABILITY: libtpu asks the kernel to keep the buffers it shares
               with the chips near them (mbind), and Docker's system-call filter refuses
               that to a container without the capability. libtpu goes on when refused, so
               the chips work either way (one chip, which has one NUMA node: what the refusal
               costs on a machine with more is not measured)
    vBar       where the host's vBar agent is, in VBAR_CONTROL_SERVICE_URL. The agent is a
               service Google's image runs on the host, and libtpu's client looks for it at
               port 8353 of its own localhost. A container has its own network, so the client
               finds nothing there and libtpu gives up after about a minute. The agent also
               listens on a Unix socket, VBAR_SOCKET, and that is how `main` reaches it, as a
               GKE TPU pod does: the socket's directory is mounted in (compose.py), read-only,
               so a run needs no network for it, with or without a route out. The directory and
               not the socket, since the agent makes a new socket each time it starts. Google's
               image leaves the socket to root alone, and an agent is not root, so the box's
               setup has the vBar agent make it open to every user (gce.STARTUP_SCRIPT); the
               mount decides which containers can see it at all. A v6e slice on one machine
               also computes with the client turned off (ENABLE_TPUNETD_CLIENT=false), but
               libtpu's own metrics then read empty (tensorcore_util), and later generations
               are said not to start without the agent

One chip serves one process at a time, and arx does not split a slice: a TPU run gets every chip
of its box, so a TPU box holds one run that is not over.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from arx.box import Box
from arx.instances import GCE, OVER
from arx.task import Tpu

# The device node every VFIO user opens, next to the one of each chip.
VFIO_CONTAINER = "/dev/vfio/vfio"

# How many files a process that drives the chips may hold open (the module's words on files).
OPEN_FILES = 100_000

# What lets a container set where its memory lives (the module's words on memory). It also lets
# root in the container raise its processes' priority, as far as real-time, which a CPU limit does
# not hold back; an agent that is not root gains only the memory calls, and a TPU box holds one run.
MEMORY_POLICY_CAPABILITY = "SYS_NICE"

# The host's vBar agent: the directory it keeps its Unix socket in, and the socket (the module's
# words on vBar).
VBAR_SOCKET_DIR = "/run/tpu-plugin"
VBAR_SOCKET = f"{VBAR_SOCKET_DIR}/vbar.sock"

# Where a Compute Engine VM reads its own metadata; `tpu-env` is the slice as Google describes it
# to libtpu, in lines of KEY: 'value'.
TPU_ENV_URL = "http://169.254.169.254/computeMetadata/v1/instance/attributes/tpu-env"

# Prints the box's VFIO device nodes, then the VM's tpu-env when it has any node, then the vBar
# socket's permissions (nothing when there is no socket). The metadata server is only asked on a
# box with chips, and never waited on for long: a box that is not a Compute Engine VM has none to
# answer.
PROBE = f"""
nodes=$(find /dev/vfio -maxdepth 1 -type c 2>/dev/null | sort)
echo "$nodes"
echo TPU-ENV
[ -z "$nodes" ] || curl -sf --connect-timeout 5 -m 10 -H 'Metadata-Flavor: Google' {TPU_ENV_URL}
echo
echo VBAR-SOCKET
stat -c %A {VBAR_SOCKET} 2>/dev/null
"""


@dataclass(frozen=True)
class BoxTpu:
    """The TPU slice of a box, as the box itself reports it."""

    # Google's name for the slice: the chip generation and how many chips, as in "v6e-4".
    accelerator_type: str

    # The device nodes a container needs to drive the chips: VFIO_CONTAINER and one per chip.
    devices: tuple[str, ...]

    # libtpu's settings for the slice (see the module's words on settings and vBar).
    environment: dict[str, str] = field(default_factory=dict)

    # Whether a user that is not root can connect to the vBar agent's socket.
    vbar_open: bool = True

    @property
    def chips(self) -> int:
        return len([device for device in self.devices if device != VFIO_CONTAINER])


def read_box_tpu(box: Box) -> BoxTpu | None:
    """The box's TPU slice, or None for a box with no TPU chips."""
    return parse_probe(box.run(PROBE, check=False).stdout)


def parse_probe(output: str) -> BoxTpu | None:
    """What PROBE printed, as the box's slice; None when it listed no chip or the VM's metadata
    did not describe a slice."""
    listed, _, rest = output.partition("TPU-ENV")
    described, _, socket = rest.partition("VBAR-SOCKET")
    devices = tuple(line.strip() for line in listed.splitlines() if line.strip())
    metadata = {}
    for line in described.splitlines():
        key, colon, value = line.partition(":")
        if colon:
            metadata[key.strip()] = value.strip().strip("'\"")
    if not devices or "TPU_ACCELERATOR_TYPE" not in metadata:
        return None
    environment = {
        "TPU_SKIP_MDS_QUERY": "1",
        "TPU_ACCELERATOR_TYPE": metadata["TPU_ACCELERATOR_TYPE"],
        "TPU_WORKER_ID": metadata.get("TPU_WORKER_ID", "0"),
        "TPU_WORKER_HOSTNAMES": "localhost",
        "TPU_HOST_BOUNDS": metadata.get("HOST_BOUNDS", "1,1,1"),
        "TPU_CHIPS_PER_HOST_BOUNDS": metadata.get("CHIPS_PER_HOST_BOUNDS", "1,1,1"),
        "VBAR_CONTROL_SERVICE_URL": f"unix://{VBAR_SOCKET}",
    }
    if "TPU_RUNTIME_METRICS_PORTS" in metadata:
        environment["TPU_RUNTIME_METRICS_PORTS"] = metadata["TPU_RUNTIME_METRICS_PORTS"]
    # `stat -c %A` of a socket any user may connect to reads "srwxrwxrwx": connecting needs write.
    vbar_open = socket.strip().startswith("s") and socket.strip()[8:9] == "w"
    return BoxTpu(metadata["TPU_ACCELERATOR_TYPE"], devices, environment, vbar_open)


def slice_for_run(box: Box, wanted: Tpu | None, runs: list[dict]) -> BoxTpu | None:
    """What a run on `box` is given of the box's TPU chips: the whole slice for a task that asks
    for one (`wanted`), and None for any other task, which a TPU box does not take. Refused when
    the box is not the slice asked for, when a run that is not over holds it (`runs` is
    box.read_runs's), or when an agent could not reach the box's vBar agent."""
    if wanted is None:
        # Only a Compute Engine box can be a TPU machine, so no other box is asked.
        if box.cloud == GCE and read_box_tpu(box) is not None:
            raise RuntimeError(f"box {box.name} is a TPU box, for tasks that ask for its slice")
        return None
    found = read_box_tpu(box)
    if found is None:
        raise RuntimeError(
            f"box {box.name} has no TPU chips, and the task asks for a {wanted.type} "
            f"{wanted.topology} slice: `--box auto` or `--box new` launches the machine that is one"
        )
    if found.accelerator_type != wanted.accelerator_type or found.chips != wanted.chips:
        raise RuntimeError(
            f"box {box.name} is a {found.accelerator_type} slice with {found.chips} chips bound; "
            f"the task asks for {wanted.type} {wanted.topology} ({wanted.accelerator_type})"
        )
    holders = [run["record"]["run"] for run in runs if holds_slice(run)]
    if holders:
        raise RuntimeError(
            f"box {box.name}'s TPU slice is held by {holders[0]}, and a slice serves one run: "
            f"stop that run (`arx stop`), or start this one on a box of its own (`--box new`)"
        )
    if not found.vbar_open:
        raise RuntimeError(
            f"box {box.name}'s vBar agent has no socket open to a run's user at {VBAR_SOCKET}, "
            "and libtpu would give up after a minute. The box's setup opens it and the agent "
            "makes it as it starts: try again in a minute on a box that has just started, and "
            "use a new box (`--box new`) in place of one launched by an older arx"
        )
    return found


def holds_slice(run: dict) -> bool:
    """Whether a run on a box (one of box.read_runs's) holds the box's TPU slice. A paused run
    keeps it, as it keeps its GPUs, so it can resume."""
    return bool(run["record"].get("tpu")) and run["status"] not in OVER
