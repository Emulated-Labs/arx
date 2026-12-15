"""The machines a box can be: an instance as its cloud lists it, and the machine types arx picks.

A box is in one of two clouds (clouds.py): EC2, which has the GPUs, or Compute Engine, which has
the TPUs. A machine type's name says which: an EC2 type has a dot (g6e.2xlarge) and a Compute
Engine one never does (ct6e-standard-4t).

The table is small: the families worth using. `arx run --instance` overrides the choice. Memory
may fall slightly short of the request (the box keeps a little for itself), so a type qualifies
when it has at least 90% of the requested memory, and the container limit is capped to what the
box has. A TPU slice is not chosen by size: each is one machine type, the whole machine.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from arx.task import Tpu

EC2 = "ec2"
GCE = "gce"

# How a box is paid for. Spot is either cloud's (ec2.SPOT_OPTIONS, gce.PROVISIONING); flex-start
# and a reservation are Compute Engine's.
ON_DEMAND = "on-demand"
SPOT = "spot"
FLEX_START = "flex-start"
RESERVATION = "reservation"

# Every box boots an Ubuntu image, in either cloud, and is logged in to as its user.
SSH_USER = "ubuntu"

# A run is over once finished or stopped, or, in a Modal sandbox, once its sandbox has ended
# without either (its timeout, a fault): "ended".
OVER = ("finished", "stopped", "ended")

# What the pages call each cloud when a place of it cannot be listed.
CLOUD_TITLES = {EC2: "AWS", GCE: "Compute Engine"}


@dataclass(frozen=True)
class BoxInfo:
    """A box as its cloud lists it."""

    name: str

    # The cloud's own name for the machine: an EC2 instance id, or a Compute Engine VM's name.
    instance_id: str
    instance_type: str

    # pending, running, stopping or stopped: EC2's words, whichever cloud says it.
    state: str
    public_ip: str | None
    launched_at: datetime

    # Where the machine is: an EC2 region, or a Compute Engine zone.
    region: str

    # How the box is paid for: ON_DEMAND, SPOT, FLEX_START or RESERVATION. An EC2 spot box has
    # the persistent request behind it (cancelled before the box is terminated, or AWS would
    # launch it again).
    market: str = ON_DEMAND
    spot_request_id: str | None = None
    cloud: str = EC2

    @property
    def place(self) -> str:
        """What lists the box (clouds.places): its EC2 region, or Compute Engine as a whole."""
        return GCE if self.cloud == GCE else self.region


def record_place(record: dict) -> str | None:
    """`BoxInfo.place` for the box of a run's record. Records from before there were two clouds
    are EC2's."""
    return GCE if record.get("cloud") == GCE else record.get("region")


def place_title(place: str) -> str:
    """A place as the pages name it: "AWS us-west-2", "Compute Engine"."""
    return CLOUD_TITLES[GCE] if place == GCE else f"{CLOUD_TITLES[EC2]} {place}"


@dataclass(frozen=True)
class InstanceType:
    name: str
    vcpus: int
    memory_gb: int
    gpus: int = 0
    gpu_type: str | None = None

    # The TPU slice the machine is, for Compute Engine's TPU machines.
    tpu: Tpu | None = None

    @property
    def cloud(self) -> str:
        return cloud_of(self.name)


def cloud_of(machine_type: str) -> str:
    """The cloud a machine type belongs to, by its name alone, so `--instance` says the cloud as
    well, for types the table does not list too."""
    return EC2 if "." in machine_type else GCE


def _family(
    prefix: str,
    gpu_type: str | None,
    sizes: list[tuple[str, int, int, int]],
) -> list[InstanceType]:
    return [
        InstanceType(f"{prefix}.{size}", vcpus, memory_gb, gpus, gpu_type)
        for size, vcpus, memory_gb, gpus in sizes
    ]


_GPU_SIZES = [
    ("xlarge", 4, 16, 1),
    ("2xlarge", 8, 32, 1),
    ("4xlarge", 16, 64, 1),
    ("8xlarge", 32, 128, 1),
    ("16xlarge", 64, 256, 1),
    ("12xlarge", 48, 192, 4),
    ("24xlarge", 96, 384, 4),
    ("48xlarge", 192, 768, 8),
]
_L40S_SIZES = [(size, vcpus, memory_gb * 2, gpus) for size, vcpus, memory_gb, gpus in _GPU_SIZES]

INSTANCE_TYPES = [
    *_family("g6e", "L40S", _L40S_SIZES),
    *_family("g6", "L4", _GPU_SIZES),
    *_family("g5", "A10G", _GPU_SIZES),
    InstanceType("p5.4xlarge", 16, 256, 1, "H100"),
    InstanceType("p5.48xlarge", 192, 2048, 8, "H100"),
    *_family(
        "m7i",
        None,
        [
            ("large", 2, 8, 0),
            ("xlarge", 4, 16, 0),
            ("2xlarge", 8, 32, 0),
            ("4xlarge", 16, 64, 0),
            ("8xlarge", 32, 128, 0),
            ("16xlarge", 64, 256, 0),
        ],
    ),
    *_family(
        "r7i",
        None,
        [
            ("xlarge", 4, 32, 0),
            ("2xlarge", 8, 64, 0),
            ("4xlarge", 16, 128, 0),
            ("8xlarge", 32, 256, 0),
            ("16xlarge", 64, 512, 0),
        ],
    ),
    # Compute Engine's TPU v6e (Trillium) machines: the slices that are one machine. A larger
    # slice is several machines wired together, which arx does not launch.
    InstanceType("ct6e-standard-1t", 44, 176, tpu=Tpu("v6e", "1x1")),
    InstanceType("ct6e-standard-4t", 180, 720, tpu=Tpu("v6e", "2x2")),
    InstanceType("ct6e-standard-8t", 180, 1440, tpu=Tpu("v6e", "2x4")),
]


def find_instance_type(name: str) -> InstanceType | None:
    return next((item for item in INSTANCE_TYPES if item.name == name), None)


def choose_instance_type(
    gpus: int,
    gpu_type: str | None,
    cpus: float,
    memory_gb: float,
) -> InstanceType:
    """The smallest listed EC2 type with enough GPUs of the right kind, CPUs and memory."""
    candidates = [
        item
        for item in INSTANCE_TYPES
        if item.tpu is None
        and item.gpus >= gpus
        and (gpus == 0 or item.gpu_type == (gpu_type or item.gpu_type))
        and (gpus > 0 or item.gpus == 0)
        and item.vcpus >= cpus
        and item.memory_gb >= 0.9 * memory_gb
    ]
    if not candidates:
        wanted = f"{gpus}x {gpu_type or 'no GPU'}, {cpus} vCPU, {memory_gb:g} GB"
        raise ValueError(f"no listed instance type fits {wanted}; pass --instance")
    return min(candidates, key=lambda item: (item.gpus, item.vcpus, item.memory_gb))


def tpu_instance_type(tpu: Tpu) -> InstanceType:
    """The machine type that is this TPU slice."""
    machines = [item for item in INSTANCE_TYPES if item.tpu is not None]
    for item in machines:
        if item.tpu == tpu:
            return item
    served = ", ".join(f"{item.tpu.type} {item.tpu.topology}" for item in machines)
    raise ValueError(
        f"no machine is a {tpu.type} {tpu.topology} TPU slice; the slices that are one machine "
        f"are {served}"
    )
