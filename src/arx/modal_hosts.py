"""Host classes: the one kind of machine every counted run of a task gets on Modal, whichever model
runs it, and the gate that checks a new sandbox is one before its agent starts.

Modal pins the GPU model, the CPU count and memory (as hard limits), the region and the image, but
not the CPU model or the host's driver. So a sandbox is read when it starts (fingerprint.py: CPU
vendor, family, model and flags, the limits it sees, each GPU's name, driver, CUDA version and PCIe
link, and a 2.5 s benchmark), and one that is not of the task's class is ended and another tried.
Every rejection and the accepted fingerprint go in run.json, so each run states the machine it had.

The classes and their numbers come from calibration (2026-11-21, and 2026-11-22 for cpu-milan and
l4-milan): the same benchmark on EC2 boxes and on Modal sandboxes of each kind. Modal counts CPUs
as physical cores; `cpu_scale` turns a task's `cpus` (EC2 vCPUs) into the cores that match the EC2
box's throughput on that class.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from arx.task import Task

# How far a host's single-thread benchmark may be from its class's median, and the least share of
# N times the single-thread rate that N processes must reach together.
BENCHMARK_BAND = 0.10
SCALING_FLOOR = 0.85

# The interpreter the benchmark runs on, which is the calibration's (CPython 3.12 of the official
# slim image), never the task image's: the same loop runs about a third faster on CPython 3.11, so
# a median holds for one interpreter only. Pinned by digest, mounted into the sandbox for the
# gate and run with its own loader and libraries, so nothing of the task image takes part.
BENCHMARK_IMAGE = (
    "python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b"
)
BENCHMARK_MOUNT = "/arx/host-bench"


@dataclass(frozen=True)
class HostClass:
    name: str

    # The CPU: vendor, family and model as /proc/cpuinfo has them, flags it must have and flags it
    # must not have.
    cpu_vendor: str
    cpu_family: int
    cpu_model: int
    flags_present: tuple[str, ...] = ()
    flags_absent: tuple[str, ...] = ()

    # Cores per task `cpus`: Modal's physical cores that match an EC2 vCPU on this class.
    cpu_scale: float = 1.0

    # The single-thread benchmark's median on this class (Mops, fingerprint.py's integer loop).
    single_thread_mops: float | None = None

    # The cloud the host must be in (Modal's MODAL_CLOUD_PROVIDER), when the class names one.
    cloud: str | None = None

    # The Modal region the class's sandboxes are pinned to, when its hosts are found in another
    # than [modal] region.
    region: str | None = None

    # The GPU, for a class that has one: Modal's request ("H100!" forbids an H200 in its place),
    # then what nvidia-smi must report.
    gpu_request: str | None = None
    gpu_name: str | None = None
    driver: str | None = None
    cuda: str | None = None
    pcie_width: int | None = None


# Milan hosts (AMD family 25 model 1, no AVX-512) carry Modal's AWS GPUs, the CPU of EC2's g6e and
# p5, and the class asks for AWS too, the cloud of those boxes. 6 of their cores match 8 vCPUs of
# an EC2 box of the same kind, so tasks get 0.75 x cpus.
H100 = HostClass(
    name="h100-milan",
    cpu_vendor="AuthenticAMD",
    cpu_family=25,
    cpu_model=1,
    flags_present=("avx2", "vaes"),
    flags_absent=("avx512f",),
    cpu_scale=0.75,
    single_thread_mops=8.05,
    cloud="AWS",
    gpu_request="H100!",
    gpu_name="NVIDIA H100 80GB HBM3",
    driver="620.70.06",
    cuda="13.5",
    pcie_width=16,
)
L40S = HostClass(
    name="l40s-milan",
    cpu_vendor="AuthenticAMD",
    cpu_family=25,
    cpu_model=1,
    flags_present=("avx2", "vaes"),
    flags_absent=("avx512f",),
    cpu_scale=0.75,
    single_thread_mops=8.05,
    cloud="AWS",
    gpu_request="L40S",
    gpu_name="NVIDIA L40S",
    driver="620.70.06",
    cuda="13.5",
    pcie_width=16,
)

# L4 hosts in us-east are AWS g6 hosts (6 of 6 on 2026-11-22): Milan, as EC2's g6 has it, PCIe 4
# x16. Elsewhere Modal also has GCP L4 hosts on Cascade Lake (AVX-512, about 5.1 Mops, driver
# 610.57.04, CUDA 13.3, PCIe 3), refused here. g6.xlarge was not measured beside them, so the scale
# is the g6e calibration's, the same CPU: a task's 4 cpus are 3 cores.
L4 = HostClass(
    name="l4-milan",
    cpu_vendor="AuthenticAMD",
    cpu_family=25,
    cpu_model=1,
    flags_present=("avx2", "vaes"),
    flags_absent=("avx512f",),
    cpu_scale=0.75,
    single_thread_mops=8.18,
    cloud="AWS",
    gpu_request="L4",
    gpu_name="NVIDIA L4",
    driver="620.70.06",
    cuda="13.5",
    pcie_width=16,
)

# CPU tasks: Milan without AVX-512, the CPU their Modal judges grade on (cpu_flags vaes and
# !avx512f). A CPU-only sandbox in the US is never one (103 seen on 2026-11-22: Genoa, Turin, Ice
# Lake, Granite Rapids); in ap-south all 32 were, on GCP, so the class is pinned there.
# Cores = cpus: 8 of them against m7i.2xlarge's 8 vCPUs give multi-process 1.15x, compile 0.84x,
# BLAS 0.69x.
CPU_MILAN = HostClass(
    name="cpu-milan",
    cpu_vendor="AuthenticAMD",
    cpu_family=25,
    cpu_model=1,
    flags_present=("avx2", "vaes"),
    flags_absent=("avx512f",),
    cpu_scale=1.0,
    single_thread_mops=7.27,
    cloud="GCP",
    region="ap-south",
)

# Genoa (AMD family 25 model 17, AVX-512) is Modal's common CPU host in the US, core for core as
# fast as an m7i vCPU on the calibration's mix. Not the default: its single-thread speed has two
# kinds of host (about 7.3 Mops with no cloud named, about 9.1 on Azure), and the CPU tasks'
# judges grade on Milan.
CPU = HostClass(
    name="cpu-genoa",
    cpu_vendor="AuthenticAMD",
    cpu_family=25,
    cpu_model=17,
    flags_present=("avx2", "avx512f"),
    cpu_scale=1.0,
    single_thread_mops=8.0,
)

CLASSES = {host.name: host for host in (H100, L40S, L4, CPU_MILAN, CPU)}
CLASS_BY_GPU = {"H100": H100, "L40S": L40S, "L4": L4}


def host_class_for(task: Task, name: str | None = None) -> HostClass:
    """The task's host class: the one named (`--host-class`), else the one of its GPU type."""
    if task.environment.tpu:
        raise ValueError(
            f"{task.name} asks for a TPU slice, and Modal has none: run it on a box (--box auto "
            "or new launches the Compute Engine machine that is the slice)"
        )
    if name:
        if name not in CLASSES:
            raise ValueError(f"no host class {name!r}; known: {', '.join(CLASSES)}")
        return CLASSES[name]
    if not task.environment.gpus:
        return CPU_MILAN
    gpu_type = task.environment.gpu_type or ""
    if gpu_type not in CLASS_BY_GPU:
        raise ValueError(
            f"{task.name} asks for {gpu_type or 'a GPU of no named type'}, and no host class "
            f"has it (known: {', '.join(CLASS_BY_GPU)})"
        )
    return CLASS_BY_GPU[gpu_type]


def sandbox_cores(task: Task, host: HostClass) -> int:
    """The physical cores a run of the task gets on the class, at least 1."""
    return max(1, math.ceil((task.environment.cpus or 2) * host.cpu_scale))


def benchmark_python_argv() -> list[str]:
    """The benchmark interpreter at BENCHMARK_MOUNT, started by its own loader on its own
    libraries."""
    root = BENCHMARK_MOUNT
    libraries = f"{root}/usr/local/lib:{root}/lib/x86_64-linux-gnu:{root}/usr/lib/x86_64-linux-gnu"
    return [
        "env",
        f"PYTHONHOME={root}/usr/local",
        f"{root}/lib64/ld-linux-x86-64.so.2",
        "--library-path",
        libraries,
        f"{root}/usr/local/bin/python3.12",
        "-I",
    ]


def parse_fingerprint(output: str) -> dict:
    """fingerprint.py's JSON, from the last line of its output (anything before it is noise)."""
    lines = [line for line in output.strip().splitlines() if line.strip()]
    if not lines:
        raise ValueError("the fingerprint printed nothing")
    return json.loads(lines[-1])


def rejections(
    fingerprint: dict,
    host: HostClass,
    cores: int,
    memory_mb: int,
    gpus: int,
) -> list[str]:
    """Why a sandbox's host is not of the class with the run's limits, one reason each; empty
    when it is."""
    reasons = []
    cpu = fingerprint.get("cpu", {})
    found = (cpu.get("vendor"), str(cpu.get("family")), str(cpu.get("model")))
    wanted = (host.cpu_vendor, str(host.cpu_family), str(host.cpu_model))
    if found != wanted:
        reasons.append(f"CPU {'/'.join(found)}, not {'/'.join(wanted)}")
    flags = set(cpu.get("flags", ()))
    reasons += [f"CPU lacks {flag}" for flag in host.flags_present if flag not in flags]
    reasons += [f"CPU has {flag}" for flag in host.flags_absent if flag in flags]
    if host.cloud and fingerprint.get("cloud") != host.cloud:
        reasons.append(f"cloud {fingerprint.get('cloud') or 'unknown'}, not {host.cloud}")

    if fingerprint.get("nproc") != cores:
        reasons.append(f"{fingerprint.get('nproc')} CPUs visible, not {cores}")
    memory_max = str(fingerprint.get("memory_max", ""))
    if memory_max != str(memory_mb * 1024 * 1024):
        reasons.append(f"memory limit {memory_max or 'none'}, not {memory_mb} MiB")

    reasons += benchmark_rejections(fingerprint, host, cores)
    reasons += gpu_rejections(fingerprint, host, gpus)
    return reasons


def benchmark_rejections(fingerprint: dict, host: HostClass, cores: int) -> list[str]:
    """A host slower or faster than its class (the single-thread band), or whose cores do not
    all deliver (the scaling floor). A class not calibrated yet checks neither."""
    if host.single_thread_mops is None:
        return []
    reasons = []
    single = float(fingerprint.get("single_thread_mops") or 0)
    low = host.single_thread_mops * (1 - BENCHMARK_BAND)
    high = host.single_thread_mops * (1 + BENCHMARK_BAND)
    if not low <= single <= high:
        reasons.append(f"single-thread {single} Mops, outside {low:.2f} to {high:.2f}")
    all_cores = float(fingerprint.get("all_cores_mops") or 0)
    if single and all_cores < SCALING_FLOOR * cores * single:
        reasons.append(
            f"{cores} processes reach {all_cores} Mops, under {SCALING_FLOOR} x {cores} x {single}"
        )
    return reasons


def gpu_rejections(fingerprint: dict, host: HostClass, gpus: int) -> list[str]:
    found = fingerprint.get("gpus", [])
    if len(found) != gpus:
        return [f"{len(found)} GPUs, not {gpus}"]
    if not gpus:
        return []

    reasons = []
    cuda = fingerprint.get("cuda")
    if host.cuda and cuda != host.cuda:
        reasons.append(f"CUDA {cuda}, not {host.cuda}")
    for index, gpu in enumerate(found):
        checks = (
            ("name", host.gpu_name),
            ("driver_version", host.driver),
            ("pcie.link.width.max", str(host.pcie_width) if host.pcie_width else None),
        )
        for field, wanted in checks:
            if wanted and gpu.get(field) != wanted:
                reasons.append(f"GPU {index} {field} {gpu.get(field)}, not {wanted}")
        if gpu.get("mig.mode.current") not in (None, "", "Disabled", "[N/A]"):
            reasons.append(f"GPU {index} has MIG {gpu.get('mig.mode.current')}")
    return reasons


def summary(fingerprint: dict) -> str:
    """One line for a fingerprint, for the gate's output."""
    cpu = fingerprint.get("cpu", {})
    gpu = (fingerprint.get("gpus") or [{}])[0]
    gpu_text = f", {gpu.get('name')} {gpu.get('driver_version')}" if gpu else ""
    return (
        f"{cpu.get('vendor')} {cpu.get('family')}/{cpu.get('model')}{gpu_text}, "
        f"{fingerprint.get('cloud')} {fingerprint.get('region')}, "
        f"{fingerprint.get('single_thread_mops')} Mops"
    )
