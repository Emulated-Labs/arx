"""The host a Modal sandbox landed on, as one JSON line: what arx's host gate (modal_hosts.py)
checks against the task's host class before the agent starts, and what run.json records.

Run as root before anything else runs in the sandbox, so the benchmarks see an idle host, on the
calibration's interpreter (modal_hosts.BENCHMARK_IMAGE): the single-thread benchmark is the
calibration's integer loop (st_int, in Mops), and its speed depends on the interpreter as much as
on the host. Standard library only.

    python3 -I fingerprint.py
"""

import json
import multiprocessing
import os
import re
import shutil
import subprocess
import time

BENCHMARK_SECONDS = 2.5
GPU_FIELDS = (
    "name",
    "driver_version",
    "memory.total",
    "pcie.link.gen.max",
    "pcie.link.width.max",
    "pcie.link.gen.current",
    "pcie.link.width.current",
    "power.limit",
    "vbios_version",
    "ecc.mode.current",
    "mig.mode.current",
    "persistence_mode",
)
FLAGS = ("avx2", "avx512f", "avx512_bf16", "avx512_vnni", "vaes", "amx_tile", "sha_ni")


def int_loop(duration: float) -> int:
    end = time.perf_counter() + duration
    count = 0
    value = 1
    while time.perf_counter() < end:
        for _ in range(20000):
            value = (value * 1103515245 + 12345) & 0x7FFFFFFF
        count += 20000
    return count


def single_thread_mops() -> float:
    start = time.perf_counter()
    count = int_loop(BENCHMARK_SECONDS)
    return round(count / (time.perf_counter() - start) / 1e6, 2)


def all_cores_mops(processes: int) -> float:
    with multiprocessing.Pool(processes) as pool:
        pool.map(int, range(processes))
        start = time.perf_counter()
        counts = pool.map(int_loop, [BENCHMARK_SECONDS] * processes)
        wall = time.perf_counter() - start
    return round(sum(counts) / wall / 1e6, 2)


def read(path: str) -> str:
    try:
        with open(path) as handle:
            return handle.read().strip()
    except OSError:
        return ""


def cpu_info() -> dict:
    text = read("/proc/cpuinfo")
    first = text.split("\n\n")[0]
    fields = {}
    for line in first.splitlines():
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    flags = set(fields.get("flags", "").split())
    return {
        "vendor": fields.get("vendor_id", ""),
        "family": fields.get("cpu family", ""),
        "model": fields.get("model", ""),
        "stepping": fields.get("stepping", ""),
        "microcode": fields.get("microcode", ""),
        "flags": sorted(flag for flag in FLAGS if flag in flags),
        "processors": text.count("processor\t"),
    }


def gpus() -> tuple[list[dict], str]:
    """Every GPU's fields, and the CUDA version the driver reports; none without nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return [], ""
    query = subprocess.run(
        ["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    found = []
    for line in query.stdout.strip().splitlines():
        values = [value.strip() for value in line.split(",")]
        found.append(dict(zip(GPU_FIELDS, values, strict=False)))
    header = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    cuda = re.search(r"CUDA (?:UMD )?Version: *([0-9.]+)", header)
    return found, cuda.group(1) if cuda else ""


def main() -> None:
    nproc = os.cpu_count() or 0
    gpu_list, cuda = gpus()
    disk = shutil.disk_usage("/")
    result = {
        "cpu": cpu_info(),
        "nproc": nproc,
        "affinity": len(os.sched_getaffinity(0)),
        "cpu_max": read("/sys/fs/cgroup/cpu.max") or read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
        "memory_max": read("/sys/fs/cgroup/memory.max")
        or read("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        "memory_total_kb": int(re.sub(r"\D", "", read("/proc/meminfo").split("\n")[0]) or 0),
        "gpus": gpu_list,
        "cuda": cuda,
        "kernel": os.uname().release,
        "region": os.environ.get("MODAL_REGION", ""),
        "cloud": os.environ.get("MODAL_CLOUD_PROVIDER", "").removeprefix("CLOUD_PROVIDER_"),
        "image_id": os.environ.get("MODAL_IMAGE_ID", ""),
        "sandbox_id": os.environ.get("MODAL_SANDBOX_ID", ""),
        "disk_free_gb": round(disk.free / 1e9, 1),
        "shm_gb": round(shutil.disk_usage("/dev/shm").total / 1e9, 1),
        "single_thread_mops": single_thread_mops(),
    }
    result["all_cores_mops"] = all_cores_mops(nproc) if nproc else 0.0
    print(json.dumps(result))


if __name__ == "__main__":
    main()
