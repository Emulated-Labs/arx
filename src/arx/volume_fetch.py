"""Fetch files from a Modal volume in one process: `python -m arx.volume_fetch`, which
arx.judges.fetch_volume_files runs with this machine's Modal credentials.

`modal volume get` lists its path on the volume (one VolumeListFiles call) before it reads
anything, and Modal limits how often a workspace makes those calls: a pull that ran one `get` per
report hit the limit for most of a run's hundreds. Here a file is read by its path with no listing
at all, and a folder (a snapshot's parts) is listed once. This is one pass with no retries: the
caller tries again what failed, and decides what is worth trying again.

Reads a JSON request on stdin, {"volume": name, "items": [{"remote", "local", "folder"}, ...]},
and writes {remote path: error} on stdout, the error "" for each item fetched.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
from pathlib import Path, PurePosixPath

import modal
from modal.volume import FileEntryType

# How many items are read at once. Each read is one call to Modal and then its blocks.
READS_AT_ONCE = 16


async def fetch_file(volume: modal.Volume, remote: str, local: Path) -> None:
    """One file, written beside its place and moved there once whole, so a read cut short never
    leaves what looks like a copy."""
    local.parent.mkdir(parents=True, exist_ok=True)
    partial = local.with_name(local.name + ".partial")
    try:
        with partial.open("wb") as handle:
            await volume.read_file_into_fileobj.aio(remote, handle)
        partial.replace(local)
    finally:
        partial.unlink(missing_ok=True)


async def fetch_folder(volume: modal.Volume, remote: str, local: Path) -> None:
    """A folder's files, from one listing of it, gathered beside `local` and put in its place
    whole (replacing what was there), so a read cut short never leaves part of a folder."""
    entries = await volume.listdir.aio(remote, recursive=True)
    files = [entry for entry in entries if entry.type == FileEntryType.FILE]
    if not files:
        raise FileNotFoundError(f"{remote}: no such folder on the volume, or it is empty")

    partial = local.with_name(local.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    try:
        root = PurePosixPath(remote.strip("/"))
        for entry in files:
            relative = PurePosixPath(entry.path.lstrip("/")).relative_to(root)
            await fetch_file(volume, f"/{entry.path.lstrip('/')}", partial / relative)

        shutil.rmtree(local, ignore_errors=True)
        partial.replace(local)
    finally:
        shutil.rmtree(partial, ignore_errors=True)


async def fetch_all(request: dict) -> dict[str, str]:
    """Every item of the request, READS_AT_ONCE at a time, each one's error kept as text."""
    volume = modal.Volume.from_name(request["volume"])
    limit = asyncio.Semaphore(READS_AT_ONCE)

    async def fetch(item: dict) -> tuple[str, str]:
        remote, local = item["remote"], Path(item["local"])
        async with limit:
            try:
                if item.get("folder"):
                    await fetch_folder(volume, remote, local)
                else:
                    await fetch_file(volume, remote, local)
            except Exception as error:
                return remote, f"{type(error).__name__}: {error}"
        return remote, ""

    results = await asyncio.gather(*(fetch(item) for item in request["items"]))
    return dict(results)


def main() -> None:
    request = json.load(sys.stdin)
    errors = asyncio.run(fetch_all(request))
    json.dump(errors, sys.stdout)


if __name__ == "__main__":
    main()
