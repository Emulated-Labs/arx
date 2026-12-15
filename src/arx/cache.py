"""A local copy of what arx last read about each run, so a viewer can show a run's progress
when the box, the judge or the network is out of reach.

Everything lives under ~/.config/arx/cache (it moves with ARX_HOME):

    cache/listing.json              the last listing (`gather`: boxes, runs, judges)
    cache/runs/<run>/row.json        the run's row from that listing
    cache/runs/<run>/status.json     the last status (`status_of`: clock, container, summary)
    cache/runs/<run>/records.json    the judge's records: every submission with both scores
    cache/runs/<run>/logs/<kind>     agent.jsonl, stderr, oracle, proxy: the bytes read so far

A JSON file holds `{"saved_at": ..., "value": ...}` and is written whole to a temporary file
that is then renamed over the old one, so a reader never sees half a file. A log only ever
grows by the bytes that follow what it already holds, so it stays an exact prefix of the log on
the box and its size is the offset to read from next. Nothing here reaches the network.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from arx.settings import home


@dataclass(frozen=True)
class Cached:
    """A cached value and when it was read from its source."""

    value: Any
    saved_at: datetime


def cache_dir() -> Path:
    return home() / "cache"


def run_dir(run: str) -> Path:
    if not run or "/" in run or run.startswith("."):
        raise ValueError(f"not a run name: {run!r}")
    return cache_dir() / "runs" / run


def save(path: Path, value: Any) -> None:
    """Write `value` as JSON, atomically: to a temporary file beside it, then renamed over it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"saved_at": datetime.now(UTC).isoformat(timespec="seconds"), "value": value}
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w") as file:
            json.dump(document, file)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def load(path: Path) -> Cached | None:
    """What `save` wrote, or None when there is nothing readable there."""
    try:
        document = json.loads(path.read_text())
        saved_at = datetime.fromisoformat(document["saved_at"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return Cached(document.get("value"), saved_at)


def save_listing(value: dict) -> None:
    save(cache_dir() / "listing.json", value)


def load_listing() -> Cached | None:
    return load(cache_dir() / "listing.json")


def save_run(run: str, name: str, value: Any) -> None:
    """One of a run's JSON files: `row`, `status` or `records`."""
    save(run_dir(run) / f"{name}.json", value)


def load_run(run: str, name: str) -> Cached | None:
    return load(run_dir(run) / f"{name}.json")


def log_path(run: str, kind: str) -> Path:
    return run_dir(run) / "logs" / kind


def log_size(run: str, kind: str) -> int:
    """How many bytes of the log are cached: the offset to read the rest from."""
    try:
        return log_path(run, kind).stat().st_size
    except OSError:
        return 0


def read_log(run: str, kind: str, offset: int = 0) -> bytes:
    """The cached log from byte `offset` on; empty when nothing is cached."""
    try:
        with log_path(run, kind).open("rb") as file:
            file.seek(offset)
            return file.read()
    except OSError:
        return b""


def append_log(run: str, kind: str, offset: int, data: bytes) -> int:
    """Add `data`, which starts at byte `offset` of the log on the box, to the cached copy.

    Only the part past the cached end is written, so a read that overlaps what is cached adds
    nothing twice; a read that starts past the cached end would leave a gap, so it is skipped.
    Returns the cached size afterwards.
    """
    size = log_size(run, kind)
    end = offset + len(data)
    if offset > size or end <= size:
        return size
    path = log_path(run, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as file:
        file.write(data[size - offset :])
    return end
