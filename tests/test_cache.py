"""The local cache: whole JSON files swapped in atomically, and logs that grow only by the
bytes past what is cached, so the cached size is always the next offset to read."""

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from arx import cache


@pytest.fixture(autouse=True)
def arx_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ARX_HOME", str(tmp_path))
    return tmp_path


def test_json_round_trips_with_the_time_it_was_saved(arx_home: Path) -> None:
    before = datetime.now(UTC).replace(microsecond=0)

    cache.save_run("r1", "status", {"status": "running", "used_seconds": 60})
    cache.save_listing({"runs": [], "boxes": []})
    cached = cache.load_run("r1", "status")

    assert cached is not None and cached.value == {"status": "running", "used_seconds": 60}
    assert cached.saved_at >= before
    assert cache.load_listing().value == {"runs": [], "boxes": []}
    assert (arx_home / "cache" / "runs" / "r1" / "status.json").is_file()
    assert cache.load_run("r1", "records") is None
    leftovers = [name for name in os.listdir(arx_home / "cache" / "runs" / "r1") if name[0] == "."]
    assert leftovers == []


def test_a_torn_or_foreign_file_reads_as_nothing(arx_home: Path) -> None:
    path = arx_home / "cache" / "listing.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"saved_at": "2026-09-2')

    assert cache.load_listing() is None


def test_logs_grow_by_exactly_the_new_bytes() -> None:
    assert cache.append_log("r1", "agent", 0, b"line one\nline t") == 15
    assert cache.append_log("r1", "agent", 15, b"wo\n") == 18

    # A read that overlaps what is cached adds only the new part.
    assert cache.append_log("r1", "agent", 9, b"line two\nthree\n") == 24

    # A read that starts past the end would leave a gap; it is skipped.
    assert cache.append_log("r1", "agent", 40, b"later\n") == 24

    assert cache.read_log("r1", "agent") == b"line one\nline two\nthree\n"
    assert cache.read_log("r1", "agent", 18) == b"three\n"
    assert cache.log_size("r1", "agent") == 24
    assert cache.read_log("r1", "stderr") == b""


def test_run_names_cannot_leave_the_cache() -> None:
    with pytest.raises(ValueError):
        cache.run_dir("../elsewhere")
