"""A grade in a Modal container is watched for its memory and its time (grading.run_watched). The
container's memory is read from /proc/meminfo, which this machine may not have, so the readings
are stood in for; the grades themselves are real processes."""

import os
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from arx.judge import grading
from arx.judge.grading import GradeError, grade_here, memory_margin_mb, run_watched

LIMIT_MB = 4096


def readings(*values: tuple[int, int]) -> Callable[[], tuple[int, int]]:
    """Stands in for container_memory_mb: each call answers the next reading, then the last."""
    answers = list(values)

    def read() -> tuple[int, int]:
        return answers.pop(0) if len(answers) > 1 else answers[0]

    return read


def gone(pid: int) -> bool:
    """Whether a process has ended (and been reaped, by this process or by init), within 3 s."""
    for _ in range(30):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


def test_a_grade_within_its_memory_runs_to_the_end(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(grading, "container_memory_mb", readings((LIMIT_MB, 100)))

    output, why = run_watched(
        ["sh", "-c", "echo out; echo err >&2"],
        dict(os.environ),
        timeout_sec=30,
        memory_limit_mb=LIMIT_MB,
    )

    assert output == "out\nerr\n"
    assert why == ""


def test_a_grade_near_its_containers_limit_is_stopped_with_all_it_started(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    near_the_limit = LIMIT_MB - memory_margin_mb(LIMIT_MB) + 1

    # A quarter of a second of readings within the limit first, so the child has started.
    within = [(LIMIT_MB, 100)] * 12
    monkeypatch.setattr(
        grading,
        "container_memory_mb",
        readings(*within, (LIMIT_MB, near_the_limit)),
    )
    pid_file = tmp_path / "pid"

    started = time.monotonic()
    output, why = run_watched(
        ["sh", "-c", f"sleep 60 & echo $! > {pid_file}; wait"],
        dict(os.environ),
        timeout_sec=60,
        memory_limit_mb=LIMIT_MB,
    )

    assert time.monotonic() - started < 10
    assert f"stopped with {near_the_limit} MiB of memory in use" in why
    assert f"the {LIMIT_MB} MiB its container has" in why

    # The grade's own child goes with it.
    child = int(pid_file.read_text())
    assert gone(child)


def test_memory_is_not_watched_where_meminfo_is_not_the_containers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A box's docker container shows the host's memory, which is more than the grade was given.
    monkeypatch.setattr(grading, "container_memory_mb", readings((65536, 60000)))

    output, why = run_watched(
        ["sh", "-c", "sleep 0.2; echo done"],
        dict(os.environ),
        timeout_sec=30,
        memory_limit_mb=LIMIT_MB,
    )

    assert output == "done\n"
    assert why == ""


def test_a_grade_past_its_time_is_stopped_and_is_a_grading_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(grading, "container_memory_mb", readings((LIMIT_MB, 100)))

    started = time.monotonic()
    with pytest.raises(GradeError, match="grading took longer than 0.5s"):
        run_watched(["sleep", "60"], dict(os.environ), timeout_sec=0.5, memory_limit_mb=LIMIT_MB)

    assert time.monotonic() - started < 10


def test_a_grade_stopped_for_its_memory_is_invalid_and_says_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    why = "the grade was stopped with 3900 MiB of memory in use"
    monkeypatch.setattr(
        grading,
        "run_watched",
        lambda *arguments, **options: ("grader output", why),
    )

    result = grade_here(Path("/nowhere/snapshot.tar.gz"), 60, None, LIMIT_MB)

    assert result["reward"] == {"valid": 0}
    assert result["shown_text"] == f"invalid: {why}"
    assert result["log_tail"].startswith("grader output")


@pytest.mark.parametrize(("limit_mb", "margin_mb"), [(2048, 256), (8192, 512), (229376, 1024)])
def test_the_margin_is_a_sixteenth_of_the_limit_from_256_mib_to_1_gib(
    limit_mb: int,
    margin_mb: int,
) -> None:
    assert memory_margin_mb(limit_mb) == margin_mb


def test_a_grade_that_fills_the_disk_is_stopped_and_says_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gib = 1024**3

    # 100 GiB free at the start, then a quarter of a second of plenty, then 1 GiB.
    free = iter([100 * gib] + [90 * gib] * 12 + [1 * gib] * 1000)
    monkeypatch.setattr(grading, "free_disk_bytes", lambda path="/": next(free))

    output, why = run_watched(
        ["sleep", "60"],
        dict(os.environ),
        timeout_sec=30,
        memory_limit_mb=None,
        in_grading_container=True,
    )

    assert "what it ran filled the disk" in why
    assert "1.0 GiB of disk left" in why


def test_a_grade_that_starts_too_many_processes_is_stopped_and_says_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = iter([10] * 12 + [grading.MAX_PROCESSES + 1] * 1000)
    monkeypatch.setattr(grading, "process_count", lambda: next(counts))
    monkeypatch.setattr(grading, "free_disk_bytes", lambda path="/": 100 * 1024**3)

    output, why = run_watched(
        ["sleep", "60"],
        dict(os.environ),
        timeout_sec=30,
        memory_limit_mb=None,
        in_grading_container=True,
    )

    assert f"started more than the {grading.MAX_PROCESSES} a grade may have" in why


def test_outside_a_grading_container_disk_and_processes_are_not_watched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # This machine's disk and /proc are not a grade's own.
    monkeypatch.setattr(grading, "free_disk_bytes", lambda path="/": 0)
    monkeypatch.setattr(grading, "process_count", lambda: 10**6)

    output, why = run_watched(
        ["sh", "-c", "echo out"],
        dict(os.environ),
        timeout_sec=30,
        memory_limit_mb=None,
    )

    assert output == "out\n"
    assert why == ""
