"""The adapters from arx's dicts to the TUI's types, and ArxSource's use of arx, with arx's own
functions replaced so nothing reaches EC2, a box or Modal."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from arx.instances import BoxInfo
from arx.task import JudgeConfig
from arx.tui.source import ArxSource, Listing, RunStatus, Unreachable
from arx.tui.store import to_status
from tests.tui.fakes import FIXTURES, load_listing, load_status


def test_listing_reads_gathers_rows_and_a_modal_failure() -> None:
    state = json.loads((FIXTURES / "listing.json").read_text())
    state["judges"] = [{"app": "(could not list Modal apps: no token)"}]

    listing = Listing.from_gather(state)

    assert [run.run for run in listing.runs][:2] == [
        "fast-tokenizer-0926-0900-a1f3",
        "fast-tokenizer-0926-0900-77c0",
    ]
    assert listing.runs[0].is_live and not listing.runs[0].is_over
    assert listing.runs[2].is_over
    assert listing.runs[3].used_seconds is None
    assert listing.boxes[1].state == "stopped"
    assert listing.judges == ()
    assert listing.judge_error == "could not list Modal apps: no token"


def test_run_status_keeps_both_scores_and_the_final_pick() -> None:
    status = load_status()

    assert [item.id for item in status.submissions] == [
        "s0001",
        "s0002",
        "s0003",
        "s0004",
        "s0005",
        "s0006",
    ]
    assert status.final_id == "s0004"
    assert (status.final_public, status.final_private) == (0.903, 0.851)
    assert status.best_public == 0.903
    assert status.submissions[2].error == "grading timed out after 120s"
    assert not status.is_paused


def test_best_public_follows_the_tasks_direction() -> None:
    raw = json.loads((FIXTURES / "status.json").read_text())

    lower_is_better = RunStatus.from_status(raw, higher_is_better=False)

    assert lower_is_better.best_public == 0.812


@pytest.fixture
def arx_calls(monkeypatch: pytest.MonkeyPatch) -> list:
    """arx's run, box and cloud functions replaced by recorders."""
    import arx.box
    import arx.clouds
    import arx.runs
    import arx.settings
    import arx.task

    calls = []
    record = json.loads((FIXTURES / "status.json").read_text())["record"]
    record["task_dir"] = "/nowhere"
    monkeypatch.setattr(arx.settings, "load_record", lambda kind, name: dict(record, run=name))

    def find_box(settings: object, name: str) -> BoxInfo:
        launched = datetime(2026, 1, 1, tzinfo=UTC)
        return BoxInfo(name, "i-123", "g6e.xlarge", "running", "10.0.0.1", launched, "us-west-2")

    monkeypatch.setattr(arx.clouds, "allow_this_machine", lambda settings, info: None)

    class FakeBox:
        def __init__(self, name: str, *args: object, **kwargs: object) -> None:
            self.name = name
            calls.append(("connect", name))

        def __repr__(self) -> str:
            return f"box:{self.name}"

        def __eq__(self, other: object) -> bool:
            return repr(self) == other

        def close_connection(self) -> None:
            calls.append(("close", self.name))

    monkeypatch.setattr(arx.box, "SshBox", FakeBox)

    def read_log(record: dict, box: str, kind: str, offset: int, timeout: float) -> bytes:
        calls.append(("read_log", box, kind, offset))
        return b"x"

    monkeypatch.setattr(arx.runs, "read_log", read_log)
    status = json.loads((FIXTURES / "status.json").read_text())
    box_run = {"record": dict(record, run="r1"), "status": "running", "used_seconds": 60}
    monkeypatch.setattr(
        arx.box, "read_runs", lambda box, timeout: [dict(box_run, container_up=True)]
    )
    monkeypatch.setattr(
        arx.runs,
        "run_grades",
        lambda record, box, settings, timeout: (status["records"], []),
    )
    monkeypatch.setattr(arx.task, "load_task", lambda path: SimpleNamespace(judge=JudgeConfig()))
    monkeypatch.setattr(arx.clouds, "find_box", find_box)

    def recorder(label: str) -> object:
        def record_call(*args: object) -> None:
            calls.append((label, args[1].instance_id if label in ("start", "stop") else args[0]))

        return record_call

    monkeypatch.setattr(arx.clouds, "start_box", recorder("start"))
    monkeypatch.setattr(arx.clouds, "stop_box", recorder("stop"))
    for name in ("pause_run", "resume_run", "stop_run"):
        monkeypatch.setattr(arx.runs, name, recorder(name))
    return calls


def test_arx_source_connects_a_box_once_and_reads_from_an_offset(arx_calls: list) -> None:
    source = ArxSource(settings=SimpleNamespace(region="us-west-2", regions=()))

    first = source.read_log("r1", "agent", 0)
    second = source.read_log("r1", "stderr", 120)
    status = to_status(source.status("r1"))

    assert first == second == b"x"
    assert arx_calls[:3] == [
        ("connect", "box-c86e"),
        ("read_log", "box:box-c86e", "agent", 0),
        ("read_log", "box:box-c86e", "stderr", 120),
    ]
    assert status.status == "running"
    assert status.used_seconds == 60
    assert status.final_id == "s0004"
    assert status.final_private == 0.851


def test_the_tui_shows_the_median_once_the_final_submission_has_extra_grades(
    arx_calls: list,
    monkeypatch,
) -> None:
    import arx.runs

    records = json.loads((FIXTURES / "status.json").read_text())["records"]
    regrades = [
        {"id": "r0001", "regrade_of": "s0004", "status": "scored", "reward": {"private": 0.80}},
        {"id": "r0002", "regrade_of": "s0004", "status": "scored", "reward": {"private": 0.82}},
        # Of another submission: never part of the final result.
        {"id": "r0003", "regrade_of": "s0001", "status": "scored", "reward": {"private": 0.10}},
    ]
    monkeypatch.setattr(
        arx.runs,
        "run_grades",
        lambda record, box, settings, timeout: (records, regrades),
    )
    source = ArxSource(settings=SimpleNamespace(region="us-west-2", regions=()))
    read = source.status("r1")
    status = to_status(read)

    # The original grade's 0.851 and the two extra grades: the median is 0.82.
    assert status.final_id == "s0004"
    assert status.final_private == 0.82
    assert status.final_public == 0.903
    assert read["summary"]["final_grades"] == 3


def test_arx_source_says_which_part_was_out_of_reach(arx_calls: list, monkeypatch) -> None:
    import arx.box
    import arx.runs

    source = ArxSource(settings=SimpleNamespace(region="us-west-2", regions=()))

    def judge_down(record: dict, box: str, settings: object, timeout: float) -> list:
        raise TimeoutError("timed out")

    monkeypatch.setattr(arx.runs, "run_grades", judge_down)
    with pytest.raises(Unreachable) as judge_error:
        source.status("r1")

    def box_down(box: str, timeout: float) -> list:
        raise RuntimeError("on box-c86e: `...` timed out after 20s")

    monkeypatch.setattr(arx.box, "read_runs", box_down)
    with pytest.raises(Unreachable) as box_error:
        source.status("r1")

    assert (judge_error.value.part, judge_error.value.name) == (
        "judge",
        "arx-judge-fast-tokenizer-3be0c1d2",
    )
    assert (box_error.value.part, box_error.value.name) == ("box", "box-c86e")
    assert "timed out" in str(box_error.value)

    # The failed box is forgotten, so the next read connects afresh.
    source.read_log("r1", "agent", 0)
    assert [call for call in arx_calls if call[0] == "connect"] == [
        ("connect", "box-c86e"),
        ("connect", "box-c86e"),
    ]


def test_arx_source_actions_call_arx_and_box_actions_forget_the_connection(
    arx_calls: list,
) -> None:
    source = ArxSource(settings=SimpleNamespace(region="us-west-2", regions=()))
    source.read_log("r1", "agent", 0)

    source.pause("r1")
    source.resume("r1")
    source.stop("r1")
    source.stop_box("box-c86e")
    source.start_box("box-c86e")
    source.read_log("r1", "agent", 0)

    assert ("pause_run", "r1") in arx_calls
    assert ("resume_run", "r1") in arx_calls
    assert ("stop_run", "r1") in arx_calls
    assert ("stop", "i-123") in arx_calls and ("start", "i-123") in arx_calls
    assert [call for call in arx_calls if call[0] == "connect"] == [
        ("connect", "box-c86e"),
        ("connect", "box-c86e"),
    ]


def test_the_fake_source_and_the_real_types_agree() -> None:
    assert load_listing().boxes[0].name == "box-c86e"


def test_a_stopped_box_is_not_a_network_problem(arx_calls: list, monkeypatch) -> None:
    """A run on a stopped box cannot be read, but nothing is unreachable: the store records no
    problem, where a failure to reach AWS would be one."""
    import arx.clouds
    from arx.tui.store import Store

    stopped = SimpleNamespace(instance_id="i-1", state="stopped", public_ip=None)
    monkeypatch.setattr(arx.clouds, "find_box", lambda settings, name: stopped)
    store = Store(ArxSource(settings=SimpleNamespace(region="us-west-2", regions=())))

    snapshot = store.status("r1")

    assert "is stopped" in snapshot.error
    assert store.health.problems() == []

    def aws_down(settings: object, name: str) -> None:
        raise OSError("Could not connect to the endpoint URL")

    monkeypatch.setattr(arx.clouds, "find_box", aws_down)
    store.status("r2")
    assert [(part, name) for part, name, _ in store.health.problems()] == [("cloud", "us-west-2")]


def test_the_prompt_is_read_through_the_box_or_without_it(arx_calls: list, monkeypatch) -> None:
    """The prompt comes from `read_prompt` with the run's box; when AWS cannot be reached to
    find the box, it is asked without one (it then falls back to the cache or the task)."""
    import arx.clouds
    import arx.runs

    seen = []

    def read_prompt(record: dict, box: object, timeout: float) -> SimpleNamespace:
        seen.append(repr(box) if box is not None else None)
        return SimpleNamespace(text="# Do the task\n", source="box" if box else "task")

    monkeypatch.setattr(arx.runs, "read_prompt", read_prompt)
    source = ArxSource(settings=SimpleNamespace(region="us-west-2", regions=()))

    online = source.prompt("r1")

    def aws_down(settings: object, name: str) -> None:
        raise OSError("Could not connect to the endpoint URL")

    monkeypatch.setattr(arx.clouds, "find_box", aws_down)
    offline = ArxSource(settings=SimpleNamespace(region="us-west-2", regions=())).prompt("r1")

    assert online == {"text": "# Do the task\n", "source": "box"}
    assert offline == {"text": "# Do the task\n", "source": "task"}
    assert seen == ["box:box-c86e", None]
