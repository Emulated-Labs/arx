"""A grade's report.json: read as the grader wrote it, kept as a file beside the record by a box
judge and by a Modal judge, never shown to the agent, never part of a reward, and pulled with a
run."""

import importlib
import json
import os
import random
import sys
import time
import zlib
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from arx import judges, runs
from arx.judge import docker_grader, grading, server
from arx.judge.grading import (
    MAX_REPORT_BYTES,
    REPORT_PIECE_BYTES,
    grade_result,
    keep_report,
    pack_result,
    read_report,
    report_note,
    report_parcel,
    store_report,
    write_report,
)
from arx.judge.server import JudgeSettings, create_app
from arx.task import TaskTool, load_task
from tests.test_judge_server import ADMIN, RUN, SUBMIT, FakeGrader, FakeReports
from tests.test_pull_snapshots import MODAL_JUDGE, FakeVolume
from tests.test_task_and_compose import FIXTURE

# What only a report holds: no view of the agent's may ever carry it.
SECRET = "private-detail-9f2c"
REPORT = json.dumps({"private_detail": SECRET, "items": [0.25, 0.5]}, indent=2).encode() + b"\n"
QUICK = TaskTool(name="quick", kind="evaluate", description="grade a prefix")


def verifier_with(tmp_path: Path, report: bytes | None = REPORT) -> Path:
    """A verifier's folder as a grade leaves it: a reward, what the agent is shown, and `report`
    as its report.json (none when None)."""
    verifier = tmp_path / "verifier"
    verifier.mkdir(parents=True, exist_ok=True)
    (verifier / "reward.json").write_text('{"valid": 1, "public": 1.5, "private": 1.4}')
    (verifier / "report.txt").write_text("public score: 1.5\n")
    if report is not None:
        (verifier / "report.json").write_bytes(report)
    return verifier


def json_of_size(size: int) -> bytes:
    """A JSON document of exactly `size` bytes that does not compress well (seeded, so the same
    every time): the worst a report can be for the pieces it travels in."""
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/"
    text = "".join(random.Random(7).choices(alphabet, k=size - 2))
    return f'"{text}"'.encode()


def test_a_report_is_read_as_the_grader_wrote_it(tmp_path: Path) -> None:
    """The bytes kept are the grader's own, whitespace and all: a reviewer reads what it wrote."""
    data, why = read_report(verifier_with(tmp_path))

    assert (data, why) == (REPORT, "")
    assert report_note(data) == {
        "kept": True,
        "bytes": len(REPORT),
        "sha256": grading.hashlib.sha256(REPORT).hexdigest(),
    }


@pytest.mark.parametrize(
    ("report", "why"),
    [
        (None, "the grader wrote no report.json"),
        (b"valid: yes, public: 1.5", "report.json is not JSON"),
        (b"\xff\xfe not text", "report.json is not JSON"),
        (b"[" * 100_000, "report.json is not JSON"),
        (json_of_size(MAX_REPORT_BYTES + 1), "report.json is 2,000,001 bytes, over the 2,000,000"),
    ],
    ids=["none", "not JSON", "not text", "nested too deep", "one byte over the limit"],
)
def test_a_report_that_is_missing_or_not_json_or_too_large_is_no_fault(
    tmp_path: Path,
    report: bytes | None,
    why: str,
) -> None:
    """A grader that writes no report, or one that cannot be kept, has still graded: the record
    says there is none and why, nothing is written beside it, and the reward is what it was."""
    verifier = verifier_with(tmp_path, report)
    record_dir = tmp_path / "record"
    record_dir.mkdir()

    note = keep_report(record_dir, verifier)

    assert note["kept"] is False and note["why"].startswith(why)
    assert not (record_dir / "report.json").exists()
    assert grade_result(verifier, "")["reward"] == {"valid": 1.0, "public": 1.5, "private": 1.4}


def test_a_report_at_the_limit_is_kept_whole(tmp_path: Path) -> None:
    report = json_of_size(MAX_REPORT_BYTES)
    record_dir = tmp_path / "record"
    record_dir.mkdir()

    note = keep_report(record_dir, verifier_with(tmp_path, report))

    assert note["kept"] is True and note["bytes"] == MAX_REPORT_BYTES
    assert (record_dir / "report.json").read_bytes() == report


def test_something_else_under_the_reports_name_is_never_followed(tmp_path: Path) -> None:
    """Where a verifier runs under an account of its own its folder is open, so what a grade ran
    can leave a link or a pipe named report.json. The judge reads that name: it must not copy
    the file a link points at into the record, nor wait on a pipe."""
    outside = tmp_path / "judge.env"
    outside.write_text('{"ARX_JUDGE_ADMIN_TOKEN": "admin-token"}')
    not_a_file = "report.json is not a plain file"

    linked = verifier_with(tmp_path / "linked", None)
    (linked / "report.json").symlink_to(outside)
    piped = verifier_with(tmp_path / "piped", None)
    os.mkfifo(piped / "report.json")
    folder = verifier_with(tmp_path / "folder", None)
    (folder / "report.json").mkdir()

    for verifier in (linked, piped, folder):
        assert read_report(verifier) == (None, not_a_file)


def test_a_report_never_changes_the_result_of_a_grade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reward, the end of the output and the shown file are read the same whatever
    report.json holds, and they pack to the same bytes: a report travels apart from them."""
    monkeypatch.setenv("ARX_JUDGE_SHOWN_FILE", "report.txt")
    without = grade_result(verifier_with(tmp_path / "without", None), "verifier output")

    for name, report in (("with", REPORT), ("bad", b"not json"), ("large", json_of_size(400_000))):
        result = grade_result(verifier_with(tmp_path / name, report), "verifier output")

        assert result == without
        assert pack_result(result) == pack_result(without)
    assert SECRET not in json.dumps(without)


def test_the_box_grader_keeps_the_report_beside_the_record_and_opens_the_verifier_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A box judge has the verifier's folder on its own disk. The report is copied out of it to
    the record's folder, where a Modal judge keeps it too. A root verifier leaves that folder
    closed to everyone else, and `arx pull`, which copies as the box's user, stops at a folder it
    cannot enter: so once the grade is over the folder is opened for reading."""
    record_dir = tmp_path / "r1" / "a1" / "s0001"
    verifier = verifier_with(record_dir)
    verifier.chmod(0o700)
    finished = SimpleNamespace(returncode=0, stdout="exited\n", stderr="")
    monkeypatch.setattr(docker_grader.subprocess, "run", lambda command, **kwargs: finished)
    grader = docker_grader.DockerGrader(image="image:1", grade_script="/grade.sh")

    result = grader.check(record_dir, "arx-grade-r1-a1-s0001")

    assert result["reward"] == {"valid": 1.0, "public": 1.5, "private": 1.4}
    assert result["report"] == report_note(REPORT)
    assert (record_dir / "report.json").read_bytes() == REPORT
    assert verifier.stat().st_mode & 0o777 == 0o755


@pytest.mark.parametrize("size", [300, 400_000, MAX_REPORT_BYTES])
def test_a_report_travels_as_a_parcel_of_pieces_and_arrives_as_it_was_written(
    tmp_path: Path,
    size: int,
) -> None:
    """A Modal grading container hands its report out as the items of a queue, which takes an
    item of up to 1 MiB: a note first, then the report compressed, in pieces well under that.
    The largest report that is kept, when it hardly compresses, is four pieces."""
    report = json_of_size(size)
    record_dir = tmp_path / "record"
    record_dir.mkdir()

    parcel = report_parcel(verifier_with(tmp_path, report))
    note = store_report(record_dir, parcel)

    assert json.loads(parcel[0])["pieces"] == len(parcel) - 1 <= 4
    assert all(len(piece) <= REPORT_PIECE_BYTES for piece in parcel[1:])
    assert note == report_note(report)
    assert (record_dir / "report.json").read_bytes() == report


def test_a_parcel_that_did_not_arrive_whole_is_no_report(tmp_path: Path) -> None:
    """Pieces can be lost or changed on the way. Then nothing is written, the record says why,
    and no error is raised: the grade has its reward either way."""
    record_dir = tmp_path / "record"
    record_dir.mkdir()
    parcel = report_parcel(verifier_with(tmp_path, json_of_size(1_600_000)))
    note = json.loads(parcel[0])
    last_byte = bytes([parcel[1][-1] ^ 0xFF])
    changed = [parcel[0], parcel[1][:-1] + last_byte, *parcel[2:]]
    other = [json.dumps({**note, "sha256": "0" * 64}).encode(), *parcel[1:]]

    # A piece that unpacks to twenty times the limit, under a note that says one piece.
    swollen = [json.dumps({**note, "pieces": 1}).encode(), zlib.compress(b"0" * 40_000_000)]
    cases = {
        "no report arrived from the grading container": [],
        "the report did not arrive whole: 2 of its 3 pieces arrived": parcel[:-1],
        "the report did not arrive as it was sent": other,
        "the report could not be read: JSONDecodeError": [b"not a note", *parcel[1:]],
    }

    assert len(parcel) == 4
    for why, damaged in cases.items():
        assert store_report(record_dir, damaged) == {"kept": False, "why": why}
    assert store_report(record_dir, changed)["kept"] is False
    assert store_report(record_dir, swollen) == {
        "kept": False,
        "why": "the report did not arrive as it was sent",
    }
    assert list(record_dir.iterdir()) == []

    without = report_parcel(verifier_with(tmp_path / "none", None))
    assert len(without) == 1
    assert store_report(record_dir, without) == report_note(None, "the grader wrote no report.json")


def test_an_empty_parcel_after_the_report_was_stored_is_answered_from_the_file(
    tmp_path: Path,
) -> None:
    """A judge that restarts between taking a parcel out of the queue and saving the record
    checks the grade again, and finds the queue empty and the report already beside the record."""
    record_dir = tmp_path / "record"
    record_dir.mkdir()
    write_report(record_dir, REPORT)

    assert store_report(record_dir, []) == report_note(REPORT)


def import_modal_app(
    monkeypatch: pytest.MonkeyPatch,
    app_name: str = "arx-judge-local-test",
) -> ModuleType:
    """The judge's Modal module, imported as a deploy of the fixture task imports it."""
    monkeypatch.setenv("ARX_JUDGE_APP", app_name)
    monkeypatch.setenv("ARX_JUDGE_SECRET", app_name)
    monkeypatch.setenv("ARX_TASK_DIR", str(Path(__file__).parent / "fixture_task"))
    monkeypatch.delitem(sys.modules, "arx.judge.modal_app", raising=False)
    modal_app = importlib.import_module("arx.judge.modal_app")
    sys.modules.pop("arx.judge.modal_app")
    return modal_app


def test_the_reports_queue_of_the_longest_judge_name_is_a_name_modal_takes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Modal names are at most 64 characters, and the queue is named after its judge's app. An
    app name is at most 55 (judges.modal_app_name keeps 36 characters of the task's), so the
    queue's fits. Modal checks the name here, when the module is imported, as at a deploy."""
    task = replace(load_task(FIXTURE), name="a-task-with-a-name-much-longer-than-thirty-six")
    app_name = judges.modal_app_name(task)

    modal_app = import_modal_app(monkeypatch, app_name)

    assert len(app_name) == 55
    assert modal_app.reports_queue.name == f"{app_name}-reports"
    assert len(modal_app.reports_queue.name) == 63


def test_the_modal_grader_takes_each_grades_report_out_of_the_queue_under_its_own_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Modal grade's result comes back inline only up to about 8 KiB, so the report waits in
    the reports queue under a key that the server made for that one grade and gave to its call
    alone. When the result is in, the server takes the report out, writes it beside the record
    and empties the partition. The result is the bytes it would be without a report, and one
    grade's key opens no other grade's report."""
    modal_app = import_modal_app(monkeypatch)
    reports = FakeReports()
    results: dict[str, bytes] = {}
    keys: dict[str, str] = {}
    verifier = verifier_with(tmp_path)

    class FakeGrade:
        """Stands in for the grading function: leaves a parcel as send_report does."""

        def spawn(
            self,
            snapshot_name: str,
            env: dict[str, str] | None = None,
            report_key: str | None = None,
        ) -> SimpleNamespace:
            handle = f"fc-{len(keys) + 1}"
            keys[handle] = report_key
            if snapshot_name.endswith("s0001.tar.gz"):
                reports.put_many(report_parcel(verifier), partition=report_key)
            results[handle] = pack_result(grade_result(verifier, "verifier output"))
            return SimpleNamespace(object_id=handle)

    class FakeCall:
        def __init__(self, handle: str) -> None:
            self.handle = handle

        def get(self, timeout: float) -> bytes:
            return results[self.handle]

    monkeypatch.setattr(modal_app, "grade", FakeGrade())
    monkeypatch.setattr(modal_app.modal.FunctionCall, "from_id", FakeCall)
    state = tmp_path / "state"
    grader = modal_app.ModalGrader(state, lambda: None, reports)
    record_dirs = [state / "r1" / "a1" / name for name in ("s0001", "s0002")]
    for record_dir in record_dirs:
        record_dir.mkdir(parents=True)
        (record_dir / "snapshot.tar.gz").write_bytes(b"x")
    with_report, without_report = record_dirs

    first = grader.check(with_report, grader.start(with_report))
    second = grader.check(without_report, grader.start(without_report))

    assert len(set(keys.values())) == 2 and all(len(key) == 32 for key in keys.values())
    assert results["fc-1"] == results["fc-2"]
    assert first["report"] == report_note(REPORT)
    assert (with_report / "report.json").read_bytes() == REPORT
    missing = "no report arrived from the grading container"
    assert second["report"] == {"kept": False, "why": missing}
    assert not (without_report / "report.json").exists()
    first_without_report = {key: value for key, value in first.items() if key != "report"}
    second_without_report = {key: value for key, value in second.items() if key != "report"}
    assert first_without_report == second_without_report
    report_partitions = [partition for partition in reports.cleared if len(partition) == 32]
    assert report_partitions == [keys["fc-1"], keys["fc-2"]]
    assert not any(reports.partitions.values())


def test_a_reports_queue_that_cannot_be_read_costs_the_report_not_the_grade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modal_app = import_modal_app(monkeypatch)

    class BrokenReports(FakeReports):
        def get_many(self, n_values: int, block: bool = True, *, partition: str) -> list[bytes]:
            raise ConnectionError("Modal is away")

    grader = modal_app.ModalGrader(tmp_path, lambda: None, BrokenReports())

    note = grader.collect_report(tmp_path, {"report_key": "k" * 32})

    assert note == {"kept": False, "why": "the reports queue could not be read: ConnectionError"}


class ReportingGrader(FakeGrader):
    """As FakeGrader with a shown file, and when `report` is given it keeps that report beside
    the record and says so in its result, as the box grader and the Modal grader do."""

    def __init__(self, report: bytes | None = None) -> None:
        super().__init__()
        self.report = report

    def check(self, record_dir: Path, handle: str) -> dict | None:
        result = {**super().check(record_dir, handle), "shown_text": "public score: 4.0\n"}
        if self.report is not None:
            write_report(record_dir, self.report)
            result["report"] = report_note(self.report)
        return result


def agent_views(
    state: Path,
    report: bytes | None,
    grader: FakeGrader | None = None,
) -> dict[str, bytes]:
    """The body of every answer the judge gives the agent's token over a run with two
    submissions, a repeat, a cancel that comes too late, choices and a tool call, each by the
    name of its route, graded by `grader` (a ReportingGrader of `report` when None)."""
    settings = JudgeSettings(
        state_dir=state,
        submit_token="submit-token",
        admin_token="admin-token",
        shown_keys=("valid",),
        tools=(QUICK,),
    )
    views: dict[str, bytes] = {}

    def keep(name: str, response: Response) -> dict:
        views[name] = response.content
        return response.json()

    def graded(path: str) -> None:
        for _ in range(100):
            if client.get(path, params=RUN, headers=SUBMIT).json()["status"] == "scored":
                return
            time.sleep(0.05)
        raise AssertionError(f"{path} was never graded")

    grader = grader or ReportingGrader(report)
    with TestClient(create_app(settings, grader)) as client:
        for content in (b"abcd", b"abcdefgh"):
            sent = client.post("/submit", params=RUN, content=content, headers=SUBMIT)
            submitted = keep(f"submit {len(content)}", sent)
            graded(f"/submissions/{submitted['id']}")
        again = client.post("/submit", params=RUN, content=b"abcd", headers=SUBMIT)
        keep("submit again", again)
        listed = client.get("/submissions", params=RUN, headers=SUBMIT)
        keep("list", listed)
        shown = client.get("/submissions/s0001", params=RUN, headers=SUBMIT)
        keep("show", shown)
        late = client.post("/submissions/s0001/cancel", params=RUN, headers=SUBMIT)
        keep("cancel", late)
        chosen = {**RUN, "submission": "s0002", "note": "the larger one"}
        choose = client.post("/choose", params=chosen, headers=SUBMIT)
        keep("choose", choose)
        choice = client.get("/choice", params=RUN, headers=SUBMIT)
        keep("choice", choice)
        tool = client.post("/tools/quick", params=RUN, content=b"abc", headers=SUBMIT)
        keep("tool", tool)
        graded("/tools/calls/t0001")
        tool_calls = client.get("/tools/quick/calls", params=RUN, headers=SUBMIT)
        keep("tool calls", tool_calls)
        tool_call = client.get("/tools/calls/t0001", params=RUN, headers=SUBMIT)
        keep("tool call", tool_call)
        records = client.get("/records", params={"run": "r1"}, headers=ADMIN).json()
    views["the records, for the admin token"] = json.dumps(records).encode()
    return views


def test_a_report_leaves_every_view_of_the_agent_byte_for_byte_as_it_is_without_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A report holds what the agent must not learn (the private part's detail). Every answer
    the judge gives the agent's token is the same bytes for a run whose grades left reports as
    for one whose grades left none, so nothing of a report, not even that there is one, reaches
    the agent. The report is a file beside the record, and the record's JSON holds only a note
    of its size and hash, which the admin token alone reads."""
    monkeypatch.setattr(server, "now", lambda: "2026-01-01T00:00:00Z")

    without = agent_views(tmp_path / "without", None)
    with_reports = agent_views(tmp_path / "with", REPORT)

    admin_only = "the records, for the admin token"
    assert set(without) == set(with_reports) and len(without) == 12
    for route in without:
        if route != admin_only:
            assert with_reports[route] == without[route], route
            assert SECRET.encode() not in with_reports[route]

    note = report_note(REPORT)
    records = json.loads(with_reports[admin_only])
    graded = [*records["records"], *records["calls"]]
    assert [record["id"] for record in graded] == ["s0001", "s0002", "t0001"]
    assert all(record["report"] == note for record in graded)
    assert all("report" not in record for record in json.loads(without[admin_only])["records"])
    assert SECRET not in with_reports[admin_only].decode()
    for record in graded:
        folder = tmp_path / "with" / "r1" / "a1" / record["id"]
        assert (folder / "report.json").read_bytes() == REPORT
        assert SECRET not in (folder / "record.json").read_text()
    assert not list((tmp_path / "without").rglob("report.json"))


def test_no_route_of_the_judge_serves_a_report_file(tmp_path: Path) -> None:
    """The report is read from the judge's state (a box's disk, a Modal volume), never through
    the judge: there is no route that returns it, for either token."""
    settings = JudgeSettings(state_dir=tmp_path, submit_token="submit-token", admin_token="admin")
    app = create_app(settings, ReportingGrader(REPORT))

    paths = sorted({route.path for route in app.routes})

    assert not [path for path in paths if "report" in path]
    with TestClient(app) as client:
        for path in ("/submissions/s0001/report.json", "/records/r1/a1/s0001/report.json"):
            assert client.get(path, params=RUN, headers=ADMIN).status_code == 404


def graded_records(run: str = "r1") -> list[dict]:
    """A run's records as a judge returns them: two with a report kept, one whose grader wrote
    none, a tool call with one, and a record from a judge that kept no reports at all."""
    kept = report_note(REPORT)
    none = report_note(None, "the grader wrote no report.json")
    return [
        {"run": run, "agent": "a1", "id": "s0001", "report": kept},
        {"run": run, "agent": "a1", "id": "s0002", "report": none},
        {"run": run, "agent": "a1", "id": "s0003", "report": kept},
        {"run": run, "agent": "a1", "id": "s0004"},
        {"run": run, "agent": "a1", "id": "t0001", "report": kept},
    ]


def test_a_box_judges_reports_come_from_its_pulled_state(tmp_path: Path) -> None:
    for name in ("s0001", "s0003", "t0001"):
        stored = tmp_path / "judge" / "state" / "r1" / "a1" / name
        stored.mkdir(parents=True)
        (stored / "report.json").write_bytes(REPORT)
    record = {"judge": {"location": "box"}}

    runs.pull_reports(record, graded_records(), tmp_path, settings=None)

    assert (tmp_path / "submissions/a1/s0001/report.json").read_bytes() == REPORT
    assert (tmp_path / "submissions/a1/s0003/report.json").read_bytes() == REPORT
    assert (tmp_path / "tool_calls/a1/t0001/report.json").read_bytes() == REPORT
    assert not (tmp_path / "submissions/a1/s0002").exists()
    assert not (tmp_path / "submissions/a1/s0004").exists()


# The error each missing report printed on the pull that prompted retries (2026-11-20).
RATE_LIMITED = (
    "modal volume get failed: VolumeListFiles rate limit exceeded. Please wait and retry."
)


def test_a_modal_judges_reports_come_from_its_state_volume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Only the records that say a report is kept are asked for, each by its path on the judge's
    volume, all in one pass, and one that is not there is named while the others still arrive."""
    paths = {name: f"/r1/a1/{name}/report.json" for name in ("s0001", "s0003", "t0001")}
    volume = FakeVolume({paths["s0001"]: [REPORT], paths["t0001"]: [REPORT]})
    volume.install(monkeypatch)

    pulled = runs.pull_reports(MODAL_JUDGE, graded_records(), tmp_path, settings=None)

    assert sorted(volume.asked) == sorted(paths.values())
    assert volume.passes == 1
    assert (tmp_path / "submissions/a1/s0001/report.json").read_bytes() == REPORT
    assert (tmp_path / "tool_calls/a1/t0001/report.json").read_bytes() == REPORT
    assert not (tmp_path / "submissions/a1/s0003/report.json").exists()
    assert (pulled.expected, list(pulled.missing)) == (3, ["s0003"])
    assert "s0003: report not pulled: FileNotFoundError" in capsys.readouterr().out


def test_a_rate_limited_report_is_fetched_again_after_a_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Modal's rate limit passes: what hit it is fetched again after a growing, jittered wait,
    and only what hit it."""
    paths = {name: f"/r1/a1/{name}/report.json" for name in ("s0001", "s0003", "t0001")}
    volume = FakeVolume(
        {path: [REPORT] for path in paths.values()},
        errors={paths["s0003"]: [RATE_LIMITED, RATE_LIMITED]},
    ).install(monkeypatch)
    waits: list[float] = []
    monkeypatch.setattr(judges.time, "sleep", waits.append)

    pulled = runs.pull_reports(MODAL_JUDGE, graded_records(), tmp_path, settings=None)

    assert pulled.missing == {}
    assert volume.passes == 3
    assert volume.asked.count(paths["s0003"]) == 3
    assert volume.asked.count(paths["s0001"]) == 1
    assert (tmp_path / "submissions/a1/s0003/report.json").read_bytes() == REPORT
    assert len(waits) == 2
    assert 1.0 <= waits[0] <= 2.0 and 2.0 <= waits[1] <= 4.0


def test_reports_already_pulled_intact_are_not_fetched_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A report here with its record's size and sha256 is left as it is; one that is not (cut
    short by an earlier pull) is fetched again."""
    good = tmp_path / "submissions/a1/s0001/report.json"
    good.parent.mkdir(parents=True)
    good.write_bytes(REPORT)
    cut = tmp_path / "tool_calls/a1/t0001/report.json"
    cut.parent.mkdir(parents=True)
    cut.write_bytes(REPORT[:10])
    paths = {name: f"/r1/a1/{name}/report.json" for name in ("s0001", "s0003", "t0001")}
    volume = FakeVolume({path: [REPORT] for path in paths.values()}).install(monkeypatch)

    pulled = runs.pull_reports(MODAL_JUDGE, graded_records(), tmp_path, settings=None)

    assert sorted(volume.asked) == [paths["s0003"], paths["t0001"]]
    assert (pulled.expected, pulled.already_here, pulled.missing) == (3, 1, {})
    assert cut.read_bytes() == REPORT
    assert "reports: 3 of 3 pulled (1 already here)" == pulled.summary()


def test_a_report_that_cannot_be_had_fails_the_pull(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An error that does not pass (the file is gone) is not tried again, and one that keeps
    passing is tried until FETCH_RETRY_TOTAL_SECONDS are spent. Either way the pull names it,
    says how many of how many arrived, and fails, so a partial pull never looks complete."""
    paths = {name: f"/r1/a1/{name}/report.json" for name in ("s0001", "s0003", "t0001")}
    volume = FakeVolume(
        {paths["s0001"]: [REPORT]},
        errors={paths["t0001"]: [RATE_LIMITED] * 100},
    ).install(monkeypatch)
    clock = [0.0]
    monkeypatch.setattr(judges.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        judges.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )

    pulled = runs.pull_reports(MODAL_JUDGE, graded_records(), tmp_path, settings=None)

    assert volume.asked.count(paths["s0003"]) == 1
    assert 3 < volume.asked.count(paths["t0001"]) < 100
    assert clock[0] <= judges.FETCH_RETRY_TOTAL_SECONDS
    assert pulled.missing == {
        "s0003": f"FileNotFoundError: {paths['s0003']}",
        "t0001": RATE_LIMITED,
    }
    with pytest.raises(RuntimeError, match="2 of the files the run's records say exist"):
        runs.report_pulls([pulled], tmp_path)
    assert "reports: 1 of 3 pulled; missing s0003, t0001" in capsys.readouterr().out


def test_the_rate_limit_and_passing_failures_are_told_from_lasting_ones() -> None:
    assert judges.passing_modal_error(RATE_LIMITED)
    assert judges.passing_modal_error("ConnectionError: Deadline exceeded")
    assert not judges.passing_modal_error("FileNotFoundError: /r1/a1/s0001/report.json")
    assert not judges.passing_modal_error("FileNotFoundError: /connection-timeout-1120/report.json")
    assert not judges.passing_modal_error("PermissionError: [Errno 13] Permission denied")


def test_stopping_a_modal_judge_removes_its_reports_queue_when_it_has_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The queue only ever holds the reports of grades in flight, so it goes with the app. A
    judge from before reports were kept has none, and stopping it still works."""
    asked: list[tuple[str, ...]] = []

    def fake_modal(
        settings: object,
        *args: str,
        extra_env: dict[str, str] | None = None,
    ) -> str:
        asked.append(args)
        if args[0] == "queue":
            raise RuntimeError("modal queue delete failed: no such queue")
        return ""

    monkeypatch.setattr(judges, "_modal", fake_modal)

    judges.stop_modal_judge("arx-judge-x", settings=None)

    assert asked == [
        ("app", "stop", "arx-judge-x", "--yes"),
        ("queue", "delete", "arx-judge-x-reports", "--yes"),
    ]
