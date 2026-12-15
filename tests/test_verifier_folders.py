"""A grade's verifier folder (everything its grader wrote to /logs/verifier): kept whole by a box
judge, packed and sent through the reports queue by a Modal grade, kept beside the record whether
the grade gave a reward or failed, never shown to the agent, and pulled to the same verifier/
folder from either judge."""

import hashlib
import io
import json
import os
import random
import tarfile
from pathlib import Path
from types import SimpleNamespace

import modal
import pytest
from fastapi.testclient import TestClient

from arx import runs
from arx.judge import docker_grader, grading, server
from arx.judge.grading import (
    VERIFIER_ARCHIVE,
    GradeError,
    keep_verifier,
    pack_verifier,
    store_verifier,
    verifier_parcel,
    verifier_partition,
)
from arx.judge.server import JudgeSettings, create_app
from tests.test_judge_server import RUN, SUBMIT, FakeGrader, FakeReports
from tests.test_pull_snapshots import MODAL_JUDGE, FakeVolume, snapshot_bytes
from tests.test_reports import REPORT, agent_views, import_modal_app, verifier_with

# What only the verifier's folder holds: no view of the agent's may ever carry it.
SECRET_OUTPUT = "private-generation-7c1e"


def noise(size: int, seed: int = 3) -> bytes:
    """Bytes that do not compress (seeded, so the same every time)."""
    return random.Random(seed).randbytes(size)


def outputs_folder(root: Path) -> Path:
    """A verifier's folder as a grader of the generating tasks leaves it: its reward and report,
    a gzipped file of generations, a nested folder of screenshots, a link a grade could have
    left to a file of the judge's, and a pipe."""
    verifier = verifier_with(root)
    (verifier / "outputs.jsonl").write_text(json.dumps({"generation": SECRET_OUTPUT}) + "\n")
    shots = verifier / "evaluation" / "batch_000"
    shots.mkdir(parents=True)
    (shots / "image_001.png").write_bytes(noise(30_000))
    (shots / "actions.jsonl").write_text('{"action": "click"}\n' * 200)
    outside = root / "judge.env"
    outside.write_text("ARX_JUDGE_ADMIN_TOKEN=admin-token\n")
    (verifier / "env.txt").symlink_to(outside)
    os.mkfifo(verifier / "pipe")
    return verifier


def plain_files(folder: Path) -> dict[str, bytes]:
    """Every plain file under `folder` by its path relative to it."""
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file() and not path.is_symlink()
    }


def send_through_queue(verifier: Path, work: Path, reports: FakeReports, key: str) -> dict:
    """What send_verifier does in a grading container: pack the folder and put its parcel in the
    reports queue under the grade's key. Returns the note it packed."""
    archive = work / "verifier.tar.gz"
    note = pack_verifier(verifier, archive)
    for index, items in verifier_parcel(note, archive):
        reports.put_many(items, partition=verifier_partition(key, index))
    return note


def test_a_packed_folder_holds_every_plain_file_and_names_what_it_left_out(
    tmp_path: Path,
) -> None:
    """The archive holds the folder's plain files byte for byte, nested folders and all. A link
    is never followed (the judge's own files stay where they are) and a pipe is never waited on:
    both are left out, and the note names them."""
    verifier = outputs_folder(tmp_path)
    archive = tmp_path / "verifier.tar.gz"

    note = pack_verifier(verifier, archive)
    runs.unpack_verifier(archive, tmp_path / "unpacked")

    expected = plain_files(verifier)
    assert plain_files(tmp_path / "unpacked") == expected
    assert note["kept"] is True
    assert note["files"] == len(expected)
    assert note["bytes"] == sum(len(data) for data in expected.values())
    assert note["packed_bytes"] == archive.stat().st_size
    assert note["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert note["omitted_files"] == 2
    assert {entry["path"]: entry["why"] for entry in note["omitted"]} == {
        "env.txt": "not a plain file",
        "pipe": "not a plain file",
    }
    assert b"admin-token" not in archive.read_bytes()


def test_a_folder_over_the_packed_limit_is_kept_in_part_and_says_what_was_left_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The archive never passes MAX_VERIFIER_PACKED_BYTES. Files go in from the smallest, and one
    that would take the archive past the limit is cut off at its start and left out, while a
    smaller file after it still goes in (a large one that compresses well fits after one that
    did not). The grade is never failed for it: the note says what was kept and what was not."""
    limit = 200_000
    monkeypatch.setattr(grading, "MAX_VERIFIER_PACKED_BYTES", limit)
    verifier = tmp_path / "verifier"
    verifier.mkdir()
    (verifier / "reward.json").write_text('{"valid": 1}')
    (verifier / "a-noise.bin").write_bytes(noise(150_000))
    (verifier / "b-noise.bin").write_bytes(noise(160_000, seed=4))
    (verifier / "c-zeros.bin").write_bytes(bytes(1_000_000))
    archive = tmp_path / "verifier.tar.gz"

    note = pack_verifier(verifier, archive)
    runs.unpack_verifier(archive, tmp_path / "unpacked")

    assert archive.stat().st_size <= limit
    kept = plain_files(tmp_path / "unpacked")
    assert sorted(kept) == ["a-noise.bin", "c-zeros.bin", "reward.json"]
    assert kept["c-zeros.bin"] == bytes(1_000_000)
    assert note["files"] == 3 and note["omitted_files"] == 1
    assert note["omitted_bytes"] == 160_000
    assert note["omitted"] == [
        {
            "path": "b-noise.bin",
            "bytes": 160_000,
            "why": "past the 200,000 packed bytes a grade keeps",
        },
    ]


def test_a_folder_past_the_read_and_file_limits_is_kept_in_part(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(grading, "MAX_VERIFIER_READ_BYTES", 5_000)
    monkeypatch.setattr(grading, "MAX_VERIFIER_FILES", 3)
    monkeypatch.setattr(grading, "LISTED_OMISSIONS", 2)
    verifier = tmp_path / "verifier"
    verifier.mkdir()
    for index in range(5):
        (verifier / f"small-{index}.txt").write_text("x" * 10)
    (verifier / "large.txt").write_text("y" * 6_000)

    note = pack_verifier(verifier, tmp_path / "verifier.tar.gz")

    assert note["files"] == 3
    assert note["omitted_files"] == 3 and len(note["omitted"]) == 2
    assert note["omitted"][0]["why"] == "past the 3 files a grade keeps"


def test_a_grade_without_a_verifier_folder_says_so(tmp_path: Path) -> None:
    archive = tmp_path / "verifier.tar.gz"

    note = pack_verifier(tmp_path / "none", archive)
    parcel = list(verifier_parcel(note, archive))

    assert note == {"kept": False, "why": "the grade left no verifier folder"}
    assert parcel == [(0, [json.dumps(note).encode()])]
    assert store_verifier(tmp_path, parcel[0][1], []) == note


def test_a_packed_folder_travels_in_partitions_a_queue_takes_and_arrives_as_it_was_sent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Modal's queue takes items of up to 1 MiB and partitions of up to 64 MiB, so the archive
    goes in pieces, VERIFIER_PIECES_PER_PARTITION to a partition under the grade's key. Here the
    pieces are made small, so a small folder spans several partitions, as a large one does. The
    web server takes them out in order, keeps the archive beside the record, and empties every
    partition."""
    monkeypatch.setattr(grading, "VERIFIER_PIECE_BYTES", 2048)
    monkeypatch.setattr(grading, "VERIFIER_PIECES_PER_PARTITION", 5)
    monkeypatch.setattr(grading, "VERIFIER_PARTITIONS", 6)
    modal_app = import_modal_app(monkeypatch)
    verifier = outputs_folder(tmp_path / "grade")
    reports = FakeReports()
    key = "k" * 32
    record_dir = tmp_path / "record"
    record_dir.mkdir()

    sent = send_through_queue(verifier, tmp_path, reports, key)
    sizes = {partition: len(items) for partition, items in reports.partitions.items()}
    grader = modal_app.ModalGrader(tmp_path / "state", lambda: None, reports)
    note = grader.collect_verifier(record_dir, {"report_key": key})
    runs.unpack_verifier(record_dir / VERIFIER_ARCHIVE, tmp_path / "unpacked")

    pieces = -(-sent["packed_bytes"] // 2048)
    assert len(sizes) == -(-pieces // 5) >= 3
    assert sizes[verifier_partition(key, 0)] == 5 + 1
    assert all(count <= 5 for name, count in sizes.items() if not name.endswith("-0"))
    assert note == sent
    assert plain_files(tmp_path / "unpacked") == plain_files(verifier)
    assert sorted(reports.cleared) == sorted(verifier_partition(key, index) for index in range(6))
    assert not any(reports.partitions.values())


def test_a_packed_folder_that_did_not_arrive_whole_is_not_kept(tmp_path: Path) -> None:
    """Pieces can be lost or changed on the way, and whatever the grade ran could have written
    the note. Nothing is kept unless the archive has the size and hash the note gave, nothing
    more than that size is ever read, and the record says why."""
    verifier = outputs_folder(tmp_path / "grade")
    archive = tmp_path / "verifier.tar.gz"
    note = pack_verifier(verifier, archive)
    data = archive.read_bytes()
    first = [json.dumps(note).encode()]
    record_dir = tmp_path / "record"
    record_dir.mkdir()
    changed = data[:-1] + bytes([data[-1] ^ 0xFF])
    endless = (b"0" * 1024 for _ in range(10**9))
    cases = {
        "the verifier folder did not arrive as it was sent": [
            (first, [data[:-10]]),
            (first, [changed]),
            (first, [data, b"more"]),
            (first, endless),
        ],
        "the verifier folder could not be read: JSONDecodeError": [([b"not a note"], [data])],
        "no verifier folder arrived from the grading container": [([], [])],
    }

    for why, parcels in cases.items():
        for note_items, pieces in parcels:
            assert store_verifier(record_dir, note_items, pieces) == {"kept": False, "why": why}
    assert list(record_dir.iterdir()) == []


def test_an_empty_parcel_after_the_folder_was_stored_is_answered_from_the_file(
    tmp_path: Path,
) -> None:
    verifier = outputs_folder(tmp_path / "grade")
    archive = tmp_path / "verifier.tar.gz"
    note = pack_verifier(verifier, archive)
    record_dir = tmp_path / "record"
    record_dir.mkdir()
    store_verifier(record_dir, [json.dumps(note).encode()], [archive.read_bytes()])

    again = store_verifier(record_dir, [], [])

    assert again == {"kept": True, "packed_bytes": note["packed_bytes"], "sha256": note["sha256"]}


def test_a_note_from_a_grading_container_is_cut_to_what_a_record_keeps(tmp_path: Path) -> None:
    """The note is written in the grading container, so a record takes only its known fields,
    as numbers and short text, and at most LISTED_OMISSIONS names of what was left out."""
    archive = tmp_path / "verifier.tar.gz"
    note = pack_verifier(outputs_folder(tmp_path / "grade"), archive)
    swollen = {
        **note,
        "extra": "x" * 100_000,
        "omitted": [{"path": "p" * 5000, "bytes": 1, "why": "w" * 5000}] * 1000,
    }
    record_dir = tmp_path / "record"
    record_dir.mkdir()

    kept = store_verifier(record_dir, [json.dumps(swollen).encode()], [archive.read_bytes()])

    assert "extra" not in kept
    assert len(kept["omitted"]) == grading.LISTED_OMISSIONS
    assert len(json.dumps(kept)) < 60_000


def test_an_archive_that_holds_more_than_plain_files_is_not_unpacked(tmp_path: Path) -> None:
    """A pull unpacks an archive made in a grading container, where whatever the grade ran could
    have replaced it: a link or a path outside the folder is refused before anything is written."""
    for name, member in {
        "link": tarfile.TarInfo("evil"),
        "outside": tarfile.TarInfo("../outside.txt"),
    }.items():
        archive = tmp_path / f"{name}.tar.gz"
        with tarfile.open(archive, "w:gz") as packed:
            if name == "link":
                member.type = tarfile.SYMTYPE
                member.linkname = "/etc/passwd"
                packed.addfile(member)
            else:
                member.size = 2
                packed.addfile(member, io.BytesIO(b"hi"))

        with pytest.raises((RuntimeError, tarfile.TarError)):
            runs.unpack_verifier(archive, tmp_path / name / "verifier")
    assert not (tmp_path / "outside.txt").exists()


def test_a_modal_grade_sends_its_report_and_folder_even_when_it_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`grade` sends what the grader wrote whether the grade gave a reward or failed: a grade
    that failed part way keeps its report and outputs for whoever reads the run. The failure is
    the call's result, not an error of the call, which is left to Modal's own faults."""
    modal_app = import_modal_app(monkeypatch)
    verifier = outputs_folder(tmp_path)
    reports = FakeReports()

    def failing_grade(*args: object) -> dict:
        raise GradeError("the verifier wrote no reward.json or reward.txt")

    monkeypatch.setattr(modal_app, "VERIFIER_DIR", verifier)
    monkeypatch.setattr(modal_app, "reports_queue", reports)
    monkeypatch.setattr(modal_app, "grading_volume", SimpleNamespace(reload=lambda: None))
    monkeypatch.setattr(grading, "grade_here", failing_grade)
    monkeypatch.setattr(grading, "snapshot_path", lambda directory, name: tmp_path / name)
    monkeypatch.setattr(grading, "close_host_files", lambda root: [])

    result = grading.unpack_result(modal_app.grade.local("r1/a1/s0001.tar.gz", None, "k" * 32))

    attempt = result.pop("attempt")
    assert result == {"error": "the verifier wrote no reward.json or reward.txt"}
    key = modal_app.attempt_key("k" * 32, attempt)
    assert reports.partitions[key][1:]
    first = reports.partitions[verifier_partition(key, 0)][0]
    assert json.loads(first)["files"] == len(plain_files(verifier))


def test_a_failed_modal_grade_keeps_its_report_and_folder_beside_the_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the grade's call raised, the web server still takes what it sent out of the queue,
    keeps it beside the record and raises the error with the two notes, for the record."""
    modal_app = import_modal_app(monkeypatch)
    verifier = outputs_folder(tmp_path / "grade")
    reports = FakeReports()
    key = "k" * 32
    reports.put_many(grading.report_parcel(verifier), partition=key)
    send_through_queue(verifier, tmp_path, reports, key)

    class FailedCall:
        def __init__(self, handle: str) -> None:
            self.handle = handle

        def get(self, timeout: float) -> bytes:
            raise GradeError("the verifier wrote no reward.json or reward.txt")

    monkeypatch.setattr(modal_app.modal.FunctionCall, "from_id", FailedCall)
    state = tmp_path / "state"
    record_dir = state / "r1" / "a1" / "s0001"
    record_dir.mkdir(parents=True)
    host = {"call": "fc-1", "snapshot": "", "env": None, "tries": 1, "hosts": []}
    (record_dir / "grade_call.json").write_text(json.dumps({**host, "report_key": key}))
    grader = modal_app.ModalGrader(state, lambda: None, reports)

    with pytest.raises(GradeError, match="no reward.json") as raised:
        grader.check(record_dir, "fc-1")

    assert raised.value.kept["report"] == grading.report_note(REPORT)
    assert raised.value.kept["verifier"]["files"] == len(plain_files(verifier))
    assert (record_dir / "report.json").read_bytes() == REPORT
    assert (record_dir / VERIFIER_ARCHIVE).is_file()
    assert not any(reports.partitions.values())


def test_a_grade_modal_started_again_keeps_the_report_of_the_container_that_finished(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Modal lost the grade's first container, which sent what it had as it ended (no report,
    a folder without one), and ran the grade again in a second container that finished. Each
    sends under an attempt of its own, so the record keeps the second's report and folder, and
    every partition of both is emptied. Nine wave-2 grades lost theirs when both shared one key.
    A call that ended with no result reads the last container that said it started."""
    modal_app = import_modal_app(monkeypatch)
    reports = FakeReports()
    key = "k" * 32
    lost = verifier_with(tmp_path / "lost", report=None)
    finished = outputs_folder(tmp_path / "finished")
    grades = {lost: GradeError("the container was preempted"), finished: None}

    def grade_in(verifier: Path) -> bytes:
        """One container of the grade, leaving its outputs in `verifier`."""

        def graded(*args: object) -> dict:
            if grades[verifier] is not None:
                raise grades[verifier]
            return grading.grade_result(verifier, "verifier output")

        monkeypatch.setattr(modal_app, "VERIFIER_DIR", verifier)
        monkeypatch.setattr(grading, "grade_here", graded)
        return modal_app.grade.local("r1/a1/s0001.tar.gz", None, key)

    monkeypatch.setattr(modal_app, "reports_queue", reports)
    monkeypatch.setattr(modal_app, "grading_volume", SimpleNamespace(reload=lambda: None))
    monkeypatch.setattr(grading, "snapshot_path", lambda directory, name: tmp_path / name)
    monkeypatch.setattr(grading, "close_host_files", lambda root: [])
    grade_in(lost)
    result = grade_in(finished)
    call_results = {"fc-1": result}

    class Call:
        def __init__(self, handle: str) -> None:
            self.handle = handle

        def get(self, timeout: float) -> bytes:
            answer = call_results[self.handle]
            if isinstance(answer, BaseException):
                raise answer
            return answer

    monkeypatch.setattr(modal_app.modal.FunctionCall, "from_id", Call)
    state = tmp_path / "state"
    record_dir = state / "r1" / "a1" / "s0001"
    record_dir.mkdir(parents=True)
    host = {"call": "fc-1", "snapshot": "", "env": None, "tries": 1, "hosts": []}
    (record_dir / "grade_call.json").write_text(json.dumps({**host, "report_key": key}))
    grader = modal_app.ModalGrader(state, lambda: None, reports)

    graded = grader.check(record_dir, "fc-1")

    assert graded["reward"]["public"] == 1.5 and "attempt" not in graded
    assert graded["report"] == grading.report_note(REPORT)
    assert graded["verifier"]["files"] == len(plain_files(finished))
    assert (record_dir / "report.json").read_bytes() == REPORT
    assert not any(reports.partitions.values())

    # The same two containers, and a call that then ended with no result: the second's outputs.
    again = state / "r1" / "a1" / "s0002"
    again.mkdir()
    grade_in(lost)
    grade_in(finished)
    call_results["fc-2"] = modal.exception.RemoteError("the input failed")
    (again / "grade_call.json").write_text(json.dumps({**host, "call": "fc-2", "report_key": key}))

    with pytest.raises(GradeError, match="the input failed") as raised:
        grader.check(again, "fc-2")

    assert raised.value.kept["report"] == grading.report_note(REPORT)
    assert not any(reports.partitions.values())


def test_a_failed_box_grade_keeps_its_report_and_notes_its_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record_dir = tmp_path / "r1" / "a1" / "s0001"
    verifier = outputs_folder(record_dir)
    (verifier / "reward.json").unlink()
    finished = SimpleNamespace(returncode=0, stdout="exited\n", stderr="")
    monkeypatch.setattr(docker_grader.subprocess, "run", lambda command, **kwargs: finished)
    grader = docker_grader.DockerGrader(image="image:1", grade_script="/grade.sh")

    with pytest.raises(GradeError, match="no reward.json") as raised:
        grader.check(record_dir, "arx-grade-r1-a1-s0001")

    assert raised.value.kept["report"] == grading.report_note(REPORT)
    assert raised.value.kept["verifier"] == keep_verifier(verifier)
    assert raised.value.kept["verifier"]["omitted_files"] == 2
    assert (record_dir / "report.json").read_bytes() == REPORT


class FailingGrader(FakeGrader):
    """Fails every grade the way a grader that keeps its outputs does: with their notes."""

    def check(self, record_dir: Path, handle: str) -> dict | None:
        kept = {
            "report": grading.report_note(REPORT),
            "verifier": {"kept": True, "files": 4, "bytes": 1234},
        }
        raise GradeError("the verifier wrote no reward.json or reward.txt", kept=kept)


def test_the_server_records_a_failed_grade_with_what_it_kept(tmp_path: Path) -> None:
    settings = JudgeSettings(state_dir=tmp_path, submit_token="submit-token", admin_token="admin")

    with TestClient(create_app(settings, FailingGrader())) as client:
        client.post("/submit", params=RUN, content=b"abcd", headers=SUBMIT)
        for _ in range(100):
            shown = client.get("/submissions/s0001", params=RUN, headers=SUBMIT).json()
            if shown["status"] == "failed":
                break

    record = json.loads((tmp_path / "r1" / "a1" / "s0001" / "record.json").read_text())
    assert record["status"] == "failed"
    assert record["error"].startswith("the verifier wrote no reward.json")
    assert record["report"] == grading.report_note(REPORT)
    assert record["verifier"] == {"kept": True, "files": 4, "bytes": 1234}
    assert "verifier" not in shown and "report" not in shown


class OutputsGrader(FakeGrader):
    """As tests.test_reports.ReportingGrader, with a verifier folder kept beside every record
    and noted in the result, as both judges do."""

    def check(self, record_dir: Path, handle: str) -> dict | None:
        result = {**super().check(record_dir, handle), "shown_text": "public score: 4.0\n"}
        verifier = outputs_folder(record_dir / "grade")
        note = pack_verifier(verifier, record_dir / VERIFIER_ARCHIVE)
        return {**result, "verifier": note}


def test_a_verifier_folder_leaves_every_view_of_the_agent_byte_for_byte_as_it_is_without_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The folder holds the submission's outputs on the private part. Every answer the judge
    gives the agent's token is the same bytes for a run whose grades kept folders as for one
    whose grades kept none; only the admin token's records carry the note."""
    monkeypatch.setattr(server, "now", lambda: "2026-01-01T00:00:00Z")

    without = agent_views(tmp_path / "without", None)
    with_outputs = agent_views(tmp_path / "with", None, OutputsGrader())

    admin_only = "the records, for the admin token"
    for route in without:
        if route != admin_only:
            assert with_outputs[route] == without[route], route
            assert SECRET_OUTPUT.encode() not in with_outputs[route]
    records = json.loads(with_outputs[admin_only])
    assert all(record["verifier"]["kept"] for record in records["records"])
    assert SECRET_OUTPUT not in with_outputs[admin_only].decode()


def graded(run: str = "r1") -> list[dict]:
    """A run's graded records: a submission and a tool call whose folders are kept, a submission
    whose grade sent none, and a record from a judge that kept no folders."""
    return [
        {"run": run, "agent": "a1", "id": "s0001"},
        {"run": run, "agent": "a1", "id": "s0002", "verifier": {"kept": False, "why": "none"}},
        {"run": run, "agent": "a1", "id": "s0003"},
        {"run": run, "agent": "a1", "id": "t0001"},
    ]


def test_box_and_modal_judges_pull_the_same_verifier_folders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A box judge's folder comes from its pulled state and a Modal judge's archive from its
    volume, checked against the record's sha256 (fetched again when a copy is wrong) and
    unpacked. Both pulls hold the same files: the folder's plain files, beside report.json."""
    box_local, modal_local = tmp_path / "box", tmp_path / "modal"
    archives: dict[str, bytes] = {}
    notes: dict[str, dict] = {}
    for name in ("s0001", "t0001"):
        stored = box_local / "judge" / "state" / "r1" / "a1" / name
        verifier = outputs_folder(stored)
        archive = tmp_path / f"{name}.tar.gz"
        notes[name] = pack_verifier(verifier, archive)
        archives[name] = archive.read_bytes()
    box_records = graded()
    modal_records = [
        {**item, "verifier": notes[item["id"]]} if item["id"] in notes else item
        for item in graded()
    ]
    # The first copy of s0001 has a block left zeros, as `modal volume get` was seen to leave.
    first = archives["s0001"][:100] + bytes(len(archives["s0001"]) - 100)
    volume = FakeVolume(
        {
            "/r1/a1/s0001/verifier.tar.gz": [first, archives["s0001"]],
            "/r1/a1/t0001/verifier.tar.gz": [archives["t0001"]],
        }
    ).install(monkeypatch)

    runs.pull_verifier_folders({"judge": {"location": "box"}}, box_records, box_local, None)
    pulled = runs.pull_verifier_folders(MODAL_JUDGE, modal_records, modal_local, None)

    for folder in ("submissions/a1/s0001", "tool_calls/a1/t0001"):
        box_files = plain_files(box_local / folder / "verifier")
        assert box_files and plain_files(modal_local / folder / "verifier") == box_files
        assert not (modal_local / folder / VERIFIER_ARCHIVE).exists()
    assert sorted(volume.asked) == [
        "/r1/a1/s0001/verifier.tar.gz",
        "/r1/a1/s0001/verifier.tar.gz",
        "/r1/a1/t0001/verifier.tar.gz",
    ]
    assert (pulled.expected, pulled.missing) == (2, {})
    assert not (modal_local / "submissions/a1/s0002").exists()
    assert not (modal_local / "submissions/a1/s0003").exists()

    # A second pull finds both folders here as their records describe and fetches nothing; one
    # left short (a file gone) is fetched again.
    volume.asked.clear()
    (modal_local / "tool_calls/a1/t0001/verifier/outputs.jsonl").unlink()
    again = runs.pull_verifier_folders(MODAL_JUDGE, modal_records, modal_local, None)

    assert volume.asked == ["/r1/a1/t0001/verifier.tar.gz"]
    assert (again.expected, again.already_here, again.missing) == (2, 1, {})
    assert plain_files(modal_local / "tool_calls/a1/t0001/verifier") == plain_files(
        box_local / "tool_calls/a1/t0001/verifier"
    )


def test_tool_call_snapshots_are_pulled_beside_their_reports(tmp_path: Path) -> None:
    """`--snapshots` takes tool calls too (a hutter or manifold "quick" call), into tool_calls/."""
    for name in ("s0001", "t0001"):
        stored = tmp_path / "judge/state/r1/a1" / name
        stored.mkdir(parents=True)
        (stored / "snapshot.tar.gz").write_bytes(snapshot_bytes({"app/x.py": name.encode()}))
    records = [{"run": "r1", "agent": "a1", "id": name} for name in ("s0001", "t0001")]

    runs.pull_snapshots({"judge": {"location": "box"}}, records, tmp_path, settings=None)

    assert (tmp_path / "submissions/a1/s0001/files/app/x.py").read_bytes() == b"s0001"
    assert (tmp_path / "tool_calls/a1/t0001/files/app/x.py").read_bytes() == b"t0001"
