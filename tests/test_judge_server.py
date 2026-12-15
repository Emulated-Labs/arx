import hashlib
import importlib
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from arx.judge.server import JudgeSettings, RecordStore, create_app

SUBMIT = {"Authorization": "Bearer submit-token"}
ADMIN = {"Authorization": "Bearer admin-token"}
RUN = {"run": "r1", "agent": "a1"}


class FakeGrader:
    """Finishes every grade on its first check; the reward depends on the snapshot's bytes."""

    def __init__(self) -> None:
        self.started: dict[str, dict[str, str] | None] = {}
        self.cancelled: list[str] = []

    def start(self, record_dir: Path, env: dict[str, str] | None = None) -> str:
        self.started[record_dir.name] = env
        return record_dir.name

    def check(self, record_dir: Path, handle: str) -> dict | None:
        size = (record_dir / "snapshot.tar.gz").stat().st_size
        return {"reward": {"public": float(size), "private": size / 2, "valid": 1}}

    def cancel(self, record_dir: Path, handle: str) -> None:
        self.cancelled.append(handle)


class FakeReports:
    """Stands in for a Modal judge's reports queue: partitions of items, emptied by a read."""

    def __init__(self) -> None:
        self.partitions: dict[str, list[bytes]] = {}
        self.cleared: list[str] = []

    def put_many(self, items: list[bytes], *, partition: str) -> None:
        self.partitions.setdefault(partition, []).extend(items)

    def get_many(self, n_values: int, block: bool = True, *, partition: str) -> list[bytes]:
        items = self.partitions.get(partition, [])
        self.partitions[partition] = items[n_values:]
        return items[:n_values]

    def clear(self, *, partition: str) -> None:
        self.cleared.append(partition)
        self.partitions.pop(partition, None)


def make_client(
    tmp_path: Path,
    max_grades: int = 0,
    shown_keys: tuple[str, ...] = (),
) -> TestClient:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        max_grades=max_grades,
        shown_keys=shown_keys,
    )
    return TestClient(create_app(settings, FakeGrader()))


def wait_until_graded(client: TestClient, submission_id: str) -> dict:
    for _ in range(50):
        record = client.get(f"/submissions/{submission_id}", params=RUN, headers=SUBMIT).json()
        if record["status"] in ("scored", "invalid", "failed"):
            return record
        time.sleep(0.2)
    raise AssertionError("never graded")


def test_agent_sees_public_score_only(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        submitted = client.post("/submit", params=RUN, content=b"abcd", headers=SUBMIT).json()
        record = wait_until_graded(client, submitted["id"])

        assert record["public"] == 4.0
        assert "private" not in record and "reward" not in record

        records = client.get("/records", params={"run": "r1"}, headers=ADMIN).json()["records"]
        assert records[0]["reward"]["private"] == 2.0


class TimedGrader(FakeGrader):
    """A grader that says how long the grade ran and how many hosts it was started on, as a
    Modal judge's does."""

    TIMING = {"grade_seconds": 311.2, "host_tries": 3, "hosts_refused": ["Intel", "Intel"]}

    def check(self, record_dir: Path, handle: str) -> dict | None:
        result = super().check(record_dir, handle)
        return {**result, "timing": dict(self.TIMING)}


def test_a_grades_timing_is_kept_in_its_record_and_shown_to_no_agent(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
    )
    with TestClient(create_app(settings, TimedGrader())) as client:
        submitted = client.post("/submit", params=RUN, content=b"abcd", headers=SUBMIT).json()
        shown = wait_until_graded(client, submitted["id"])
        listed = client.get("/submissions", params=RUN, headers=SUBMIT).json()
        records = client.get("/records", params={"run": "r1"}, headers=ADMIN).json()["records"]

    # Where the time between a submit and its score went is for whoever reads the run. The
    # agent's views are a fixed list of fields, and this is not one of them.
    assert records[0]["timing"] == TimedGrader.TIMING
    assert records[0]["reward"] == {"public": 4.0, "private": 2.0, "valid": 1}
    assert "timing" not in shown
    assert "timing" not in json.dumps(listed)


def test_agent_sees_the_keys_the_task_shows(tmp_path: Path) -> None:
    with make_client(tmp_path, shown_keys=("valid", "missing")) as client:
        submitted = client.post("/submit", params=RUN, content=b"abcd", headers=SUBMIT).json()
        record = wait_until_graded(client, submitted["id"])

        assert record["shown"] == {"valid": 1.0}
        assert "private" not in record["shown"]


def test_tokens_are_checked(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        wrong = {"Authorization": "Bearer nope"}
        assert client.post("/submit", params=RUN, content=b"x", headers=wrong).status_code == 401
        assert client.get("/records", headers=SUBMIT).status_code == 401


def test_identical_submission_is_not_graded_again(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        first = client.post("/submit", params=RUN, content=b"same", headers=SUBMIT).json()
        second = client.post("/submit", params=RUN, content=b"same", headers=SUBMIT).json()

        assert second["duplicate"] is True
        assert second["id"] == first["id"]


def test_grade_limit(tmp_path: Path) -> None:
    with make_client(tmp_path, max_grades=1) as client:
        client.post("/submit", params=RUN, content=b"one", headers=SUBMIT)
        refused = client.post("/submit", params=RUN, content=b"two", headers=SUBMIT)

        assert refused.status_code == 429


class GatedGrader(FakeGrader):
    """As FakeGrader, but a snapshot starting with "bad" fails its gate."""

    def check(self, record_dir: Path, handle: str) -> dict | None:
        result = super().check(record_dir, handle)
        failed = (record_dir / "snapshot.tar.gz").read_bytes().startswith(b"bad")
        result["reward"]["gate_agreement"] = 0 if failed else 1
        return result


def test_choose_keeps_a_history_and_marks_the_current_choice(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
    )
    with TestClient(create_app(settings, GatedGrader())) as client:
        ids: list[str] = []
        for body in (b"good", b"bad submission", b"better one"):
            submitted = client.post("/submit", params=RUN, content=body, headers=SUBMIT).json()
            wait_until_graded(client, submitted["id"])
            ids.append(submitted["id"])
        first, gated, better = ids

        assert client.get("/choice", params=RUN, headers=SUBMIT).json()["current"] is None
        refused = client.post("/choose", params={**RUN, "submission": gated}, headers=SUBMIT)
        assert refused.status_code == 400
        missing = client.post("/choose", params={**RUN, "submission": "s0099"}, headers=SUBMIT)
        assert missing.status_code == 404

        client.post("/choose", params={**RUN, "submission": first}, headers=SUBMIT)
        chosen = client.post(
            "/choose",
            params={**RUN, "submission": better, "note": "faster and it holds up"},
            headers=SUBMIT,
        ).json()

        assert chosen["current"]["id"] == better
        assert "private" not in chosen["current"]
        assert [entry["id"] for entry in chosen["history"]] == [first, better]
        assert chosen["history"][-1]["note"] == "faster and it holds up"

        listed = client.get("/submissions", params=RUN, headers=SUBMIT).json()["submissions"]
        assert [item["chosen"] for item in listed] == [False, False, True]

        records = client.get("/records", params={"run": "r1"}, headers=ADMIN).json()["records"]
        assert len(records[0]["choices"]) == 1 and len(records[2]["choices"]) == 1


class SlowChecks(FakeGrader):
    """Every check of a grade in flight takes a while and never finishes it, like a call to
    Modal's API for a grade that is still running."""

    CHECK_SECONDS = 0.3

    def check(self, record_dir: Path, handle: str) -> dict | None:
        time.sleep(self.CHECK_SECONDS)
        return None


def test_reads_answer_while_many_grades_are_checked(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        max_parallel=8,
    )
    with TestClient(create_app(settings, SlowChecks())) as client:
        for index in range(8):
            client.post("/submit", params=RUN, content=f"body {index}".encode(), headers=SUBMIT)
        for _ in range(50):
            records = client.get("/records", headers=ADMIN).json()["records"]
            if all(record["status"] == "grading" for record in records):
                break
            time.sleep(0.1)

        # Checked one by one, a pass over eight grades takes 2.4 s and every read waited for
        # one; side by side it takes one check's time, and a read never queues behind it.
        started = time.monotonic()
        for _ in range(5):
            client.get("/submissions", params=RUN, headers=SUBMIT)
        elapsed = time.monotonic() - started

    assert all(record["status"] == "grading" for record in records)
    assert elapsed < 5 * SlowChecks.CHECK_SECONDS * 2


def test_under_a_total_cap_the_oldest_grade_starts_first_whichever_run(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        max_parallel=1,
        max_total=1,
    )
    with TestClient(create_app(settings, SlowChecks())) as client:
        # r9 holds the one slot; then r2 and r1 queue, r2 first (by time, r1 sorts first by id).
        client.post("/submit", params={"run": "r9", "agent": "a1"}, content=b"a", headers=SUBMIT)
        for _ in range(50):
            if client.get("/records", headers=ADMIN).json()["records"][0]["status"] == "grading":
                break
            time.sleep(0.1)
        client.post("/submit", params={"run": "r2", "agent": "a1"}, content=b"b", headers=SUBMIT)
        time.sleep(1.1)
        client.post("/submit", params={"run": "r1", "agent": "a1"}, content=b"c", headers=SUBMIT)

        store = RecordStore(tmp_path)
        queued = sorted(
            (record for record in store.records() if record["status"] == "queued"),
            key=lambda record: record["submitted_at"],
        )
        assert [record["run"] for record in queued] == ["r2", "r1"]
        assert store.pending()

        # The slot frees (r9's grade is marked done by hand); the oldest waiting, r2, takes it.
        record = store.load("r9", "a1", "s0001")
        record["status"] = "scored"
        store.save(record)
        for _ in range(50):
            statuses = {item["run"]: item["status"] for item in store.records()}
            if statuses["r2"] == "grading":
                break
            time.sleep(0.2)
        assert statuses == {"r9": "scored", "r2": "grading", "r1": "queued"}


def test_nothing_is_pending_once_every_grade_is_done(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        response = client.post("/submit", params=RUN, content=b"x", headers=SUBMIT).json()
        wait_until_graded(client, response["id"])

    assert not RecordStore(tmp_path).pending()


class SlowGrader(FakeGrader):
    """Never finishes a grade, so every grade started stays in flight."""

    def check(self, record_dir: Path, handle: str) -> dict | None:
        return None


def statuses_once_grading(client: TestClient, count: int) -> dict[tuple[str, str], str]:
    """Every record's status by (run, id), once `count` of them are grading. A submit starts
    grading in the background and a read answers without waiting for that pass, so the last
    submission may not have started yet when the submits return."""
    for _ in range(50):
        records = client.get("/records", headers=ADMIN).json()["records"]
        statuses = {(record["run"], record["id"]): record["status"] for record in records}
        if sum(status == "grading" for status in statuses.values()) >= count:
            break
        time.sleep(0.1)
    return statuses


def test_each_run_grades_up_to_max_parallel_whatever_other_runs_grade(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        max_parallel=2,
    )
    with TestClient(create_app(settings, SlowGrader())) as client:
        for run, bodies in (("r1", (b"one", b"two", b"three")), ("r2", (b"four", b"five"))):
            for body in bodies:
                params = {"run": run, "agent": "a1"}
                client.post("/submit", params=params, content=body, headers=SUBMIT)

        statuses = statuses_once_grading(client, 4)

        assert statuses == {
            ("r1", "s0001"): "grading",
            ("r1", "s0002"): "grading",
            ("r1", "s0003"): "queued",
            ("r2", "s0001"): "grading",
            ("r2", "s0002"): "grading",
        }


class ShownTextGrader(FakeGrader):
    """As FakeGrader, plus the text of a task's shown file."""

    def check(self, record_dir: Path, handle: str) -> dict | None:
        return {**super().check(record_dir, handle), "shown_text": "run card\nprofile"}


def test_agent_sees_the_shown_file_text(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
    )
    with TestClient(create_app(settings, ShownTextGrader())) as client:
        submitted = client.post("/submit", params=RUN, content=b"abcd", headers=SUBMIT).json()
        record = wait_until_graded(client, submitted["id"])

        assert record["shown_text"] == "run card\nprofile"
        assert "private" not in record


def test_grade_result_reads_the_shown_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arx.judge.grading import grade_result

    (tmp_path / "reward.json").write_text('{"public": 1.5, "private": 1.4}')
    (tmp_path / "feedback.txt").write_text("passed: speedup 1.5x\n")
    monkeypatch.setenv("ARX_JUDGE_SHOWN_FILE", "feedback.txt")
    result = grade_result(tmp_path, "verifier output")

    assert result["shown_text"] == "passed: speedup 1.5x\n"

    monkeypatch.delenv("ARX_JUDGE_SHOWN_FILE")
    assert "shown_text" not in grade_result(tmp_path, "verifier output")


def test_packed_result_fits_the_inline_limit_and_keeps_the_reward() -> None:
    import random

    from arx.judge.grading import PACKED_RESULT_BYTES, pack_result, unpack_result

    random_source = random.Random(0)
    characters = "abcdefghijklmnopqrstuvwxyz0123456789 \n"
    noise = "".join(random_source.choice(characters) for _ in range(60_000))
    result = {
        "reward": {"public": 2.5, "private": 2.4},
        "log_tail": noise[:4000],
        "shown_text": "run card\n" + noise,
    }
    packed = pack_result(result)
    unpacked = unpack_result(packed)

    assert len(packed) <= PACKED_RESULT_BYTES
    assert unpacked["reward"] == {"public": 2.5, "private": 2.4}
    assert unpacked["shown_text"].startswith("run card")
    assert "characters cut here" in unpacked["shown_text"]
    assert unpack_result({"reward": {"public": 1.0}}) == {"reward": {"public": 1.0}}


def test_a_reward_too_large_to_return_keeps_its_scores_and_says_so() -> None:
    import random

    from arx.judge.grading import PACKED_RESULT_BYTES, pack_result, unpack_result

    # A grader that adds a key for each phase a submission's library names: 800 random names.
    names = random.Random(0)
    phases = {f"phase_{names.getrandbits(64):016x}_seconds": names.random() for _ in range(800)}
    reward = {"valid": 1, "public": 2.5, "private": 2.4, **phases}
    packed = pack_result({"reward": reward, "log_tail": "x" * 4000, "shown_text": "run card"})
    unpacked = unpack_result(packed)

    assert len(packed) <= PACKED_RESULT_BYTES
    assert unpacked["reward"] == {"valid": 1, "public": 2.5, "private": 2.4}
    assert "803 keys, too many to return" in unpacked["shown_text"]


class NoFiniteScoreGrader(FakeGrader):
    """As FakeGrader, but its score came out not finite, so the reward holds only valid."""

    def check(self, record_dir: Path, handle: str) -> dict | None:
        return {"reward": {"valid": 1}, "log_tail": "", "shown_text": "run card"}


def test_a_valid_grade_without_a_finite_score_is_invalid_and_says_why(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
    )
    with TestClient(create_app(settings, NoFiniteScoreGrader())) as client:
        submitted = client.post("/submit", params=RUN, content=b"abcd", headers=SUBMIT).json()
        record = wait_until_graded(client, submitted["id"])

        assert record["status"] == "invalid"
        assert record["shown_text"].startswith("invalid: the grade gave no finite public score")


def test_a_task_with_no_single_score_keeps_its_valid_grades(tmp_path: Path) -> None:
    """A task whose result is read from curves after the run (`final = "none"`) writes no public
    score, so a valid grade without one stays valid."""
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        scored=False,
    )
    with TestClient(create_app(settings, NoFiniteScoreGrader())) as client:
        submitted = client.post("/submit", params=RUN, content=b"abcd", headers=SUBMIT).json()
        record = wait_until_graded(client, submitted["id"])

        assert record["status"] != "invalid"
        assert not record.get("shown_text", "").startswith("invalid:")


def test_the_modal_grader_hands_grade_a_copy_of_the_snapshot_never_its_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A snapshot sent as the grade call's argument fails past about 80 MB, so the call gets the
    name of a copy in the grading folder of the state volume, committed before the call; the copy
    goes once the grade is in."""
    from arx.judge.grading import GradeError, pack_result, snapshot_path

    monkeypatch.setenv("ARX_JUDGE_APP", "arx-judge-local-test")
    monkeypatch.setenv("ARX_JUDGE_SECRET", "arx-judge-local-test")
    monkeypatch.setenv("ARX_TASK_DIR", str(Path(__file__).parent / "fixture_task"))
    monkeypatch.delitem(sys.modules, "arx.judge.modal_app", raising=False)
    modal_app = importlib.import_module("arx.judge.modal_app")
    events: list[tuple[str, str]] = []
    results: dict[str, bytes | None] = {"fc-1": None}

    class FakeGrade:
        def spawn(
            self,
            snapshot_name: str,
            env: dict[str, str] | None = None,
            report_key: str | None = None,
        ) -> SimpleNamespace:
            events.append(("spawn", snapshot_name))
            return SimpleNamespace(object_id="fc-1")

    class FakeCall:
        def __init__(self, handle: str) -> None:
            self.handle = handle

        def get(self, timeout: float) -> bytes:
            if results[self.handle] is None:
                raise TimeoutError
            return results[self.handle]

    monkeypatch.setattr(modal_app, "grade", FakeGrade())
    monkeypatch.setattr(modal_app.modal.FunctionCall, "from_id", FakeCall)
    state = tmp_path / "state"
    record_dir = state / "r1" / "a1" / "s0001"
    record_dir.mkdir(parents=True)
    (record_dir / "snapshot.tar.gz").write_bytes(b"x" * 1024)
    grader = modal_app.ModalGrader(state, lambda: events.append(("commit", "")), FakeReports())

    assert grader.start(record_dir) == "fc-1"
    assert events == [("commit", ""), ("spawn", "r1/a1/s0001.tar.gz")]
    grading = state / ".grading"
    assert snapshot_path(grading, "r1/a1/s0001.tar.gz").read_bytes() == b"x" * 1024

    # A grading container mounts the folder with these modes, so root alone reads a snapshot
    # there: code a grader runs under another account sees no run's submission, its own included.
    assert grading.stat().st_mode & 0o777 == 0o700
    assert (grading / "r1/a1/s0001.tar.gz").stat().st_mode & 0o777 == 0o600
    assert grader.check(record_dir, "fc-1") is None
    assert (grading / "r1/a1/s0001.tar.gz").is_file()

    # The server never takes the grading folder for a run of its own.
    store = RecordStore(state)
    store.save({"id": "s0001", "run": "r1", "agent": "a1", "status": "grading"})
    assert [record["id"] for record in store.records()] == ["s0001"]

    results["fc-1"] = pack_result({"reward": {"public": 1.0}, "log_tail": ""})
    assert grader.check(record_dir, "fc-1")["reward"] == {"public": 1.0}
    assert not (grading / "r1/a1/s0001.tar.gz").exists()
    assert (record_dir / "snapshot.tar.gz").is_file()
    with pytest.raises(GradeError, match="no snapshot r1/a1/s0002.tar.gz"):
        snapshot_path(grading, "r1/a1/s0002.tar.gz")

    sys.modules.pop("arx.judge.modal_app")


def test_a_grade_on_a_host_without_the_cpu_flags_is_started_again_and_followed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grade that reports a wrong host is spawned again with the same snapshot and options, check
    and cancel follow the new call, and after HOST_TRIES wrong hosts the grade fails with why."""
    from arx.judge.grading import GradeError, pack_result

    monkeypatch.setenv("ARX_JUDGE_APP", "arx-judge-local-test")
    monkeypatch.setenv("ARX_JUDGE_SECRET", "arx-judge-local-test")
    monkeypatch.setenv("ARX_TASK_DIR", str(Path(__file__).parent / "fixture_task"))
    monkeypatch.delitem(sys.modules, "arx.judge.modal_app", raising=False)
    modal_app = importlib.import_module("arx.judge.modal_app")
    wrong = pack_result({"wrong_host": {"missing": ["avx512_bf16"], "cpu": "AMD EPYC 7R13"}})
    results: dict[str, bytes | None] = {}
    spawned: list[tuple[str, str, dict[str, str] | None]] = []
    cancelled: list[str] = []

    class FakeGrade:
        def spawn(
            self,
            snapshot_name: str,
            env: dict[str, str] | None = None,
            report_key: str | None = None,
        ) -> SimpleNamespace:
            handle = f"fc-{len(spawned) + 1}"
            spawned.append((handle, snapshot_name, env))
            results[handle] = None
            return SimpleNamespace(object_id=handle)

    class FakeCall:
        def __init__(self, handle: str) -> None:
            self.handle = handle

        def get(self, timeout: float) -> bytes:
            if results[self.handle] is None:
                raise TimeoutError
            return results[self.handle]

        def cancel(self) -> None:
            cancelled.append(self.handle)

    monkeypatch.setattr(modal_app, "grade", FakeGrade())
    monkeypatch.setattr(modal_app.modal.FunctionCall, "from_id", FakeCall)
    state = tmp_path / "state"
    record_dir = state / "r1" / "a1" / "s0001"
    record_dir.mkdir(parents=True)
    (record_dir / "snapshot.tar.gz").write_bytes(b"x")
    grader = modal_app.ModalGrader(state, lambda: None, FakeReports())

    handle = grader.start(record_dir, {"ARX_TOOL": "quick"})
    results["fc-1"] = wrong
    assert grader.check(record_dir, handle) is None
    assert spawned[-1] == ("fc-2", "r1/a1/s0001.tar.gz", {"ARX_TOOL": "quick"})
    assert grader.check(record_dir, handle) is None
    timed = {"reward": {"public": 1.0}, "log_tail": "", "timing": {"grade_seconds": 12.5}}
    results["fc-2"] = pack_result(timed)
    graded = grader.check(record_dir, handle)
    assert graded["reward"] == {"public": 1.0}

    # The grade's own seconds, from its container, with the hosts it was started on: the time
    # before the grade itself went on the host that did not meet the flags.
    timing = {"grade_seconds": 12.5, "host_tries": 2, "hosts_refused": ["AMD EPYC 7R13"]}
    assert graded["timing"] == timing

    other = state / "r1" / "a1" / "s0002"
    other.mkdir(parents=True)
    (other / "snapshot.tar.gz").write_bytes(b"y")
    handle = grader.start(other)
    results[spawned[-1][0]] = wrong
    assert grader.check(other, handle) is None
    grader.cancel(other, handle)
    assert cancelled == [spawned[-1][0]]

    last = state / "r1" / "a1" / "s0003"
    last.mkdir(parents=True)
    (last / "snapshot.tar.gz").write_bytes(b"z")
    handle = grader.start(last)
    for _ in range(modal_app.HOST_TRIES - 1):
        results[spawned[-1][0]] = wrong
        assert grader.check(last, handle) is None
    results[spawned[-1][0]] = wrong
    refused = f"no grading host with avx512_bf16 in {modal_app.HOST_TRIES} tries"
    with pytest.raises(GradeError, match=refused):
        grader.check(last, handle)

    sys.modules.pop("arx.judge.modal_app")


def test_a_grade_is_never_failed_while_its_call_may_still_be_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error asking Modal about the call (hutter s0005's "Deadline exceeded", a dropped
    connection) leaves the grade grading, and the next check reads its result. Only an end of
    the call fails it: its timeout, its cancel, or the error the grade returned."""
    import modal

    from arx.judge.grading import GradeError, pack_result

    monkeypatch.setenv("ARX_JUDGE_APP", "arx-judge-local-test")
    monkeypatch.setenv("ARX_JUDGE_SECRET", "arx-judge-local-test")
    monkeypatch.setenv("ARX_TASK_DIR", str(Path(__file__).parent / "fixture_task"))
    monkeypatch.delitem(sys.modules, "arx.judge.modal_app", raising=False)
    modal_app = importlib.import_module("arx.judge.modal_app")
    answers: dict[str, list[BaseException | bytes]] = {}

    class FakeGrade:
        def spawn(
            self,
            snapshot_name: str,
            env: dict[str, str] | None = None,
            report_key: str | None = None,
        ) -> SimpleNamespace:
            return SimpleNamespace(object_id=snapshot_name.split("/")[-1].split(".")[0])

    class FakeCall:
        def __init__(self, handle: str) -> None:
            self.handle = handle

        def get(self, timeout: float) -> bytes:
            answer = answers[self.handle].pop(0)
            if isinstance(answer, BaseException):
                raise answer
            return answer

    monkeypatch.setattr(modal_app, "grade", FakeGrade())
    monkeypatch.setattr(modal_app.modal.FunctionCall, "from_id", FakeCall)
    state = tmp_path / "state"
    grader = modal_app.ModalGrader(state, lambda: None, FakeReports())

    def started(name: str) -> tuple[Path, str]:
        record_dir = state / "r1" / "a1" / name
        record_dir.mkdir(parents=True)
        (record_dir / "snapshot.tar.gz").write_bytes(b"x")
        return record_dir, grader.start(record_dir)

    scored = pack_result({"reward": {"public": 1.0}, "log_tail": ""})
    answers["s0001"] = [
        modal.exception.ServiceError("Deadline exceeded"),
        modal.exception.ConnectionError("connection lost"),
        ConnectionResetError("reset by peer"),
        TimeoutError(),
        scored,
    ]
    record_dir, handle = started("s0001")
    for _ in range(4):
        assert grader.check(record_dir, handle) is None
    assert grader.check(record_dir, handle)["reward"] == {"public": 1.0}

    ends = {
        "s0002": modal.exception.FunctionTimeoutError("timed out"),
        "s0003": modal.exception.InputCancellation("cancelled"),
        "s0004": modal.exception.RemoteError("the input failed"),
        "s0005": pack_result({"error": "the verifier wrote no reward.json or reward.txt"}),
    }
    for name, answer in ends.items():
        answers[name] = [answer]
        record_dir, handle = started(name)
        with pytest.raises(GradeError):
            grader.check(record_dir, handle)
        assert not grader.grading_copy(record_dir).exists()

    sys.modules.pop("arx.judge.modal_app")


class FailingThenScoringGrader(FakeGrader):
    """Fails the first grade (a judge fault), then grades normally."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def check(self, record_dir: Path, handle: str) -> dict | None:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("blob upload failed")
        return super().check(record_dir, handle)


def test_the_same_bytes_are_graded_again_after_a_failed_grade(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
    )
    with TestClient(create_app(settings, FailingThenScoringGrader())) as client:
        first = client.post("/submit", params=RUN, content=b"abcd", headers=SUBMIT).json()
        assert wait_until_graded(client, first["id"])["status"] == "failed"

        second = client.post("/submit", params=RUN, content=b"abcd", headers=SUBMIT).json()
        assert not second.get("duplicate")
        assert wait_until_graded(client, second["id"])["status"] == "scored"


def test_a_grade_the_judge_gives_up_on_is_stopped(tmp_path: Path) -> None:
    # The judge gives up on a grade 600 s past its timeout, so a timeout of -600 gives up on the
    # first check that finds it unfinished.
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        timeout_sec=-600,
    )
    grader = SlowGrader()
    with TestClient(create_app(settings, grader)) as client:
        submitted = client.post("/submit", params=RUN, content=b"abcd", headers=SUBMIT).json()
        record = wait_until_graded(client, submitted["id"])

    assert record["status"] == "failed"
    assert record["error"] == "grading did not finish in time"

    # A box's grading container would otherwise run on after the judge gave up on it.
    assert grader.cancelled == [submitted["id"]]


class RestartedGrader(FakeGrader):
    """Finishes a grade on its fourth check, in a container that started just now each time it
    is asked: a grade Modal keeps starting again."""

    def __init__(self) -> None:
        super().__init__()
        self.checks = 0

    def check(self, record_dir: Path, handle: str) -> dict | None:
        self.checks += 1
        return super().check(record_dir, handle) if self.checks >= 4 else None

    def container_started(self, record_dir: Path, handle: str) -> float | None:
        return time.time() + 60


def test_the_time_cap_counts_from_the_grades_current_container(tmp_path: Path) -> None:
    """A grade Modal started again in a new container gets a whole cap from that start, where a
    cap counted from the first start would have failed it (hutter s0011, after four restarts)."""
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        timeout_sec=-600,
    )
    grader = RestartedGrader()
    with TestClient(create_app(settings, grader)) as client:
        submitted = client.post("/submit", params=RUN, content=b"abcd", headers=SUBMIT).json()
        record = wait_until_graded(client, submitted["id"])

    assert record["status"] == "scored"
    assert grader.checks >= 4 and grader.cancelled == []


def test_a_modal_grade_counts_its_containers_and_is_not_started_past_the_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each container a grade starts in says so in the reports queue; the grader keeps those
    starts with the grade (a time a container gives from the future is taken as now), gives the
    latest to the server's cap, and cancels the grade once it has started in more than
    MAX_GRADE_CONTAINERS containers."""
    from arx.judge.grading import GradeError

    monkeypatch.setenv("ARX_JUDGE_APP", "arx-judge-local-test")
    monkeypatch.setenv("ARX_JUDGE_SECRET", "arx-judge-local-test")
    monkeypatch.setenv("ARX_TASK_DIR", str(Path(__file__).parent / "fixture_task"))
    monkeypatch.delitem(sys.modules, "arx.judge.modal_app", raising=False)
    modal_app = importlib.import_module("arx.judge.modal_app")
    cancelled: list[str] = []
    keys: list[str] = []

    class FakeGrade:
        def spawn(
            self,
            snapshot_name: str,
            env: dict[str, str] | None = None,
            report_key: str | None = None,
        ) -> SimpleNamespace:
            keys.append(report_key)
            return SimpleNamespace(object_id="fc-1")

    class FakeCall:
        def __init__(self, handle: str) -> None:
            self.handle = handle

        def get(self, timeout: float) -> bytes:
            raise TimeoutError

        def cancel(self) -> None:
            cancelled.append(self.handle)

    monkeypatch.setattr(modal_app, "grade", FakeGrade())
    monkeypatch.setattr(modal_app.modal.FunctionCall, "from_id", FakeCall)
    reports = FakeReports()
    state = tmp_path / "state"
    record_dir = state / "r1" / "a1" / "s0001"
    record_dir.mkdir(parents=True)
    (record_dir / "snapshot.tar.gz").write_bytes(b"x")
    grader = modal_app.ModalGrader(state, lambda: None, reports)
    handle = grader.start(record_dir)
    starts = modal_app.starts_partition(keys[0])

    def started(at: float) -> None:
        reports.put_many([json.dumps({"at": at}).encode()], partition=starts)

    assert grader.check(record_dir, handle) is None
    assert grader.container_started(record_dir, handle) is None

    started(1000.0)
    assert grader.check(record_dir, handle) is None
    assert grader.container_started(record_dir, handle) == 1000.0

    started(2000.0)
    assert grader.check(record_dir, handle) is None
    assert grader.container_started(record_dir, handle) == 2000.0

    before = time.time()
    started(before + 3600)
    assert grader.check(record_dir, handle) is None
    assert before <= grader.container_started(record_dir, handle) <= time.time()

    for _ in range(modal_app.MAX_GRADE_CONTAINERS - 3):
        started(time.time())
        assert grader.check(record_dir, handle) is None
    assert cancelled == []

    started(time.time())
    with pytest.raises(GradeError, match="lost the grade's container 5 times"):
        grader.check(record_dir, handle)
    assert cancelled == ["fc-1"]
    assert not grader.grading_copy(record_dir).exists()
    assert starts in reports.cleared

    sys.modules.pop("arx.judge.modal_app")


def test_a_total_cap_holds_across_runs_and_each_run_keeps_its_own(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        max_parallel=2,
        max_total=3,
    )
    with TestClient(create_app(settings, SlowGrader())) as client:
        for run, bodies in (("r1", (b"one", b"two", b"three")), ("r2", (b"four", b"five"))):
            for body in bodies:
                params = {"run": run, "agent": "a1"}
                client.post("/submit", params=params, content=body, headers=SUBMIT)

        statuses = statuses_once_grading(client, 3)

        # r1's third waits on r1's own limit, r2's second on the cap of three for both.
        assert statuses == {
            ("r1", "s0001"): "grading",
            ("r1", "s0002"): "grading",
            ("r1", "s0003"): "queued",
            ("r2", "s0001"): "grading",
            ("r2", "s0002"): "queued",
        }


def test_a_cancelled_grade_frees_its_place_and_keeps_its_record(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        max_parallel=1,
    )
    grader = SlowGrader()
    with TestClient(create_app(settings, grader)) as client:
        for body in (b"one", b"two", b"three"):
            client.post("/submit", params={**RUN, "label": "x"}, content=body, headers=SUBMIT)
        statuses_once_grading(client, 1)

        queued = client.post("/submissions/s0002/cancel", params=RUN, headers=SUBMIT)
        running = client.post("/submissions/s0001/cancel", params=RUN, headers=SUBMIT)
        statuses = statuses_once_grading(client, 1)
        again = client.post("/submissions/s0002/cancel", params=RUN, headers=SUBMIT)
        missing = client.post("/submissions/s0009/cancel", params=RUN, headers=SUBMIT)

    assert queued.json()["status"] == "cancelled"
    assert running.json()["status"] == "cancelled"
    assert grader.cancelled == ["s0001"]
    assert statuses[("r1", "s0003")] == "grading"
    assert again.status_code == 400
    assert missing.status_code == 404


def test_the_same_bytes_can_be_sent_again_after_a_cancel(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        max_parallel=1,
    )
    with TestClient(create_app(settings, SlowGrader())) as client:
        client.post("/submit", params={**RUN, "label": "x"}, content=b"one", headers=SUBMIT)
        client.post("/submissions/s0001/cancel", params=RUN, headers=SUBMIT)
        again = client.post(
            "/submit",
            params={**RUN, "label": "x"},
            content=b"one",
            headers=SUBMIT,
        ).json()

    assert again["id"] == "s0002"
    assert not again.get("duplicate")


def test_a_host_meets_the_cpu_flags_it_has_and_the_ones_it_must_not_have() -> None:
    from arx.judge.grading import unmet_cpu_flags

    without_avx512 = ["fpu", "avx", "avx2"]
    with_bf16 = ["fpu", "avx", "avx2", "avx512f", "avx512_bf16"]

    assert unmet_cpu_flags(("avx512_bf16",), with_bf16) == []
    assert unmet_cpu_flags(("avx512_bf16",), without_avx512) == ["avx512_bf16"]

    # A leading ! names a flag the host must not have: the hosts without a newer instruction set.
    assert unmet_cpu_flags(("!avx512f",), without_avx512) == []
    assert unmet_cpu_flags(("!avx512f",), with_bf16) == ["!avx512f"]
    assert unmet_cpu_flags(("avx2", "!avx512f"), with_bf16) == ["!avx512f"]
    assert unmet_cpu_flags((), without_avx512) == []


def judge_settings(tmp_path: Path) -> JudgeSettings:
    return JudgeSettings(state_dir=tmp_path, submit_token="submit-token", admin_token="admin-token")


def test_a_slow_commit_never_stops_the_judge_answering(tmp_path: Path) -> None:
    """A commit of the state volume (persist) runs in a worker thread: while one takes its time,
    the judge still answers. Made on the event loop, it held up every request, /health included."""

    def slow_persist() -> None:
        time.sleep(2.0)

    app = create_app(judge_settings(tmp_path), FakeGrader(), persist=slow_persist)
    with TestClient(app) as client:
        submitting = threading.Thread(
            target=lambda: client.post("/submit", params=RUN, content=b"one", headers=SUBMIT),
        )
        submitting.start()
        time.sleep(0.3)  # the submit is in its commit by now
        started = time.monotonic()
        health = client.get("/health")
        listing = client.get("/submissions", params=RUN, headers=SUBMIT)
        elapsed = time.monotonic() - started
        submitting.join()

    assert health.status_code == 200
    assert listing.status_code == 200
    assert elapsed < 1.0


def test_the_watchdog_ends_a_judge_whose_event_loop_stops(tmp_path: Path) -> None:
    stalled = threading.Event()
    app = create_app(
        judge_settings(tmp_path),
        FakeGrader(),
        watchdog_seconds=0.5,
        on_stall=stalled.set,
    )

    @app.get("/block")
    async def block() -> dict:
        time.sleep(1.5)  # a blocking call on the event loop itself
        return {}

    with TestClient(app) as client:
        client.get("/block")
        assert stalled.is_set()


def test_the_watchdog_ends_a_judge_stuck_in_a_blocking_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read of the state directory that never returns leaves the event loop free, so no request
    would ever time out the container: the watchdog ends it once the call is past its limit."""
    import arx.judge.server as server

    monkeypatch.setattr(server, "FILE_CALL_SECONDS", 0.3)
    stalled = threading.Event()
    release = threading.Event()
    records = server.RecordStore.records

    def stuck_records(
        self: server.RecordStore,
        run: str = "*",
        agent: str = "*",
    ) -> list[dict]:
        release.wait(5)
        return records(self, run, agent)

    monkeypatch.setattr(server.RecordStore, "records", stuck_records)
    app = create_app(
        judge_settings(tmp_path),
        FakeGrader(),
        watchdog_seconds=5.0,
        on_stall=stalled.set,
    )
    with TestClient(app) as client:
        reading = threading.Thread(
            target=lambda: client.get("/submissions", params=RUN, headers=SUBMIT),
        )
        reading.start()
        assert stalled.wait(3.0)
        health = client.get("/health")  # the event loop itself was never blocked
        release.set()
        reading.join()

    assert health.status_code == 200


def test_the_watchdog_is_off_unless_asked_for(tmp_path: Path) -> None:
    before = {thread.ident for thread in threading.enumerate() if thread.name == "judge-watchdog"}
    with TestClient(create_app(judge_settings(tmp_path), FakeGrader())) as client:
        client.get("/submissions", params=RUN, headers=SUBMIT)
        after = {
            thread.ident for thread in threading.enumerate() if thread.name == "judge-watchdog"
        }

    assert after <= before


def regrades_once_done(client: TestClient, count: int) -> list[dict]:
    """The run's extra grades, once `count` of them have answered."""
    for _ in range(50):
        regrades = client.get("/records", params={"run": "r1"}, headers=ADMIN).json()["regrades"]
        if sum(item["status"] in ("scored", "invalid", "failed") for item in regrades) >= count:
            return regrades
        time.sleep(0.2)
    raise AssertionError("the extra grades never answered")


def test_an_extra_grade_is_a_record_of_its_own_that_the_agent_never_sees(tmp_path: Path) -> None:
    grader = FakeGrader()
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
    )
    with TestClient(create_app(settings, grader)) as client:
        submitted = client.post("/submit", params=RUN, content=b"abcd", headers=SUBMIT).json()
        wait_until_graded(client, submitted["id"])
        regrade = {**RUN, "times": 2}
        refused = client.post("/submissions/s0001/regrade", params=regrade, headers=SUBMIT)
        made = client.post("/submissions/s0001/regrade", params=regrade, headers=ADMIN).json()
        regrades = regrades_once_done(client, 2)

        listed = client.get("/submissions", params=RUN, headers=SUBMIT).json()["submissions"]
        by_id = client.get("/submissions/r0001", params=RUN, headers=SUBMIT)
        cancel = client.post("/submissions/r0001/cancel", params=RUN, headers=SUBMIT)
        choose = client.post("/choose", params={**RUN, "submission": "r0001"}, headers=SUBMIT)
        records = client.get("/records", params={"run": "r1"}, headers=ADMIN).json()["records"]

    # Only the admin token asks for one, and each is linked to the submission it repeats.
    assert refused.status_code == 401
    assert [item["id"] for item in made["regrades"]] == ["r0001", "r0002"]
    assert {item["regrade_of"] for item in regrades} == {"s0001"}
    assert {item["sha256"] for item in regrades} == {records[0]["sha256"]}

    # Graded through the grader from a copy of the very snapshot the submission was graded from.
    assert set(grader.started) == {"s0001", "r0001", "r0002"}
    for item in regrades:
        copy = tmp_path / "r1" / "a1" / item["id"] / "snapshot.tar.gz"
        assert copy.read_bytes() == b"abcd"
        assert item["status"] == "scored"
        assert item["reward"] == records[0]["reward"]

    # No view of the agent's holds one, nor can the agent reach one by its id.
    assert [item["id"] for item in listed] == ["s0001"]
    assert "regrade" not in json.dumps(listed)
    assert by_id.status_code == cancel.status_code == choose.status_code == 404
    assert len(records) == 1


def test_extra_grades_count_toward_no_limit_and_are_never_a_repeat(tmp_path: Path) -> None:
    with make_client(tmp_path, max_grades=2) as client:
        client.post("/submit", params=RUN, content=b"same", headers=SUBMIT)
        wait_until_graded(client, "s0001")
        regrade = {**RUN, "times": 3}
        made = client.post("/submissions/s0001/regrade", params=regrade, headers=ADMIN).json()
        regrades_once_done(client, 3)

        repeat = client.post("/submit", params=RUN, content=b"same", headers=SUBMIT).json()
        second = client.post("/submit", params=RUN, content=b"other", headers=SUBMIT)
        third = client.post("/submit", params=RUN, content=b"third", headers=SUBMIT)

    # Three grades of the same bytes were made, none refused as a repeat of s0001.
    assert len(made["regrades"]) == 3

    # The agent's own repeat is still the submission, and its limit of 2 counts submissions only.
    assert repeat["duplicate"] is True and repeat["id"] == "s0001"
    assert second.status_code == 200 and second.json()["id"] == "s0002"
    assert third.status_code == 429


def test_only_a_finished_grade_is_graded_again(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
    )
    with TestClient(create_app(settings, SlowGrader())) as client:
        client.post("/submit", params=RUN, content=b"one", headers=SUBMIT)
        in_flight = client.post("/submissions/s0001/regrade", params=RUN, headers=ADMIN)
        missing = client.post("/submissions/s0009/regrade", params=RUN, headers=ADMIN)
        none = client.post("/submissions/s0001/regrade", params={**RUN, "times": 0}, headers=ADMIN)
        many = client.post("/submissions/s0001/regrade", params={**RUN, "times": 21}, headers=ADMIN)

    assert in_flight.status_code == 400
    assert "no finished grade" in in_flight.json()["detail"]
    assert missing.status_code == 404
    assert none.status_code == many.status_code == 400
    assert not RecordStore(tmp_path).regrades()


class SubmissionsOnlyGrader(FakeGrader):
    """Finishes a submission's grade on its first check and never an extra grade's."""

    def check(self, record_dir: Path, handle: str) -> dict | None:
        if record_dir.name.startswith("r"):
            return None
        return super().check(record_dir, handle)


def test_extra_grades_wait_in_their_runs_line_and_keep_the_judge_awake(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        max_parallel=1,
    )
    with TestClient(create_app(settings, SubmissionsOnlyGrader())) as client:
        client.post("/submit", params=RUN, content=b"one", headers=SUBMIT)
        wait_until_graded(client, "s0001")
        client.post("/submissions/s0001/regrade", params={**RUN, "times": 2}, headers=ADMIN)
        time.sleep(1.1)
        client.post("/submit", params=RUN, content=b"two", headers=SUBMIT)
        for _ in range(50):
            payload = client.get("/records", params={"run": "r1"}, headers=ADMIN).json()
            statuses = {
                item["id"]: item["status"] for item in payload["records"] + payload["regrades"]
            }
            if statuses.get("r0001") == "grading":
                break
            time.sleep(0.1)

    # One slot for the run: the first extra grade holds it, and the second and the agent's next
    # submission wait behind it, in the order they came.
    assert statuses == {
        "s0001": "scored",
        "r0001": "grading",
        "r0002": "queued",
        "s0002": "queued",
    }

    # The sweep wakes a sleeping Modal judge while an extra grade is pending.
    assert RecordStore(tmp_path).pending()


def test_without_a_queue_a_submission_is_refused_while_the_runs_slots_are_full(
    tmp_path: Path,
) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        max_parallel=2,
        queue=False,
    )
    with TestClient(create_app(settings, SlowGrader())) as client:
        for body in (b"one", b"two"):
            accepted = client.post("/submit", params=RUN, content=body, headers=SUBMIT)
            assert accepted.status_code == 200
        refused = client.post("/submit", params=RUN, content=b"three", headers=SUBMIT)
        upload = client.post("/uploads", params=RUN, headers=SUBMIT)

        # A repeat of a submission in flight is still answered as the repeat, and another run's
        # slots are its own.
        repeat = client.post("/submit", params=RUN, content=b"one", headers=SUBMIT).json()
        other_run = client.post(
            "/submit",
            params={"run": "r2", "agent": "a1"},
            content=b"three",
            headers=SUBMIT,
        )

        # A cancelled grade frees its slot, so the next submission is taken.
        cancelled = client.post("/submissions/s0001/cancel", params=RUN, headers=SUBMIT)
        assert cancelled.json()["status"] == "cancelled"
        after_cancel = client.post("/submit", params=RUN, content=b"three", headers=SUBMIT)
        statuses = statuses_once_grading(client, 3)

    assert refused.status_code == 429
    assert "every grading place is taken" in refused.json()["detail"]
    assert upload.status_code == 429
    assert repeat["duplicate"] is True and repeat["id"] == "s0001"
    assert other_run.status_code == 200
    assert after_cancel.json()["id"] == "s0003"
    assert "queued" not in statuses.values()
    assert sorted(key for key in statuses if key[0] == "r1") == [
        ("r1", "s0001"),
        ("r1", "s0002"),
        ("r1", "s0003"),
    ]


def test_without_a_queue_a_finished_grade_frees_its_slot(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        max_parallel=1,
        queue=False,
    )
    with TestClient(create_app(settings, FakeGrader())) as client:
        first = client.post("/submit", params=RUN, content=b"one", headers=SUBMIT).json()
        wait_until_graded(client, first["id"])
        second = client.post("/submit", params=RUN, content=b"two", headers=SUBMIT)

    assert second.status_code == 200
    assert second.json()["id"] == "s0002"


def test_without_a_queue_an_upload_refused_at_submit_is_not_kept(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        max_parallel=1,
        queue=False,
    )
    with TestClient(create_app(settings, SlowGrader())) as client:
        # The upload opens while the slot is free, and the slot fills before it is submitted.
        upload = client.post("/uploads", params=RUN, headers=SUBMIT).json()["upload"]
        client.post(f"/uploads/{upload}", params={**RUN, "part": 0}, content=b"two", headers=SUBMIT)
        client.post("/submit", params=RUN, content=b"one", headers=SUBMIT)
        digest = hashlib.sha256(b"two").hexdigest()
        refused = client.post(
            "/submit",
            params={**RUN, "upload": upload, "sha256": digest},
            headers=SUBMIT,
        )
        records = client.get("/records", headers=ADMIN).json()["records"]

    assert refused.status_code == 429
    assert not (tmp_path / ".uploads" / upload).exists()
    assert [record["id"] for record in records] == ["s0001"]


def test_the_queue_is_on_unless_turned_off() -> None:
    assert JudgeSettings(state_dir=Path("/x"), submit_token="s", admin_token="a").queue is True


def test_without_a_queue_a_submission_is_refused_while_shared_slots_are_full(
    tmp_path: Path,
) -> None:
    # Runs sharing their slots (max_total): another run's grades fill them, so this run's would
    # wait though it has none of its own in flight.
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        max_parallel=2,
        max_total=2,
        queue=False,
    )
    with TestClient(create_app(settings, SlowGrader())) as client:
        for body in (b"one", b"two"):
            client.post("/submit", params=RUN, content=body, headers=SUBMIT)
        other_run = client.post(
            "/submit",
            params={"run": "r2", "agent": "a1"},
            content=b"three",
            headers=SUBMIT,
        )
        records = client.get("/records", headers=ADMIN).json()["records"]

    assert other_run.status_code == 429
    assert [(record["run"], record["id"]) for record in records] == [
        ("r1", "s0001"),
        ("r1", "s0002"),
    ]


def test_without_a_queue_an_extra_grade_holds_its_runs_slot(tmp_path: Path) -> None:
    class SlowRegrades(FakeGrader):
        """Finishes a submission's grade at once and never an extra grade's."""

        def check(self, record_dir: Path, handle: str) -> dict | None:
            return None if record_dir.name.startswith("r") else super().check(record_dir, handle)

    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        max_parallel=1,
        queue=False,
    )
    with TestClient(create_app(settings, SlowRegrades())) as client:
        first = client.post("/submit", params=RUN, content=b"one", headers=SUBMIT).json()
        wait_until_graded(client, first["id"])
        made = client.post(
            "/submissions/s0001/regrade",
            params={**RUN, "times": 1},
            headers=ADMIN,
        )
        refused = client.post("/submit", params=RUN, content=b"two", headers=SUBMIT)

    assert made.status_code == 200
    assert refused.status_code == 429


def test_the_judge_reads_its_queue_setting_from_its_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARX_JUDGE_STATE", str(tmp_path))
    monkeypatch.setenv("ARX_JUDGE_SUBMIT_TOKEN", "submit-token")
    monkeypatch.setenv("ARX_JUDGE_ADMIN_TOKEN", "admin-token")
    monkeypatch.delenv("ARX_JUDGE_QUEUE", raising=False)
    assert JudgeSettings.from_env().queue is True
    monkeypatch.setenv("ARX_JUDGE_QUEUE", "0")
    assert JudgeSettings.from_env().queue is False
