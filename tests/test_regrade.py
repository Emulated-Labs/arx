import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

import arx.runs
from arx.box import LocalBox
from arx.cli import final_line
from arx.runs import regrade_run, report_folder, run_grades
from arx.task import JudgeConfig

RUN = {
    "run": "r1",
    "task_dir": "/tasks/pca-speedup",
    "box": "box-1",
    "judge": {"location": "modal", "app": "arx-judge-pca-speedup-1234abcd"},
}


def submission(submission_id: str, public: float, private: float) -> dict:
    return {
        "id": submission_id,
        "run": "r1",
        "agent": "a1",
        "status": "scored",
        "reward": {"valid": 1, "public": public, "private": private},
    }


def extra(regrade_id: str, of: str, status: str = "queued", private: float = 0.0) -> dict:
    reward = {"valid": 1, "public": 0.0, "private": private} if status == "scored" else None
    return {
        "id": regrade_id,
        "run": "r1",
        "agent": "a1",
        "regrade_of": of,
        "status": status,
        "reward": reward,
    }


class FakeJudge:
    """Stands in for a Modal judge as `arx regrade` reaches it: /records and /regrade. Each read
    after a request finishes one extra grade still in flight, with the next of `outcomes`: a
    private score, or "failed" for a grade that gave no answer."""

    def __init__(
        self,
        records: list[dict],
        regrades: list[dict],
        outcomes: list[float | str],
    ) -> None:
        self.records = records
        self.regrades = regrades
        self.outcomes = list(outcomes)
        self.asked: list[tuple[str, int]] = []

    def payload(self, judge: dict, run: str) -> dict:
        waiting = [item for item in self.regrades if item["status"] == "queued"]
        if self.asked and waiting and self.outcomes:
            outcome = self.outcomes.pop(0)
            if outcome == "failed":
                waiting[0]["status"] = "failed"
            else:
                waiting[0].update(extra(waiting[0]["id"], waiting[0]["regrade_of"], "scored"))
                waiting[0]["reward"]["private"] = outcome
        return json.loads(json.dumps({"records": self.records, "regrades": self.regrades}))

    def request(self, judge: dict, final: dict, times: int) -> list[dict]:
        self.asked.append((final["id"], times))
        made: list[dict] = []
        for _ in range(times):
            made.append(extra(f"r{len(self.regrades) + 1:04d}", final["id"]))
            self.regrades.append(made[-1])
        return made


JudgeWith = Callable[..., FakeJudge]


@pytest.fixture
def judge_with(monkeypatch: pytest.MonkeyPatch) -> JudgeWith:
    """Wires a FakeJudge and a task with these judge settings into arx.runs; the run is over."""

    def wire(judge: FakeJudge, config: JudgeConfig, state: str | None = "finished") -> FakeJudge:
        records = {"runs": RUN, "judges": {"app": RUN["judge"]["app"], "url": "https://j"}}
        monkeypatch.setattr(arx.runs, "load_record", lambda kind, name: records[kind])
        task = SimpleNamespace(name="pca-speedup", judge=config)
        monkeypatch.setattr(arx.runs, "load_task", lambda path: task)
        monkeypatch.setattr(arx.runs, "run_state", lambda record, settings: state)
        monkeypatch.setattr(arx.runs, "modal_payload", judge.payload)
        monkeypatch.setattr(arx.runs, "request_regrades", judge.request)
        monkeypatch.setattr(arx.runs, "REGRADE_POLL_SECONDS", 0)
        return judge

    return wire


def test_regrade_asks_for_what_final_grades_still_lacks_of_the_final_submission(
    judge_with: JudgeWith,
) -> None:
    records = [submission("s0001", 1.0, 0.9), submission("s0002", 3.0, 1.0)]
    regrades = [
        extra("r0001", "s0002", "scored", 1.2),
        extra("r0002", "s0002", "cancelled"),
        extra("r0003", "s0001", "scored", 5.0),
    ]
    judge = judge_with(FakeJudge(records, regrades, []), JudgeConfig(final_grades=5))

    result = regrade_run("r1", SimpleNamespace())

    # s0002 has the best public score; of its five grades it has two (a cancelled one does not
    # count), so three more are asked for.
    assert judge.asked == [("s0002", 3)]
    assert result["summary"]["final_id"] == "s0002"
    assert result["summary"]["final_grades"] == 2
    assert result["summary"]["final_grades_pending"] == 3


def test_regrade_does_nothing_for_a_task_of_one_grade_unless_told(judge_with: JudgeWith) -> None:
    records = [submission("s0001", 1.0, 0.9)]
    judge = judge_with(FakeJudge(records, [], [0.8, 0.7]), JudgeConfig())

    assert regrade_run("r1", SimpleNamespace()) is None
    assert judge.asked == []

    regrade_run("r1", SimpleNamespace(), times=2)
    assert judge.asked == [("s0001", 2)]
    with pytest.raises(ValueError, match="at least 1"):
        regrade_run("r1", SimpleNamespace(), times=0)


def test_regrade_refuses_a_run_still_going_and_a_box_judge(
    judge_with: JudgeWith,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = [submission("s0001", 1.0, 0.9)]
    judge = judge_with(FakeJudge(records, [], []), JudgeConfig(final_grades=5), state="running")

    with pytest.raises(ValueError, match="is running"):
        regrade_run("r1", SimpleNamespace())

    on_box = {**RUN, "judge": {"location": "box", "app": None}}
    monkeypatch.setattr(arx.runs, "load_record", lambda kind, name: on_box)
    with pytest.raises(ValueError, match="Modal judge"):
        regrade_run("r1", SimpleNamespace(), times=1)
    assert judge.asked == []


def test_regrade_with_wait_returns_once_every_grade_answered_with_the_median(
    judge_with: JudgeWith,
    capsys: pytest.CaptureFixture[str],
) -> None:
    records = [submission("s0001", 30.0, 30.0)]
    config = JudgeConfig(final_grades=5, higher_is_better=False)
    judge = judge_with(FakeJudge(records, [], [26.0, 33.0, 27.0, 29.0]), config)

    result = regrade_run("r1", SimpleNamespace(), wait=True)
    summary = result["summary"]

    assert judge.asked == [("s0001", 4)]

    # 30 (its own grade), 26, 33, 27, 29: the median of five is 29.
    assert summary["final_private"] == 29.0
    assert summary["final_grades"] == 5
    assert summary["final_grades_pending"] == 0
    assert (summary["final_private_min"], summary["final_private_max"]) == (26.0, 33.0)
    assert "s0001: 4 extra grades answered, 0 failed, 0 in flight" in capsys.readouterr().out


def test_regrade_replaces_failed_grades_but_asks_for_no_more_than_final_grades(
    judge_with: JudgeWith,
    capsys: pytest.CaptureFixture[str],
) -> None:
    records = [submission("s0001", 30.0, 30.0)]
    config = JudgeConfig(final_grades=5, higher_is_better=False)
    outcomes = [26.0, "failed", 27.0, 29.0, "failed"]
    judge = judge_with(FakeJudge(records, [], outcomes), config)

    summary = regrade_run("r1", SimpleNamespace(), wait=True)["summary"]

    # Four asked for, one failed and was asked for again, and that one failed too: five extra
    # grades is all one submission is given, so it stops there. The failed ones are left out:
    # 30, 26, 27, 29 have a median of 28.
    assert judge.asked == [("s0001", 4), ("s0001", 1)]
    assert summary["final_private"] == 28.0
    assert summary["final_grades"] == 4
    assert summary["final_grades_failed"] == 2
    assert "are used (2 failed); --times N asks for more anyway" in capsys.readouterr().out

    # Asked again later, it still asks for nothing; --times asks all the same.
    regrade_run("r1", SimpleNamespace())
    regrade_run("r1", SimpleNamespace(), times=1)
    assert judge.asked == [("s0001", 4), ("s0001", 1), ("s0001", 1)]


def test_a_box_judges_extra_grades_come_apart_from_its_submissions(tmp_path: Path) -> None:
    state = tmp_path / "run" / "judge" / "state" / "r1" / "a1"
    for item in (submission("s0001", 1.0, 0.9), extra("r0001", "s0001"), {"id": "t0001"}):
        (state / item["id"]).mkdir(parents=True)
        (state / item["id"] / "record.json").write_text(json.dumps(item, indent=2))
    record = {"run": "r1", "run_dir": str(tmp_path / "run"), "judge": {"location": "box"}}

    records, regrades = run_grades(record, LocalBox(), SimpleNamespace())

    assert [item["id"] for item in records] == ["s0001"]
    assert [item["id"] for item in regrades] == ["r0001"]


def test_an_extra_grades_report_is_pulled_into_a_folder_of_its_own(tmp_path: Path) -> None:
    regraded = report_folder(tmp_path, {"id": "r0002", "agent": "a1"})
    submitted = report_folder(tmp_path, {"id": "s0002", "agent": "a1"})

    assert regraded == tmp_path / "regrades/a1/r0002"
    assert submitted.parent.parent.name == "submissions"


def test_status_gives_the_median_with_how_many_grades_and_their_spread() -> None:
    one = {"final_id": "s0001", "final_public": 30.0, "final_private": 30.0}
    median = {
        **one,
        "final_private": 30.0,
        "final_grades": 5,
        "final_private_min": 26.0,
        "final_private_max": 30.0,
        "final_grades_invalid": 2,
        "final_grades_failed": 1,
        "final_grades_pending": 1,
    }

    assert final_line(one, "public", "private") == "final     s0001: public 30.0, private 30.0"
    assert final_line(median, "public", "private") == (
        "final     s0001: public 30.0, private 30.0 (median of 5 grades, 26.0 to 30.0, 2 that "
        "did not pass counted as the worst, 1 failed, not counted; 1 more still grading)"
    )


def test_a_judge_deployed_before_extra_grades_is_named_as_such(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import urllib.error

    import arx.judges
    from arx.judges import request_regrades

    judge = {"app": "arx-judge-pca-speedup-1234abcd", "url": "https://j", "admin_token": "x"}
    answers = {
        # FastAPI's own answer for a route the app does not have.
        "old": (404, b'{"detail": "Not Found"}'),
        "busy": (400, b'{"detail": "s0001 has no finished grade to repeat (grading)"}'),
    }

    for name, (code, body) in answers.items():

        def refuse(request: object, timeout: float, code: int = code, body: bytes = body) -> None:
            raise urllib.error.HTTPError("https://j", code, "", {}, io.BytesIO(body))

        monkeypatch.setattr(arx.judges.urllib.request, "urlopen", refuse)
        with pytest.raises(RuntimeError) as refused:
            request_regrades(judge, submission("s0001", 1.0, 0.9), 4)
        if name == "old":
            assert "deployed before extra grades existed" in str(refused.value)
        else:
            assert "refused: 400 s0001 has no finished grade" in str(refused.value)
