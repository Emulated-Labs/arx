"""What the agent's commands tell it: submit's and choose's --help say this run's paths, grade limit
and result rule, clock has a --help, and a submission's notes come back to the agent."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from arx.compose import compose_project
from arx.judge.server import MAX_NOTES, JudgeSettings, create_app
from tests.test_checkpoint_tasks import PartsGrader
from tests.test_judge_server import RUN, SUBMIT
from tests.test_task_and_compose import make_plan

BOX_FILES = Path(__file__).parents[1] / "src" / "arx" / "box_files"
RUN_ENV = {
    "ARX_JUDGE_URL": "http://judge",
    "ARX_JUDGE_TOKEN": "token",
    "ARX_RUN": "r1",
    "ARX_ARTIFACTS": '[{"source": "/app/src/"}, {"source": "/app/experiments/"}]',
}


def help_of(command: str, **settings: str) -> str:
    env = {**os.environ, **RUN_ENV, **settings}
    result = subprocess.run(
        [sys.executable, str(BOX_FILES / command), "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return " ".join(result.stdout.split())


def test_submit_help_says_this_runs_paths_limit_and_result() -> None:
    text = help_of("submit", ARX_MAX_PARALLEL="3", ARX_FINAL="best-public")

    assert "/app/src/ and /app/experiments/ as they are on disk" in text
    assert "up to 3 submissions are graded at the same time" in text
    assert "best public score is the result of the run" in text
    assert "choose" not in help_of("submit", ARX_FINAL="last")
    assert "The submission you choose is the result" in help_of("submit", ARX_FINAL="designated")
    assert "best private score is the result" in help_of("submit", ARX_FINAL="best-private")
    assert "result" not in help_of("submit", ARX_FINAL="none")


def test_submit_help_says_where_a_grade_runs_and_what_it_shows() -> None:
    assert "graded on a separate machine" in help_of("submit")
    on_box = help_of("submit", ARX_JUDGE_LOCATION="box")
    assert "graded in a separate container on this machine" in on_box
    assert "you see its public score and the grader's report" in on_box
    assert "you see the grader's report" in help_of("submit", ARX_FINAL="none")


def grade_output(
    final: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: str = "scored",
) -> str:
    """What submit prints when a grade comes back with `status`, under the result rule `final`."""
    from importlib.machinery import SourceFileLoader
    from importlib.util import module_from_spec, spec_from_loader

    for key, value in {**RUN_ENV, "ARX_FINAL": final}.items():
        monkeypatch.setenv(key, value)
    loader = SourceFileLoader("submit_command", str(BOX_FILES / "submit"))
    module = module_from_spec(spec_from_loader("submit_command", loader))
    loader.exec_module(module)
    record = {"id": "s0001", "label": "first", "status": status, "public": 1.0}
    monkeypatch.setattr(module, "request", lambda *arguments: record)

    module.wait("s0001", timeout_sec=1)
    return capsys.readouterr().out


def test_submit_can_cancel_a_grade_and_stops_waiting_for_a_cancelled_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "submit --cancel <id>" in help_of("submit")

    output = grade_output("best-public", monkeypatch, capsys, status="cancelled")

    assert "cancelled" in output


def test_a_grade_asks_for_a_choice_only_when_the_choice_is_the_result(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "choose" in grade_output("designated", monkeypatch, capsys)
    for final in ("best-public", "best-private", "last"):
        assert "choose" not in grade_output(final, monkeypatch, capsys)


def test_choose_help_says_what_choosing_decides() -> None:
    designated = help_of("choose", ARX_FINAL="designated")

    assert "Your latest choice is the result of the run" in designated
    assert "Your choices are kept with your scores" in help_of("choose", ARX_FINAL="best-public")


def test_clock_has_a_help() -> None:
    result = subprocess.run(
        ["bash", str(BOX_FILES / "clock"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "clock --json" in result.stdout


def test_the_run_tells_submit_its_limit_and_result_rule() -> None:
    plan = make_plan()
    judge = replace(plan.task.judge, max_parallel=3)
    plan = replace(plan, task=replace(plan.task, judge=judge))
    environment = compose_project(plan)["services"]["main"]["environment"]

    assert environment["ARX_MAX_PARALLEL"] == "3"
    assert environment["ARX_FINAL"] == plan.task.judge.final
    assert environment["ARX_JUDGE_LOCATION"] == plan.task.judge.location


def test_a_run_where_no_submission_is_the_result_has_no_choose() -> None:
    plan = make_plan()
    judge = replace(plan.task.judge, final="none")
    plan = replace(plan, task=replace(plan.task, judge=judge))
    volumes = compose_project(plan)["services"]["main"]["volumes"]

    assert any(volume.endswith("/usr/local/bin/submit:ro") for volume in volumes)
    assert not any("choose" in volume for volume in volumes)


def test_a_submissions_notes_come_back_to_the_agent(tmp_path: Path) -> None:
    settings = JudgeSettings(state_dir=tmp_path, submit_token="submit-token", admin_token="admin")
    with TestClient(create_app(settings, PartsGrader())) as client:
        params = {**RUN, "label": "first", "notes": "x" * (MAX_NOTES + 500)}
        record = client.post("/submit", params=params, content=b"snapshot", headers=SUBMIT).json()
        shown = client.get(f"/submissions/{record['id']}", params=RUN, headers=SUBMIT).json()

    assert shown["notes"] == "x" * MAX_NOTES


def test_submit_help_says_a_submission_is_refused_only_without_a_queue() -> None:
    queued = help_of("submit", ARX_MAX_PARALLEL="3")
    assert "up to 3 submissions are graded at the same time" in queued
    assert "refused" not in queued

    unqueued = help_of("submit", ARX_MAX_PARALLEL="3", ARX_QUEUE="0")
    assert "Up to 3 submissions are graded at the same time" in unqueued
    assert "every grading place is taken is refused and not kept" in unqueued

    one_place = help_of("submit", ARX_MAX_PARALLEL="1", ARX_QUEUE="0")
    assert "One submission is graded at a time" in one_place
