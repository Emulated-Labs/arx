import importlib.util
import json
from pathlib import Path
from types import ModuleType

from arx.judge.grading import read_reward
from arx.logs import format_line
from arx.results import final_submission, summarize
from arx.task import JudgeConfig

PROXY_PATH = Path(__file__).parents[1] / "src" / "arx" / "box_files" / "proxy.py"


def load_proxy() -> ModuleType:
    spec = importlib.util.spec_from_file_location("proxy", PROXY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scored(submission_id: str, public: float, private: float) -> dict:
    return {
        "id": submission_id,
        "status": "scored",
        "reward": {"public": public, "private": private},
    }


def test_final_is_best_public_and_earliest_on_ties() -> None:
    records = [scored("s0001", 1.0, 0.9), scored("s0002", 3.0, 1.0), scored("s0003", 3.0, 2.0)]

    assert final_submission(records, JudgeConfig())["id"] == "s0002"
    assert final_submission(records, JudgeConfig(final="last"))["id"] == "s0003"
    assert final_submission(records, JudgeConfig(higher_is_better=False))["id"] == "s0001"
    assert final_submission(records, JudgeConfig(final="none")) is None


def test_best_private_ranks_on_the_private_score() -> None:
    records = [scored("s0001", 1.0, 2.0), scored("s0002", 3.0, 1.0), scored("s0003", 2.0, 2.0)]
    best_private = JudgeConfig(final="best-private")
    lowest_private = JudgeConfig(final="best-private", higher_is_better=False)

    assert final_submission(records, best_private)["id"] == "s0001"
    assert final_submission(records, lowest_private)["id"] == "s0002"


def test_designated_is_the_last_choice_and_falls_back_to_best_public() -> None:
    records = [scored("s0001", 1.0, 0.9), scored("s0002", 3.0, 1.0), scored("s0003", 2.0, 2.0)]
    designated = JudgeConfig(final="designated")

    assert final_submission(records, designated)["id"] == "s0002"

    records[2]["choices"] = [{"at": "t1", "at_epoch": 1.0, "note": ""}]
    records[0]["choices"] = [{"at": "t2", "at_epoch": 2.0, "note": "steadier"}]
    summary = summarize(records, designated)

    assert summary["final_id"] == summary["chosen_id"] == "s0001"
    assert summary["choices"] == 2
    assert summarize(records, JudgeConfig())["final_id"] == "s0002"


def extra(regrade_id: str, of: str, status: str = "scored", private: float | None = None) -> dict:
    """An extra grade of submission `of`, as the judge's /records lists it."""
    reward = {"valid": 1, "public": 0.0, "private": private} if status == "scored" else None
    if status == "invalid":
        reward = {"valid": 0}
    return {"id": regrade_id, "regrade_of": of, "status": status, "reward": reward}


def test_with_extra_grades_the_result_is_their_median_with_its_spread() -> None:
    records = [scored("s0001", 1.0, 0.9), scored("s0002", 3.0, 1.0)]
    regrades = [
        extra("r0001", "s0002", private=1.4),
        extra("r0002", "s0002", private=0.8),
        extra("r0003", "s0002", private=1.2),
        extra("r0004", "s0002", private=1.1),
        # Of another submission: never part of the final result.
        extra("r0005", "s0001", private=99.0),
    ]
    summary = summarize(records, JudgeConfig(), regrades)

    # 1.0 (its own grade), 1.4, 0.8, 1.2, 1.1: the median of five is 1.1.
    assert summary["final_id"] == "s0002"
    assert summary["final_private"] == 1.1
    assert summary["final_public"] == 3.0
    assert summary["final_grades"] == 5
    assert (summary["final_private_min"], summary["final_private_max"]) == (0.8, 1.4)
    assert summary["final_grades_invalid"] == summary["final_grades_pending"] == 0
    assert summary["final_grades_failed"] == 0


def test_an_invalid_grade_counts_as_the_worst_and_a_failed_one_is_left_out() -> None:
    # Seconds, lower is better: the worst value is the slowest there is.
    seconds = JudgeConfig(higher_is_better=False)
    records = [scored("s0001", 30.0, 30.0)]
    regrades = [
        extra("r0001", "s0001", private=26.0),
        extra("r0002", "s0001", status="invalid"),
        # A judge or Modal fault (no host of the pinned kind, a lost input): no answer.
        extra("r0003", "s0001", status="failed"),
        extra("r0004", "s0001", private=28.0),
        # Not counted: still grading, or cancelled by hand.
        extra("r0005", "s0001", status="grading"),
        extra("r0006", "s0001", status="cancelled"),
    ]
    summary = summarize(records, seconds, regrades)

    # 30, 26, 28 and the invalid one as infinitely slow: the median is 29. Leaving the invalid
    # one out would give 28, and counting the failed one as the worst 30.
    assert summary["final_private"] == 29.0
    assert summary["final_grades"] == 4
    assert summary["final_grades_invalid"] == 1
    assert summary["final_grades_failed"] == 1
    assert summary["final_grades_pending"] == 1
    assert (summary["final_private_min"], summary["final_private_max"]) == (26.0, 30.0)

    # A grade that was scored but failed a gate counts as the worst too.
    gated = extra("r0007", "s0001", private=20.0)
    gated["reward"]["gate_agreement"] = 0
    with_gate = summarize(records, seconds, [*regrades, gated])
    assert (with_gate["final_private"], with_gate["final_grades_invalid"]) == (30.0, 2)

    # When most grades broke, the median falls on a broken one: no result.
    more = [extra("r0008", "s0001", status="invalid"), extra("r0009", "s0001", status="invalid")]
    assert summarize(records, seconds, [*regrades, *more])["final_private"] is None


def test_extra_grades_that_all_failed_leave_the_result_as_the_one_grade() -> None:
    records = [scored("s0001", 1.0, 0.9)]
    failed = [extra("r0001", "s0001", status="failed"), extra("r0002", "s0001", status="failed")]
    summary = summarize(records, JudgeConfig(), failed)

    assert summary["final_private"] == 0.9
    assert summary["final_grades"] == 1
    assert summary["final_grades_failed"] == 2


def test_without_extra_grades_the_summary_is_as_it_always_was() -> None:
    records = [scored("s0001", 1.0, 0.9), scored("s0002", 3.0, 1.0)]
    before = {
        "submissions": 2,
        "scored": 2,
        "chosen_id": None,
        "choices": 0,
        "final_id": "s0002",
        "final_public": 3.0,
        "final_private": 1.0,
    }

    assert summarize(records, JudgeConfig()) == before
    assert summarize(records, JudgeConfig(), []) == before

    # Extra grades of a submission that is not final, or only cancelled ones, change nothing.
    others = [extra("r0001", "s0001", private=5.0), extra("r0002", "s0002", status="cancelled")]
    assert summarize(records, JudgeConfig(), others) == before


def test_which_submission_is_final_never_depends_on_its_extra_grades() -> None:
    records = [scored("s0001", 3.0, 1.0), scored("s0002", 2.0, 1.0)]
    regrades = [extra("r0001", "s0002", private=50.0), extra("r0002", "s0002", private=60.0)]

    for rule in ("best-public", "best-private", "last"):
        judge = JudgeConfig(final=rule)
        with_extra = summarize(records, judge, regrades)["final_id"]
        assert with_extra == summarize(records, judge)["final_id"]


def test_proxy_allowlist() -> None:
    proxy = load_proxy()
    allowed = ["api.anthropic.com", "*.modal.run"]

    assert proxy.is_allowed("api.anthropic.com", allowed)
    assert proxy.is_allowed("me--judge.modal.run", allowed)
    assert not proxy.is_allowed("pypi.org", allowed)
    assert not proxy.is_allowed("evilmodal.run", allowed)


def test_read_reward_accepts_number_or_object(tmp_path: Path) -> None:
    (tmp_path / "reward.txt").write_text("0.5\n")
    assert read_reward(tmp_path) == {"reward": 0.5}

    reward = json.dumps({"public": 2, "note": "x", "bad": float("nan")})
    (tmp_path / "reward.json").write_text(reward)
    assert read_reward(tmp_path) == {"public": 2.0}


def test_format_line_shows_tool_calls_and_events() -> None:
    tool_use = {
        "type": "assistant",
        "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}]},
    }
    event = {"type": "arx", "event": "continue", "used_seconds": 3900}

    assert format_line(json.dumps(tool_use), width=80) == ["bash       ls"]
    assert format_line(json.dumps(event), width=80) == ["--- continue at 1h05m of budget ---"]


def test_the_instruction_states_the_run_budget() -> None:
    from arx.runs import instruction_for_run

    text = "Plan well.\n\n**You have 4 hours.**\n"

    assert "**You have 12 hours.**" in instruction_for_run(text, 12 * 3600)
    assert "**You have 30 minutes.**" in instruction_for_run(text, 1800)
    assert "**You have 1.5 hours.**" in instruction_for_run(text, 5400)
    assert instruction_for_run("No budget sentence.", 3600) == "No budget sentence."


def test_the_agent_reads_the_instruction_as_the_task_wrote_it() -> None:
    from arx import runs

    # arx adds nothing to a task's instruction: the only change is the budget sentence when a run
    # is started with another budget.
    assert not hasattr(runs, "run_sections")
    text = "Do the task. You have 12 hours for this."
    assert runs.instruction_for_run(text, 12 * 3600) == text
    assert runs.instruction_for_run(text, 4 * 3600) == "Do the task. You have 4 hours for this."
