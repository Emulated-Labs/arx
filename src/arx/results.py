"""What a run scored: which submission counts, and its public and private scores.

Every submission was graded by the task's verifier when it came in, so the final result is a choice
among grades already made, by the task's [judge].final rule:

    best-public   the submission with the best public score (ties to the earliest); its private
                  score is the result, since the agent could only ever see the public one
    best-private  the submission with the best private score (ties to the earliest): the best work
                  of the run, picked with scores the agent never saw, so it reads optimistically
    last          the last submission that was scored
    designated    the submission the agent chose last with `choose`; best-public when it never
                  chose one
    none          no submission: every grade is kept and compared afterwards, and the agent is not
                  told that any one of them counts

The agent's choices are kept on the chosen records themselves (`choices`: when, and a note), so
the history of what it considered its best is read from the records like everything else.

A task whose single grade moves too much with the host to rank by ([judge] final_grades above 1)
has its final submission graded again after the run (`arx regrade`). Which submission is final
never depends on those extra grades; once it has any, the private result is the median over its
own grade and those that answered (final_result), with an invalid one counted as the worst value
there is. A failed extra grade is a fault of the judge or of Modal (a wrong submission ends
invalid, with a reason), so it is left out and only reported. With no extra grades the result is
the one grade's, as it always was.
"""

from __future__ import annotations

import math
import statistics

from arx.task import JudgeConfig

GATE_PREFIX = "gate_"

# What becomes of an extra grade, by its status: one that answered counts in the median (an
# invalid one as the worst value); one in flight is not counted yet; a failed one (no grading host
# of the pinned kind, a lost Modal input) gave no answer and is left out, as is a cancelled one.
ANSWERED = ("scored", "invalid")
IN_FLIGHT = ("queued", "grading")


def scored(records: list[dict]) -> list[dict]:
    return [record for record in records if record["status"] == "scored"]


def passed(record: dict) -> bool:
    """Scored, and through every gate the task reports (its `gate_*` reward keys), or valid when
    it reports no gates. Only such a submission can be chosen or rank on a leaderboard."""
    if record["status"] != "scored":
        return False
    reward = record.get("reward") or {}
    gates = [value for key, value in reward.items() if key.startswith(GATE_PREFIX)]
    if gates:
        return all(isinstance(value, int | float) and value > 0 for value in gates)
    valid = reward.get("valid")
    return valid is None or bool(valid)


def choice_history(records: list[dict]) -> list[dict]:
    """Every choice the agent made, oldest first: {id, at, note}."""
    choices = [
        (choice["at_epoch"], {"id": record["id"], "at": choice["at"], "note": choice["note"]})
        for record in records
        for choice in record.get("choices", [])
    ]
    return [choice for _, choice in sorted(choices, key=lambda item: item[0])]


def chosen_record(records: list[dict]) -> dict | None:
    """The submission the agent chose last, if it chose any."""
    history = choice_history(records)
    if not history:
        return None
    return next(record for record in records if record["id"] == history[-1]["id"])


def final_submission(records: list[dict], judge: JudgeConfig) -> dict | None:
    """The submission whose grade is the run's result, by the task's [judge].final rule (see the
    module docstring); None under `none`, or when no submission has the score the rule ranks on."""
    if judge.final == "none":
        return None
    if judge.final == "designated":
        chosen = chosen_record(records)
        if chosen is not None:
            return chosen

    key = judge.private_key if judge.final == "best-private" else judge.public_key
    candidates = [record for record in scored(records) if record["reward"].get(key) is not None]
    if not candidates:
        return None
    if judge.final == "last":
        return candidates[-1]

    sign = 1.0 if judge.higher_is_better else -1.0
    return max(
        candidates,
        key=lambda record: (sign * record["reward"][key], -int(record["id"][1:])),
    )


def extra_grades(final: dict | None, regrades: list[dict]) -> list[dict]:
    """Every extra grade of the final submission (`regrade_of` its id), whatever its status."""
    if final is None:
        return []
    return [
        item
        for item in regrades
        if item.get("regrade_of") == final["id"] and item.get("agent") == final.get("agent")
    ]


def grade_value(record: dict, judge: JudgeConfig) -> float:
    """One answered grade's private score, or the worst value there is (minus or plus infinity,
    by the task's direction) for one that did not pass: invalid, a gate not met, or no finite
    private score. A grade that breaks then pulls the median down, never up, so a submission that
    breaks on some hosts gains nothing by it."""
    worst = -math.inf if judge.higher_is_better else math.inf
    value = (record.get("reward") or {}).get(judge.private_key)
    if not passed(record) or not isinstance(value, int | float) or not math.isfinite(value):
        return worst
    return float(value)


def final_result(final: dict, extra: list[dict], judge: JudgeConfig) -> dict:
    """The final submission's private result over its own grade and its answered extra grades:
    their median (None when the median falls on a grade that did not pass), how many grades it
    was read from, the lowest and highest private score among those that passed, how many did
    not pass, how many extra grades failed (left out) and how many are still in flight (not yet
    counted)."""
    answered = [item for item in extra if item["status"] in ANSWERED]
    values = [grade_value(final, judge), *(grade_value(item, judge) for item in answered)]
    middle = statistics.median(values)
    passing = [value for value in values if math.isfinite(value)]
    return {
        "final_private": middle if math.isfinite(middle) else None,
        "final_grades": len(values),
        "final_private_min": min(passing) if passing else None,
        "final_private_max": max(passing) if passing else None,
        "final_grades_invalid": len(values) - len(passing),
        "final_grades_failed": sum(item["status"] == "failed" for item in extra),
        "final_grades_pending": sum(item["status"] in IN_FLIGHT for item in extra),
    }


def summarize(records: list[dict], judge: JudgeConfig, regrades: list[dict] | None = None) -> dict:
    """A run's result. With extra grades of the final submission (`regrades`, from the judge's
    /records), the private result is their median with the original grade (final_result) and the
    summary also says how many grades it was read from and their spread; without any it is the
    final submission's one grade, and the summary has exactly the fields it always had."""
    final = final_submission(records, judge)
    chosen = chosen_record(records)
    summary = {
        "submissions": len(records),
        "scored": len(scored(records)),
        "chosen_id": chosen["id"] if chosen else None,
        "choices": len(choice_history(records)),
        "final_id": final["id"] if final else None,
        "final_public": final["reward"].get(judge.public_key) if final else None,
        "final_private": final["reward"].get(judge.private_key) if final else None,
    }
    extra = [item for item in extra_grades(final, regrades or []) if item["status"] != "cancelled"]
    if extra:
        summary.update(final_result(final, extra, judge))
    return summary
