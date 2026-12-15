"""The score-over-time curve, as pure functions: which submissions count, the best-so-far
staircase, and the axis ticks: the math behind the TUI's chart, and what the tests cover.

A mark is one scored submission at `x` (hours since the run started, or wall-clock hours since
the epoch) and `y` (its value in the chosen metric), flagged when it set a new best so far in
the metric's direction. The staircase is the improving marks joined by a line that holds each best
until the next one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

from arx.tui.source import MetricSpec, Submission

TIME_MODES = ("hours", "wall")
SECONDS_PER_HOUR = 3600


@dataclass(frozen=True)
class Mark:
    x: float
    y: float
    submission: Submission
    improved: bool


def hours_of(moment: datetime, origin: datetime | None) -> float:
    """`moment` in hours since `origin`, or in hours since the epoch when there is none (the
    wall-clock axis), so both axes share one scale."""
    if origin is None:
        return moment.timestamp() / SECONDS_PER_HOUR
    return (moment - origin).total_seconds() / SECONDS_PER_HOUR


def marks(
    submissions: tuple[Submission, ...] | list[Submission],
    metric: MetricSpec,
    origin: datetime | None,
    show_failed: bool = True,
) -> list[Mark]:
    """Every scored submission with a value in `metric`, in time order, flagged when it set a
    new best so far in the metric's direction (strictly: a tie does not). One that failed a gate
    never sets a best; it is a plain mark when `show_failed` (its score, a zero, still means
    something) and left out otherwise (a time or a memory figure of a rejected program)."""
    higher_is_better = metric.higher_is_better
    scored = [
        (submission.submitted_at, value, submission)
        for submission in submissions
        if submission.submitted_at is not None
        and (value := metric.value(submission)) is not None
        and (show_failed or submission.passed)
    ]
    scored.sort(key=lambda entry: entry[0])

    best: float | None = None
    result: list[Mark] = []
    for moment, value, submission in scored:
        beats = best is None or (value > best if higher_is_better else value < best)
        improved = submission.passed and beats
        if improved:
            best = value
        hours = hours_of(moment, origin)
        result.append(Mark(hours, value, submission, improved))
    return result


def staircase(all_marks: list[Mark]) -> list[Mark]:
    """The best-so-far steps: only the marks that raised the best."""
    return [mark for mark in all_marks if mark.improved]


def ranked(
    submissions: tuple[Submission, ...] | list[Submission],
    metric: MetricSpec,
) -> list[Submission]:
    """The submissions as a leaderboard for `metric`: best first in its direction, ties by time;
    those without a rank in it (still grading, failed, or through a gate that failed) follow in
    time order."""
    sign = -1.0 if metric.higher_is_better else 1.0

    def order(submission: Submission) -> tuple[int, float, str]:
        value = metric.ranked_value(submission)
        moment = submission.submitted_at.isoformat() if submission.submitted_at else ""
        if value is None:
            return (1, 0.0, moment)
        return (0, sign * value, moment)

    return sorted(submissions, key=order)


def nice_ticks(low: float, high: float, count: int) -> list[float]:
    """About `count` round tick values covering [low, high]: steps of 1, 2 or 5 times a power
    of ten."""
    if not high > low:
        high = low + 1
    raw = (high - low) / max(1, count)
    power = 10 ** math.floor(math.log10(raw))
    fraction = raw / power
    multiple = 1 if fraction < 1.5 else 2 if fraction < 3 else 5 if fraction < 7 else 10
    step = multiple * power
    ticks = []
    value = math.ceil(low / step) * step
    while value <= high + 1e-9:
        ticks.append(round(value, 10))
        value += step
    return ticks


def ticks_for_rows(low: float, high: float, rows: int, gap: int = 2) -> list[float]:
    """Round ticks for an axis `rows` cells tall, as many as fit with every one labelled: the
    most ticks whose rows are at least `gap` apart, so labels are evenly spaced and none is
    left out."""
    for count in range(max(2, rows // gap), 1, -1):
        ticks = [tick for tick in nice_ticks(low, high, count) if low <= tick <= high]
        tick_rows = [round((high - tick) / (high - low) * (rows - 1)) for tick in ticks]
        spacing = [
            earlier - later for later, earlier in zip(tick_rows, tick_rows[1:], strict=False)
        ]
        if len(ticks) >= 2 and all(abs(step) >= gap for step in spacing):
            return ticks
    return [low, high]


def tick_decimals(ticks: list[float], cap: int = 4) -> int:
    """Decimals needed to tell neighbouring ticks apart."""
    if len(ticks) < 2:
        return 0
    step = abs(ticks[1] - ticks[0])
    if not step > 0:
        return 0
    return max(0, min(cap, -math.floor(math.log10(step) + 1e-9)))
