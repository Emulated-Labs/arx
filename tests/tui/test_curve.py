"""The curve math behind the score chart: which submissions count, which set a new best, the
staircase in either direction and its box-drawing characters, round ticks, and the marks the
chart draws (filled for a new best, hollow for the rest, one metric at a time), and the
leaderboard order."""

import io
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from rich.console import Console

from arx.tui.chart import ChartView, ScorePlot, staircase_cells
from arx.tui.curve import (
    hours_of,
    marks,
    nice_ticks,
    ranked,
    staircase,
    tick_decimals,
    ticks_for_rows,
)
from arx.tui.document import Colors
from arx.tui.glyphs import (
    BOTTOM_LEFT,
    BOTTOM_RIGHT,
    BULLET,
    HAIRLINE,
    HOLLOW,
    SEPARATOR,
    TEE_LEFT,
    TOP_RIGHT,
)
from arx.tui.source import MetricSpec, RunStatus, Submission
from tests.tui.fakes import load_status

START = datetime(2026, 9, 26, 20, 5, tzinfo=UTC)
PUBLIC = MetricSpec("public", "public score")
PRIVATE = MetricSpec("private", "private score")
TIME = MetricSpec("seconds_per_prompt", "time per prompt", "s", higher_is_better=False)


def submission(
    ident: str,
    minutes: float,
    public: float | None,
    private: float | None,
    status: str = "scored",
    seconds: float | None = None,
) -> Submission:
    reward = {"public": public, "private": private, "seconds_per_prompt": seconds}
    return Submission(
        id=ident,
        label="",
        status=status,
        public=public,
        private=private,
        submitted_at=START + timedelta(minutes=minutes),
        finished_at=None,
        reward={key: value for key, value in reward.items() if value is not None},
    )


SUBMISSIONS = [
    submission("s0003", 90, 0.70, 0.66),
    submission("s0001", 30, 0.50, 0.52),
    submission("s0002", 60, 0.40, 0.55),
    submission("s0004", 100, None, None, status="failed"),
    submission("s0005", 120, 0.70, 0.71),
    submission("s0006", 150, float("nan"), 0.60),
]


def test_marks_are_in_time_order_and_flag_what_raised_the_best() -> None:
    public = marks(SUBMISSIONS, PUBLIC, START)

    assert [mark.submission.id for mark in public] == ["s0001", "s0002", "s0003", "s0005"]
    assert [mark.improved for mark in public] == [True, False, True, False]
    assert [mark.x for mark in public] == [0.5, 1.0, 1.5, 2.0]
    assert [mark.submission.id for mark in staircase(public)] == ["s0001", "s0003"]


def test_the_metric_chooses_the_value() -> None:
    private = marks(SUBMISSIONS, PRIVATE, START)

    assert [mark.y for mark in private] == [0.52, 0.55, 0.66, 0.71, 0.60]
    assert [mark.improved for mark in private] == [True, True, True, True, False]
    assert PUBLIC.value(SUBMISSIONS[5]) is None
    assert PUBLIC.value(SUBMISSIONS[3]) is None


def test_lower_is_better_steps_down() -> None:
    losses = [submission("a", 10, 3.0, 3.1), submission("b", 20, 2.5, 2.4)]
    losses.append(submission("c", 30, 2.7, 2.2))

    lower = marks(losses, replace(PUBLIC, higher_is_better=False), START)

    assert [mark.improved for mark in lower] == [True, True, False]
    assert replace(PUBLIC, higher_is_better=False).best([mark.y for mark in lower]) == 2.5


def test_wall_clock_marks_are_hours_since_the_epoch() -> None:
    wall = marks(SUBMISSIONS[:1], PUBLIC, None)

    assert wall[0].x == hours_of(START + timedelta(minutes=90), None)
    assert abs(wall[0].x * 3600 - (START + timedelta(minutes=90)).timestamp()) < 1e-6


def test_ticks_are_round_and_cover_the_range() -> None:
    assert nice_ticks(0.0, 1.0, 5) == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    assert nice_ticks(0.793, 0.873, 4) == [0.8, 0.82, 0.84, 0.86]
    assert nice_ticks(0, 12.7, 4) == [0, 5, 10]
    assert nice_ticks(3.0, 3.0, 4) == [3.0, 3.2, 3.4, 3.6, 3.8, 4.0]
    assert tick_decimals([0.8, 0.82, 0.84]) == 2
    assert tick_decimals([0, 5, 10]) == 0


def draw(status: RunStatus, view: ChartView, width: int = 60, height: int = 16) -> list[str]:
    plot = ScorePlot(status, view, Colors({}, True), width, height, live=False)
    console = Console(width=width, record=True, file=io.StringIO())
    console.print(plot)
    return console.export_text().splitlines()


def test_the_staircase_climbs_with_corners_to_each_new_best() -> None:
    """The owner's preview, in miniature: a run at each best, a corner and a climb to the next."""
    steps = marks(
        [submission("a", 0, 1.0, 1.0), submission("b", 30, 3.0, 3.0)],
        PUBLIC,
        START,
    )

    cells = staircase_cells(steps, 1.0, lambda x: round(x * 8), lambda y: round((3.0 - y) * 2))

    assert [cells[(column, 4)] for column in (1, 2, 3)] == [HAIRLINE] * 3
    assert cells[(4, 4)] == BOTTOM_RIGHT
    assert [cells[(4, row)] for row in (1, 2, 3)] == [SEPARATOR] * 3
    assert (4, 0) not in cells
    assert [cells[(column, 0)] for column in range(5, 9)] == [HAIRLINE] * 4


def test_a_lower_is_better_staircase_steps_down() -> None:
    steps = marks(
        [submission("a", 0, 3.0, 3.0), submission("b", 30, 1.0, 1.0)],
        replace(PUBLIC, higher_is_better=False),
        START,
    )

    cells = staircase_cells(steps, 0.5, lambda x: round(x * 8), lambda y: round((3.0 - y) * 2))

    assert cells[(4, 0)] == TOP_RIGHT
    assert [cells[(4, row)] for row in (1, 2, 3)] == [SEPARATOR] * 3


def test_the_chart_draws_only_filled_and_hollow_diamonds_and_box_drawing() -> None:
    status = replace(load_status(), submissions=tuple(SUBMISSIONS), created_at=START)

    public = "\n".join(draw(status, ChartView(metric_key="public")))
    private = "\n".join(draw(status, ChartView(metric_key="private")))

    # Counted on the plot only: the caption's legend shows one of each.
    public_plot = public.rsplit("\n", 1)[0]
    private_plot = private.rsplit("\n", 1)[0]
    assert public_plot.count(BULLET) == 2 and public_plot.count(HOLLOW) == 2
    assert private_plot.count(BULLET) == 4 and private_plot.count(HOLLOW) == 1
    assert BOTTOM_RIGHT in public and TEE_LEFT in public and BOTTOM_LEFT in public
    assert "public score, higher is better" in public
    assert "private score" in private
    assert not any(0x2800 <= ord(character) <= 0x28FF for character in public + private)


def test_every_y_tick_is_labelled_and_evenly_spaced() -> None:
    """The tick step comes from the plot's height, so no label is ever dropped: the labels are
    consecutive round values, a whole step apart, with a free row between neighbours."""
    scores = [18.91, 53.55, 68.25, 51.0, 31.59, 65.93, 102.4, 121.5, 140.2, 159.5]
    status = load_status()
    items = [
        submission(f"s{index:04d}", 10 * index, score, score)
        for index, score in enumerate(scores, start=1)
    ]
    status = replace(status, submissions=tuple(items), created_at=START)

    for height in (10, 16, 22, 30):
        lines = draw(status, ChartView(), height=height)[: height - 3]
        labelled = [
            (row, float(line.split()[0])) for row, line in enumerate(lines) if TEE_LEFT in line
        ]
        values = [value for _, value in labelled]
        steps = {
            round(earlier - later, 6) for earlier, later in zip(values, values[1:], strict=False)
        }
        rows = [row for row, _ in labelled]

        assert len(values) >= 3
        assert len(steps) == 1
        assert all(later - earlier >= 2 for earlier, later in zip(rows, rows[1:], strict=False))


def test_ticks_for_rows_fit_the_height() -> None:
    assert ticks_for_rows(0, 100, 11) == [0, 20, 40, 60, 80, 100]
    assert ticks_for_rows(0, 100, 21) == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert ticks_for_rows(0, 100, 5) == [0, 50, 100]


TIMED = [
    submission("s0001", 30, 0.50, 0.52, seconds=2.4),
    submission("s0002", 60, 0.40, 0.55, seconds=1.1),
    submission("s0003", 90, 0.70, 0.66, seconds=1.6),
    submission("s0004", 100, None, None, status="grading"),
    submission("s0005", 120, 0.70, 0.71, seconds=0.9),
]


def test_a_leaderboard_ranks_best_first_in_the_metrics_direction() -> None:
    by_score = [item.id for item in ranked(TIMED, PUBLIC)]
    by_time = [item.id for item in ranked(TIMED, TIME)]

    # Higher is better: the tie at 0.70 goes to the earlier submission; grading comes last.
    assert by_score == ["s0003", "s0005", "s0001", "s0002", "s0004"]

    # Lower is better: the fastest first.
    assert by_time == ["s0005", "s0002", "s0003", "s0001", "s0004"]


def test_a_lower_is_better_metric_draws_in_its_unit_and_names_its_direction() -> None:
    status = replace(
        load_status(),
        submissions=tuple(TIMED),
        created_at=START,
        metrics=(PUBLIC, PRIVATE, TIME),
    )

    lines = draw(status, ChartView(metric_key="seconds_per_prompt"), width=70)
    plot = "\n".join(lines[:-1])

    assert "time per prompt, lower is better" in lines[-1]
    assert any(line.split()[0].endswith("s") for line in lines if TEE_LEFT in line)

    # 2.4 then 1.1 then 0.9 set new bests (down); 1.6 does not.
    assert plot.count(BULLET) == 3 and plot.count(HOLLOW) == 1
    assert TOP_RIGHT in plot


def test_a_status_without_declared_metrics_ranks_on_the_two_scores() -> None:
    status = replace(load_status(), metrics=())

    assert [metric.label for metric in status.ranking] == ["public score", "private score"]
    assert status.metric("seconds_per_prompt") is None
    assert ChartView(metric_key="seconds_per_prompt").metric_of(status).key == "public"


def gated(ident: str, minutes: float, public: float, seconds: float, **gates: float) -> Submission:
    """A scored submission that reports gates (1 passed, 0 failed) with its reward."""
    base = submission(ident, minutes, public, public, seconds=seconds)
    return replace(base, reward={**base.reward, **gates})


def test_a_submission_passes_on_its_gates_or_else_its_valid_flag() -> None:
    assert gated("a", 1, 0.5, 1.0, gate_build=1.0, gate_policing=1.0).passed
    assert not gated("b", 1, 0.0, 1.0, gate_build=1.0, gate_policing=0.0).passed

    # No gate keys: the valid flag decides, and a task reporting neither counts every score.
    assert gated("c", 1, 0.5, 1.0, valid=1.0).passed
    assert not gated("d", 1, 0.5, 1.0, valid=0.0).passed
    assert gated("e", 1, 0.5, 1.0).passed

    # Only a scored submission can pass.
    assert not submission("f", 1, None, None, status="grading").passed


GATED = [
    gated("s0001", 30, 0.50, 2.4, gate_policing=1.0),
    gated("s0002", 60, 0.00, 0.3, gate_policing=0.0),
    gated("s0003", 90, 0.70, 1.6, gate_policing=1.0),
]


def test_a_submission_that_failed_a_gate_never_ranks_or_sets_a_best() -> None:
    status = replace(
        load_status(),
        submissions=tuple(GATED),
        created_at=START,
        metrics=(PUBLIC, PRIVATE, TIME),
    )

    # Its 0.3s is the fastest, but the leaderboard puts it after the ranked ones.
    assert [item.id for item in ranked(GATED, TIME)] == ["s0003", "s0001", "s0002"]
    assert status.best_of(TIME) == 1.6

    # On a score it is still drawn (its zero means something), hollow; on a time it is not.
    public = marks(GATED, PUBLIC, START, show_failed=True)
    assert [(mark.submission.id, mark.improved) for mark in public] == [
        ("s0001", True),
        ("s0002", False),
        ("s0003", True),
    ]
    timed = marks(GATED, TIME, START, show_failed=False)
    assert [(mark.submission.id, mark.improved) for mark in timed] == [
        ("s0001", True),
        ("s0003", True),
    ]
    lines = draw(status, ChartView(metric_key="seconds_per_prompt"), width=70)
    plot = "\n".join(lines[:-1])
    assert plot.count(BULLET) == 2 and plot.count(HOLLOW) == 0
