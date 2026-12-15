"""Scores, drawn the same way wherever they show: the run page, the transcript's scores chip and
its scores overlay. Every one of them says when the scores were read, since they come from the
judge on a timer (or from the cache when the judge is out of reach).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.widget import Widget
from textual.widgets import DataTable

from arx.tui.chart import ChartView
from arx.tui.curve import ranked
from arx.tui.document import Colors
from arx.tui.format import format_duration, format_metric, time_since
from arx.tui.glyphs import BULLET
from arx.tui.source import MetricSpec, RunStatus, Submission
from arx.tui.widgets import (
    VimTable,
    highlighted_row_key,
    muted,
    stat_line,
    status_line,
    status_text,
    sync_rows,
    theme_style,
)

# The table's columns around the metrics, as (key, header). A metric's column key is
# `metric:<reward key>`.
LEADING_COLUMNS = (("mark", ""), ("id", "id"), ("label", "label"), ("status", "status"))
TRAILING_COLUMNS = (("submitted", "submitted"), ("graded", "graded in"), ("error", "error"))

# DataTable pads each cell by one column on either side.
CELL_PADDING = 2

# The narrowest an error column is worth showing, cropped.
MIN_ERROR_WIDTH = 10
FAILED_GATE = "failed gate"
IN_PROGRESS = ("grading", "queued")


def colors_of(widget: Widget) -> Colors:
    """The active theme's resolved colours, for renderables that cannot read `$token` markup."""
    app = widget.app
    dark = bool(getattr(app.current_theme, "dark", True))
    return Colors(app.theme_variables, dark)


class SubmissionsTable(VimTable):
    """The submissions leaderboard: a row table whose cells keep their own colours under the
    cursor (so the best mark stays green on the selected row), and which fits its columns to
    its width again whenever that changes."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(cursor_foreground_priority="renderable", **kwargs)
        self.shown: RunStatus | None = None
        self.layout_key: tuple[tuple[str, str, int], ...] = ()

        # How the rows are ordered (ranked or not, by which metric): when that changes, the
        # cursor keeps its place rather than following its row.
        self.order_key: tuple[bool, str] | None = None

    def on_resize(self, event: events.Resize) -> None:
        if self.shown is not None:
            fill_submissions(self, self, self.shown)


def column_key(metric: MetricSpec) -> str:
    return f"metric:{metric.key}"


def fill_submissions(table: DataTable[object], widget: Widget, status: RunStatus) -> None:
    """The submissions as a leaderboard for the metric the app shows: rows in time order or
    ranked best first, the best submission that passed its gates marked in the first column.
    The id, label, status, public and private scores and the shown metric always have a column;
    the other metrics (by their short names), the times and the error follow only as far as the
    table's width allows, so it never scrolls sideways."""
    view = getattr(widget.app, "chart_view", ChartView())
    metric = view.metric_of(status)
    best = status.best_of(metric)
    best_id = next(
        (
            item.id
            for item in status.submissions
            if best is not None and metric.ranked_value(item) == best
        ),
        None,
    )
    order = ranked(status.submissions, metric) if view.ranked else list(status.submissions)
    rows = [
        submission_cells(widget, submission, status, metric, submission.id == best_id)
        for submission in order
    ]

    headers = submission_headers(widget, status, metric)
    widths = {
        key: max([cell_width(header), *(cell_width(row[key]) for row in rows)])
        for key, header in headers.items()
    }
    available = table.size.width - table.styles.scrollbar_size_vertical if table.size.width else 0
    kept = fit_columns(status, metric, widths, available)

    # New columns mean a new table; the cursor's row and the scroll carry over to it.
    previous = highlighted_row_key(table)
    scroll_y = table.scroll_y
    layout_key = tuple((key, str(headers[key]), width) for key, width in kept.items())
    relayout = getattr(table, "layout_key", None) != layout_key or not table.columns
    if relayout:
        table.clear(columns=True)
        for key, width in kept.items():
            table.add_column(headers[key], width=width, key=key)
        if isinstance(table, SubmissionsTable):
            table.layout_key = layout_key

    order_key = (view.ranked, metric.key)
    follow = getattr(table, "order_key", order_key) in (None, order_key)
    if isinstance(table, SubmissionsTable):
        table.shown = status
        table.order_key = order_key

    cells = [
        (submission.id, tuple(row[key] for key in kept))
        for submission, row in zip(order, rows, strict=True)
    ]
    sync_rows(table, cells, follow=follow, cursor_key=previous)
    if relayout and scroll_y:
        table.call_after_refresh(table.scroll_to, y=scroll_y, animate=False)


def submission_headers(
    widget: Widget,
    status: RunStatus,
    metric: MetricSpec,
) -> dict[str, Text | str]:
    """Every column's header in table order: a metric by its short name, the shown one by its
    full label in bold."""
    headers: dict[str, Text | str] = dict(LEADING_COLUMNS)
    for item in status.ranking:
        if item.key == metric.key:
            style = f"bold {theme_style(widget, 'text-primary')}"
            headers[column_key(item)] = Text(item.label, style=style)
        else:
            headers[column_key(item)] = item.header
    headers.update(TRAILING_COLUMNS)
    return headers


def fit_columns(
    status: RunStatus,
    metric: MetricSpec,
    widths: dict[str, int],
    available: int,
) -> dict[str, int]:
    """Which columns fit in `available` cells (0 when the table has no width yet: all of them),
    in table order with their content widths. The required ones always stay; the other metrics
    in the task's order, then the times, then a cropped error take what is left."""
    required = [key for key, _header in LEADING_COLUMNS]
    required += [column_key(item) for item in status.ranking if status.is_score(item)]
    required.append(column_key(metric))
    optional = [column_key(item) for item in status.ranking if column_key(item) not in required]
    optional += [key for key, _header in TRAILING_COLUMNS]

    kept = {key: widths[key] for key in required}
    used = sum(width + CELL_PADDING for width in kept.values())
    for key in optional:
        width = widths[key]
        room = available - used - CELL_PADDING
        if available and width > room:
            if key != "error" or room < MIN_ERROR_WIDTH:
                continue
            width = room
        kept[key] = width
        used += width + CELL_PADDING
    return {key: kept[key] for key in widths if key in kept}


def cell_width(cell: object) -> int:
    return cell.cell_len if isinstance(cell, Text) else cell_len(str(cell))


def submission_cells(
    widget: Widget,
    submission: Submission,
    status: RunStatus,
    metric: MetricSpec,
    best: bool,
) -> dict[str, object]:
    """One submission as a table row, by column key: marked when it is the best in the shown
    metric (that value bold too), its id starred in bold when it is the agent's current choice
    (as `submit --list` and `arx status` star it), its value in every metric (muted when it
    failed a gate, and its status says so), when it came in (time into the run), how long its
    grading took, and the first line of any error."""
    success = theme_style(widget, "accent-success")
    marker = Text(BULLET, style=success) if best else ""
    failed = submission.status == "scored" and not submission.passed
    shown_status = FAILED_GATE if failed else submission.status
    submitted = ""
    if submission.submitted_at is not None and status.created_at is not None:
        elapsed = (submission.submitted_at - status.created_at).total_seconds()
        submitted = f"+{format_duration(elapsed)}"
    graded = ""
    if submission.finished_at is not None and submission.submitted_at is not None:
        grading_time = (submission.finished_at - submission.submitted_at).total_seconds()
        graded = format_duration(grading_time)
    error = submission.error.splitlines()[0][:60] if submission.error else ""

    chosen = submission.id == status.chosen_id
    submission_id = submission.id + ("*" if chosen else "")
    id_style = f"bold {theme_style(widget, 'text-primary')}" if chosen else ""
    cells: dict[str, object] = {
        "mark": marker,
        "id": Text(submission_id, style=id_style),
        "label": submission.label,
        "status": status_text(widget, shown_status, styles={FAILED_GATE: "$warning"}),
    }
    for item in status.ranking:
        shown = format_metric(item.value(submission), item.unit)
        if item.key == metric.key and best:
            cells[column_key(item)] = Text(shown, style=f"bold {success}")
        elif failed or item.value(submission) is None:
            cells[column_key(item)] = muted(widget, shown, "gray-dim")
        elif item.key == status.private_key:
            cells[column_key(item)] = muted(widget, shown, "gray-bright")
        else:
            cells[column_key(item)] = shown
    cells["submitted"] = muted(widget, submitted)
    cells["graded"] = muted(widget, graded)
    cells["error"] = Text(error, style=theme_style(widget, "accent-error"))
    return cells


def read_note(read_at: datetime | None, fresh: bool) -> str:
    """When the scores were read, and whether that is from the cache."""
    if read_at is None:
        return "[$gray-dim]not read yet[/]"
    age = f"read {time_since(read_at)} ago"
    if fresh:
        return f"[$gray]{age}[/]"
    return f"[$warning]{age}, cached[/]"


def scores_chip(status: RunStatus | None, read_at: datetime | None, fresh: bool) -> str:
    """The transcript page's two-line summary, top right: the best public score and the final
    pick on the first line, what is still being graded and when all this was read on the
    second."""
    if status is None:
        return f"[$gray]Scores:[/] [$gray-dim]none yet[/]\n{read_note(read_at, fresh)}"
    best = format_metric(status.best_public, "")
    final = "-"
    if status.final_id is not None:
        final_public = format_metric(status.final_public, "")
        final = f"{status.final_id} {final_public}"
    waiting = sum(1 for item in status.submissions if item.status in IN_PROGRESS)
    first = stat_line([("Best", best), ("Final", final)])
    grading = f"[$accent-running]{waiting} grading[/]" if waiting else ""
    second = status_line([f"[$gray]{len(status.submissions)} submitted[/]", grading])
    note = read_note(read_at, fresh)
    return f"{first}\n{status_line([second, note])}"
