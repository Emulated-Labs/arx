"""The score-over-time chart: one widget, used on the run page and in the scores overlay.

One metric at a time: the public score first (what the agent sees), then `v` steps through the
private score and every metric the task declares (time per prompt, memory, ...). Each is drawn
with the TUI's own marks in that metric's direction: a filled diamond for each submission that
set a new best so far, and a hollow one for each that stayed below the line. The best so far is
a staircase of box-drawing characters over the marks: a horizontal run at each best, a corner
and a vertical climb where the next best was set, and for a live run, a run on to now. The y
axis has round ticks on tee marks, in the metric's unit; the x axis hours since the run started
(or the wall clock, `w`). The plot fills the box it is given.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from rich.console import Console, ConsoleOptions, RenderableType, RenderResult
from rich.text import Text
from textual.widget import Widget

from arx.tui.curve import (
    SECONDS_PER_HOUR,
    Mark,
    hours_of,
    marks,
    nice_ticks,
    staircase,
    tick_decimals,
    ticks_for_rows,
)
from arx.tui.document import Colors
from arx.tui.format import format_metric
from arx.tui.glyphs import (
    BOTTOM_LEFT,
    BOTTOM_RIGHT,
    BULLET,
    ELLIPSIS,
    HAIRLINE,
    HOLLOW,
    SEPARATOR,
    SPINNER,
    TEE_LEFT,
    TOP_RIGHT,
)
from arx.tui.source import MetricSpec, RunStatus

# Rows under the plot: the x axis, its labels, and the caption.
FOOTER_ROWS = 3
MIN_PLOT_ROWS = 3
MIN_PLOT_COLUMNS = 12


@dataclass(frozen=True)
class ChartView:
    """How scores are shown everywhere: which metric (by key; a task without it shows its
    first, the public score), hours since the run started or wall clock, and whether the
    submissions are listed in time order or ranked by the metric."""

    metric_key: str = "public"
    time_mode: str = "hours"
    ranked: bool = False

    def metric_of(self, status: RunStatus) -> MetricSpec:
        return status.metric(self.metric_key) or status.ranking[0]


Cells = dict[tuple[int, int], tuple[str, str]]


def staircase_cells(
    steps: list[Mark],
    x_end: float,
    column_of: Callable[[float], int],
    row_of: Callable[[float], int],
) -> dict[tuple[int, int], str]:
    """The best-so-far line as characters by (column, row): a horizontal run at each best,
    then at the next best's column a corner turning from the run towards it and a vertical
    climb to it (the new best's own cell is left for its diamond), and after the last best a
    run to `x_end`. A higher best is up, so the corner turns up; a lower one turns down."""
    line: dict[tuple[int, int], str] = {}

    def run(row: int, first: int, last: int) -> None:
        for column in range(first, last + 1):
            line[(column, row)] = HAIRLINE

    for current, following in zip(steps, steps[1:], strict=False):
        row, next_row = row_of(current.y), row_of(following.y)
        start, turn = column_of(current.x), column_of(following.x)
        run(row, start + 1, turn - 1)
        if next_row == row:
            run(row, turn, turn)
            continue
        if turn > start:
            line[(turn, row)] = BOTTOM_RIGHT if next_row < row else TOP_RIGHT
        upward = next_row < row
        for climb in range(next_row + 1, row) if upward else range(row + 1, next_row):
            line[(turn, climb)] = SEPARATOR
    last = steps[-1]
    run(row_of(last.y), column_of(last.x) + 1, column_of(x_end))
    return line


class ScorePlot:
    """The chart as a Rich renderable of an exact size, `width` x `height` cells."""

    def __init__(
        self,
        status: RunStatus,
        view: ChartView,
        colors: Colors,
        width: int,
        height: int,
        live: bool,
    ) -> None:
        self.status = status
        self.view = view
        self.colors = colors
        self.width = width
        self.height = height
        self.live = live
        self.metric = view.metric_of(status)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        """Scale the marks into the cells, then yield the plot one row at a time with its y
        labels in a left gutter, and under it the x axis, its labels and the caption."""
        colors = self.colors
        status = self.status
        view = self.view
        origin = status.created_at if view.time_mode == "hours" else None
        metric = view.metric_of(status)
        self.metric = metric
        show_failed = status.is_score(metric)
        all_marks = marks(status.submissions, metric, origin, show_failed)
        if not all_marks:
            yield Text(f"no scored submissions yet ({metric.label})", style=colors["gray-dim"])
            return

        # While the run is live the best so far holds until now.
        x_end = hours_of(datetime.now(UTC), origin) if self.live else all_marks[-1].x
        xs = [mark.x for mark in all_marks] + [x_end]
        x_low, x_high = min(xs), max(xs)
        if view.time_mode == "hours":
            x_low = min(0.0, x_low)
        if not x_high > x_low:
            x_high = x_low + 1
        ys = [mark.y for mark in all_marks]
        y_low, y_high = min(ys), max(ys)
        pad = (y_high - y_low) * 0.05 or abs(y_high) * 0.05 or 0.05
        y_low, y_high = y_low - pad, y_high + pad

        plot_rows = max(self.height - FOOTER_ROWS, MIN_PLOT_ROWS)
        y_ticks = ticks_for_rows(y_low, y_high, plot_rows)
        y_labels = [format_metric(tick, metric.unit) for tick in y_ticks]
        gutter = max((len(label) for label in y_labels), default=1) + 2
        plot_columns = max(self.width - gutter, MIN_PLOT_COLUMNS)

        def column_of(x: float) -> int:
            return round((x - x_low) / (x_high - x_low) * (plot_columns - 1))

        def row_of(y: float) -> int:
            return round((y_high - y) / (y_high - y_low) * (plot_rows - 1))

        steps = staircase(all_marks)
        line = staircase_cells(steps, min(x_end, x_high), column_of, row_of)
        marked = self.mark_cells(all_marks, column_of, row_of)
        tick_rows = {row_of(tick): label for tick, label in zip(y_ticks, y_labels, strict=True)}

        for row in range(plot_rows):
            label = tick_rows.get(row)
            text = Text((label or "").rjust(gutter - 2) + " ", style=colors["gray"], no_wrap=True)
            axis_mark = TEE_LEFT if label is not None else SEPARATOR
            text.append(axis_mark, style=colors["selection-border"])
            for column in range(plot_columns):
                if (column, row) in marked:
                    glyph, token = marked[(column, row)]
                    text.append(glyph, style=colors[token])
                elif (column, row) in line:
                    text.append(line[(column, row)], style=colors["accent-system"])
                else:
                    text.append(" ")
            yield text

        axis = Text(" " * (gutter - 1), no_wrap=True)
        axis.append(BOTTOM_LEFT + HAIRLINE * plot_columns, style=colors["selection-border"])
        yield axis
        yield self.x_labels(gutter, plot_columns, x_low, x_high, column_of)
        yield self.caption(gutter)

    def mark_cells(
        self,
        all_marks: list[Mark],
        column_of: Callable[[float], int],
        row_of: Callable[[float], int],
    ) -> Cells:
        """A filled diamond on each new best, a hollow one on each submission below the line;
        hollow ones first, so a new best wins a shared cell."""
        cells: Cells = {}
        for mark in sorted(all_marks, key=lambda item: item.improved):
            cell = (column_of(mark.x), row_of(mark.y))
            cells[cell] = (BULLET, "accent-system") if mark.improved else (HOLLOW, "gray-bright")
        return cells

    def x_labels(
        self,
        gutter: int,
        plot_columns: int,
        x_low: float,
        x_high: float,
        column_of: Callable[[float], int],
    ) -> Text:
        """Round values under the axis, each centred on its column and dropped when it would
        run into the one before."""
        ticks = nice_ticks(x_low, x_high, max(2, plot_columns // 12))
        ticks = [tick for tick in ticks if x_low <= tick <= x_high]
        decimals = tick_decimals(ticks)
        labels = [" "] * (gutter + plot_columns + 8)
        free_from = 0
        for tick in ticks:
            label = self.x_label(tick, decimals)
            start = max(gutter + column_of(tick) - len(label) // 2, 0)
            if start < free_from or start + len(label) > len(labels):
                continue
            labels[start : start + len(label)] = list(label)
            free_from = start + len(label) + 1
        return Text("".join(labels).rstrip(), style=self.colors["gray"], no_wrap=True)

    def x_label(self, value: float, decimals: int) -> str:
        if self.view.time_mode == "wall":
            moment = datetime.fromtimestamp(value * SECONDS_PER_HOUR).astimezone()
            return f"{moment:%H:%M}"
        return f"{value:g}h" if float(value).is_integer() else f"{value:.{decimals}f}h"

    def caption(self, gutter: int) -> Text:
        """Which metric is shown and which way is better, then what the marks mean when there
        is room for it. The x labels already say hours (`1h`) or the wall clock (`14:30`)."""
        colors = self.colors
        metric = self.metric
        text = Text(" " * gutter, no_wrap=True, overflow="crop")
        text.append(f"{metric.label}, {metric.direction}", style=colors["gray"])
        legend = Text("  ")
        legend.append(BULLET, style=colors["accent-system"])
        legend.append(" new best  ", style=colors["gray"])
        legend.append(HOLLOW, style=colors["gray-bright"])
        legend.append(" below the best", style=colors["gray"])
        if text.cell_len + legend.cell_len <= self.width:
            text.append_text(legend)
        return text


class ScoreChart(Widget):
    """The chart widget: give it a run's status with `show`; it redraws at its own size and
    with the app's current split and time axis whenever either changes."""

    def __init__(self, id: str | None = None) -> None:  # noqa: A002  Textual's parameter name
        super().__init__(id=id, classes="score-chart")
        self.status: RunStatus | None = None
        self.live = False

    def show(self, status: RunStatus | None, live: bool) -> None:
        self.status = status
        self.live = live
        self.refresh()

    def render(self) -> RenderableType:
        app = self.app
        dark = bool(getattr(app.current_theme, "dark", True))
        colors = Colors(app.theme_variables, dark)
        view = getattr(app, "chart_view", ChartView())
        if self.status is None:
            # The page's loading line: a spinner frame in accent-running, the word in gray.
            text = Text(SPINNER, style=colors["accent-running"])
            text.append(f" scores{ELLIPSIS}", style=colors["gray"])
            return text
        size = self.content_size
        return ScorePlot(self.status, view, colors, size.width, size.height, self.live)
