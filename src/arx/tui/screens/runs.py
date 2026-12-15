"""The runs page: every run as `arx ls` lists it, with the boxes and the Modal judges below.

Runs are listed live first (running, starting, waiting), then paused, then any other state, then
stopped and finished, and last the runs whose box is off; newest first within each.

The listing comes through the store on a timer and on `r`, in a worker (it makes an EC2 call
and an ssh call per box). The cached listing shows at once when the page starts, and stays when
a fresh one cannot be read. Each run's best public score follows in a second job, since it needs
every run's judge records and the table should not wait for them. The Boxes pane says, for each
running box, when it last answered or since when it has not.
"""

from __future__ import annotations

import time
from datetime import datetime

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.coordinate import Coordinate
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import DataTable, Input, Static

from arx.tui.format import clip, format_budget_time, format_metric, time_since
from arx.tui.glyphs import BULLET
from arx.tui.messages import Failed, Loaded
from arx.tui.source import (
    DORMANT,
    BoxRow,
    Listing,
    MetricSpec,
    RunRow,
    RunStatus,
    status_rank,
)
from arx.tui.store import Contact, Snapshot
from arx.tui.widgets import (
    BOX_STYLE,
    PromptBox,
    VimTable,
    add_columns,
    app_of,
    chip,
    failure,
    key_hint,
    loading,
    muted,
    status_line,
    status_text,
    sync_rows,
    theme_style,
)

RUN_COLUMNS = ("run", "task", "agent", "box", "status", "time", "best")

# Widest a cell may grow before it is cut; the run name is the one column always shown whole.
TASK_WIDTH = 18
AGENT_WIDTH = 16
APP_WIDTH = 34
BOX_COLUMNS = ("box", "region", "type", "state", "runs", "up", "contact")
JUDGE_COLUMNS = ("app", "task", "runs", "created")
TABLES = ("#runs-table", "#boxes-table", "#judges-table")

# The judges pane's one row when no judge is up (rows are keyed, so it needs a key too).
NO_JUDGES = "-"


class RunsView(Vertical):
    BINDINGS = [
        Binding("slash", "focus_filter", "filter", show=False),
        Binding("s", "toggle_active", "active", show=False),
        Binding("v", "app.cycle_metric", "metric", show=False),
        Binding("tab", "next_table(1)", "next pane", show=False),
        Binding("shift+tab", "next_table(-1)", "previous pane", show=False),
        Binding("t", "tail", "tail", show=False),
        Binding("p", "pause_or_resume", "pause", show=False),
        Binding("X", "stop_run", "stop", show=False),
        Binding("a", "attach", "attach", show=False),
        Binding("B", "start_box", "start box", show=False),
        Binding("S", "stop_box", "stop box", show=False),
        Binding("escape", "escape", "table", show=False),
    ]

    crumbs = "runs"

    def __init__(self, id: str) -> None:  # noqa: A002  Textual's own parameter name
        super().__init__(id=id)
        self.listing = Listing()

        # The runs in table order: those that pass the filter, liveliest first (`run_order`).
        self.rows: list[RunRow] = []
        self.shown: list[RunRow] = []

        # Each run's latest status, for its best in whichever metric the app shows.
        self.statuses: dict[str, RunStatus | None] = {}
        self.filter_text = ""
        self.active_only = False
        self.is_loading = False

        # The statuses of the listed runs, read after a fresh listing: one batch at a time. A
        # run that is over is read once (its scores no longer move) and one whose box is off
        # never (nothing can reach it); those show their cached scores.
        self._reading_statuses = False
        self._read_once: set[str] = set()

        # A refresh asked for while a listing is on its way waits for it, then runs once.
        self._again = False
        self.refreshed_at: datetime | None = None
        self.fresh = False
        self.error = ""
        self.last_seconds = 0.0
        self._timer: Timer | None = None
        self._request = 0

    @property
    def footer_hints(self) -> str:
        hints = [
            ("j/k", "run"),
            ("Enter", "open"),
            ("t", "tail"),
            ("p", "pause"),
            ("X", "stop"),
            ("a", "attach"),
            ("Tab", "boxes"),
            ("/", "filter"),
            ("v", "metric"),
            ("?", "help"),
        ]
        return key_hint(hints)

    def compose(self) -> ComposeResult:
        with Horizontal(classes="filter-bar"):
            field = Input(
                placeholder="filter by run, task, agent or box; Enter applies",
                id="runs-filter",
            )
            yield PromptBox(field)
            yield Static("", classes="chips", id="runs-chips")

        runs = VimTable(id="runs-table")
        runs.border_title = "Runs"
        add_columns(runs, RUN_COLUMNS, {})
        yield runs

        with Horizontal(id="runs-lower"):
            boxes = VimTable(id="boxes-table")
            boxes.border_title = "Boxes"
            add_columns(boxes, BOX_COLUMNS, {})
            yield boxes
            judges = VimTable(id="judges-table")
            judges.border_title = "Judges"
            add_columns(judges, JUDGE_COLUMNS, {})
            yield judges
        yield Static("", classes="status-strip", id="runs-status")

    def on_mount(self) -> None:
        self.render_chips()

    def focus_primary(self) -> None:
        self.query_one("#runs-table", DataTable).focus()

    # -- loading -----------------------------------------------------------------------------

    def start(self) -> None:
        """Show the cached listing, if there is one, then read a fresh one on a timer."""
        cached = app_of(self).store.cached_listing()
        if cached is not None:
            self.adopt(cached)
        self.load()
        if self._timer is not None:
            self._timer.stop()
        self._timer = self.set_interval(app_of(self).prefs.runs_refresh_seconds, self._tick)

    def _tick(self) -> None:
        if not self.is_loading:
            self.load(quiet=True)

    def refresh_now(self) -> None:
        self.load()

    def load(self, quiet: bool = False) -> None:
        """Read a fresh listing in a worker. Never two at once: a listing makes an EC2 call
        and an ssh call per box, and one asked for while another is on its way runs after it."""
        if self.is_loading:
            self._again = True
            return
        app = app_of(self)
        self._request += 1
        self.is_loading = True
        if not quiet:
            self.set_status(loading("listing boxes, runs and judges"))
        started = time.monotonic()

        def job() -> tuple[Snapshot[Listing], float]:
            snapshot = app.store.listing()
            return snapshot, time.monotonic() - started

        app.spawn(self, "listing", self._request, job, group="listing")

    def on_loaded(self, message: Loaded) -> None:
        """A listing shows at once; a fresh one then asks for every listed run's status in a
        second job, whose answer fills the best column."""
        if message.topic == "listing" and message.key == self._request:
            snapshot, seconds = message.payload
            self.last_seconds = seconds
            self.adopt(snapshot)
            if snapshot.fresh:
                self.read_statuses()
            self.listing_done()
        elif message.topic == "run-statuses":
            self._reading_statuses = False
            self.statuses.update(message.payload)
            self.render_runs()

    def on_failed(self, message: Failed) -> None:
        if message.topic == "run-statuses":
            self._reading_statuses = False
        if message.topic == "listing" and message.key == self._request:
            self.set_status(failure(message.error))
            self.listing_done()

    def listing_done(self) -> None:
        """The listing on its way came back: run the refresh asked for meanwhile, if any."""
        self.is_loading = False
        if self._again:
            self._again = False
            self.load(quiet=True)

    def read_statuses(self) -> None:
        """Read the listed runs' statuses in a worker, for the best column: every live run, a
        run that is over once, and from the cache those that are not read and have none yet.
        One batch at a time."""
        if self._reading_statuses:
            return
        app = app_of(self)
        chosen = [run for run in self.listing.runs if self.worth_reading(run)]
        fresh = [run.run for run in chosen]
        self._read_once.update(run.run for run in chosen if run.is_over)
        cached = [
            run.run
            for run in self.listing.runs
            if run.run not in fresh and self.statuses.get(run.run) is None
        ]
        if not fresh and not cached:
            return
        self._reading_statuses = True
        store = app.store

        def job() -> dict[str, RunStatus | None]:
            statuses = store.statuses(fresh) if fresh else {}
            for run in cached:
                snapshot = store.cached_status(run)
                statuses[run] = snapshot.value if snapshot is not None else None
            return statuses

        app.spawn(self, "run-statuses", self._request, job)

    def worth_reading(self, run: RunRow) -> bool:
        """Whether a sweep should read the run afresh: never on a box that is off, once when
        the run is over, and every time while it can still change."""
        if run.status in DORMANT:
            return False
        if run.is_over:
            return run.run not in self._read_once
        return True

    def adopt(self, snapshot: Snapshot[Listing]) -> None:
        """Show a listing, fresh or cached. A failed read with nothing cached keeps what the
        page shows."""
        if snapshot.read_at is not None or not self.listing.runs:
            self.listing = snapshot.value
            self.refreshed_at = snapshot.read_at
        self.fresh = snapshot.fresh
        self.error = snapshot.error
        shown = Snapshot(self.listing, self.refreshed_at, snapshot.fresh, snapshot.error)
        app_of(self).adopt_listing(shown)
        if not snapshot.fresh:
            self.fill_cached_statuses()
        self.render_tables()
        self.render_status()

    def fill_cached_statuses(self) -> None:
        """Statuses from the cache for runs that have none yet, so a listing shown from the
        cache still has its scores (local file reads, quick enough for the UI thread)."""
        store = app_of(self).store
        for run in self.listing.runs:
            if self.statuses.get(run.run) is None:
                cached = store.cached_status(run.run)
                if cached is not None and cached.value is not None:
                    self.statuses[run.run] = cached.value

    def refresh_ages(self) -> None:
        """The contact column and the listing's age, redrawn as time passes."""
        self.render_boxes()
        self.render_status()

    def show_status(self, run: str, status: RunStatus) -> None:
        """A newer reading of a run's scores, for its best in the shown metric."""
        self.statuses[run] = status
        self.render_runs()

    def metrics(self) -> list[MetricSpec]:
        """Every metric any listed run's task ranks on, in the order they first appear, for
        `v` to step through on this page."""
        seen: dict[str, MetricSpec] = {}
        for run in self.listing.runs:
            status = self.statuses.get(run.run)
            for metric in status.ranking if status is not None else ():
                seen.setdefault(metric.key, metric)
        return list(seen.values())

    def best_cell(self, run: RunRow) -> str:
        """The run's best in the shown metric; `-` when its task does not rank on it, blank
        when its scores are not read yet."""
        status = self.statuses.get(run.run)
        if status is None:
            return ""
        metric = status.metric(app_of(self).chart_view.metric_key)
        if metric is None:
            return "-"
        return format_metric(status.best_of(metric), metric.unit)

    def best_header(self) -> str:
        """`best` and the shown metric's label, when any listed run's task has it."""
        key = app_of(self).chart_view.metric_key
        metric = next((item for item in self.metrics() if item.key == key), None)
        return f"best {metric.label}" if metric is not None else "best"

    # -- rendering ---------------------------------------------------------------------------

    def matches(self, run: RunRow) -> bool:
        """Whether the run passes the active toggle and the filter."""
        if self.active_only and run.is_over:
            return False
        haystack = f"{run.run} {run.task} {run.agent} {run.box}".lower()
        return all(word in haystack for word in self.filter_text.lower().split())

    def render_tables(self) -> None:
        self.render_runs()
        self.render_boxes()
        self.render_judges()

    def render_runs(self) -> None:
        """Bring the Runs table up to date: the runs that pass the filter, liveliest first, and
        the best column headed by the shown metric. Rows change in place, so the cursor stays
        on its row and the table where it was scrolled to."""
        table = self.query_one("#runs-table", DataTable)
        best_column = list(table.columns.values())[-1]
        header = self.best_header()
        if best_column.label.plain != header:
            best_column.label = Text(header)
            table.refresh()
        self.rows = [run for run in sorted(self.listing.runs, key=run_order) if self.matches(run)]
        self.shown = self.rows
        rows = [(run.run, self.cells(run)) for run in self.rows]
        sync_rows(table, rows)

    def cells(self, run: RunRow) -> tuple[Text | str, ...]:
        live = f"{BULLET} " if run.is_live else ""
        used = format_budget_time(run.used_seconds)
        budget = format_budget_time(run.budget_seconds)
        return (
            Text(run.run),
            muted(self, clip(run.task, TASK_WIDTH), "gray-bright"),
            clip(run.agent, AGENT_WIDTH),
            run.box,
            status_text(self, run.status, prefix=live),
            f"{used}/{budget}",
            self.best_cell(run),
        )

    def render_boxes(self) -> None:
        table = self.query_one("#boxes-table", DataTable)
        health = app_of(self).store.health
        rows = [
            (
                box.name,
                (
                    box.name,
                    muted(self, box.region or "-"),
                    muted(self, box.instance_type, "gray-bright"),
                    status_text(self, box.state, styles=BOX_STYLE),
                    str(box.active_runs),
                    box.up,
                    contact_cell(self, box, health.contact("box", box.name)),
                ),
            )
            for box in self.listing.boxes
        ]
        sync_rows(table, rows)

    def render_judges(self) -> None:
        table = self.query_one("#judges-table", DataTable)
        rows = [
            (
                judge.app,
                (
                    clip(judge.app, APP_WIDTH),
                    judge.task,
                    str(judge.active_runs),
                    muted(self, judge.created[:16]),
                ),
            )
            for judge in self.listing.judges
        ]
        error = self.listing.judge_error
        table.border_subtitle = error[:60] if error else ""
        if not self.listing.judges and not error:
            rows.append((NO_JUDGES, (muted(self, "no judges up", "gray-dim"), "", "", "")))
        sync_rows(table, rows)

    def render_chips(self) -> None:
        chips = [chip("all runs", not self.active_only), chip("active", self.active_only)]
        if self.filter_text:
            chips.append(chip(f"filter: {self.filter_text}", True))
        self.query_one("#runs-chips", Static).update("  ".join(chips))

    def render_status(self) -> None:
        """The strip under the tables: how many runs match and are active, how long the
        listing took and how old it is, and any error."""
        runs = self.listing.runs
        matching = sum(map(self.matches, runs))
        active = sum(1 for run in runs if not run.is_over)
        if self.refreshed_at is None:
            read = "[$gray-dim]not read yet[/]"
        elif self.fresh:
            read = f"listed {time_since(self.refreshed_at)} ago"
        else:
            read = f"[$warning]cached, listed {time_since(self.refreshed_at)} ago[/]"
        parts = [
            f"[$text-secondary]{matching} of {len(runs)} runs[/]",
            f"{active} active",
            read,
        ]
        if self.fresh:
            parts.insert(2, f"{self.last_seconds:.1f} s")
        if self.error:
            parts.append(failure(self.error))
        self.set_status(status_line(parts))

    def set_status(self, markup: str) -> None:
        self.query_one("#runs-status", Static).update(markup)

    # -- selection ---------------------------------------------------------------------------

    def highlighted_key(self) -> str | None:
        table = self.query_one("#runs-table", DataTable)
        if not self.rows or table.cursor_row is None or not table.row_count:
            return None
        return table.coordinate_to_cell_key(Coordinate(table.cursor_row, 0)).row_key.value

    def highlighted_run(self) -> RunRow | None:
        """The run under the cursor."""
        key = self.highlighted_key()
        return next((run for run in self.shown if run.run == key), None)

    def highlighted_box(self) -> BoxRow | None:
        """The box under the cursor; the pane lists the boxes in the listing's order (by place,
        since two boxes can share a name)."""
        table = self.query_one("#boxes-table", DataTable)
        if table.cursor_row is None or table.cursor_row >= len(self.listing.boxes):
            return None
        return self.listing.boxes[table.cursor_row]

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """The highlighted run is the current one, so 2 and 3 open its transcript and tail.
        Only while the runs page is showing: a background refresh re-highlights the table, and
        that must not replace a run opened elsewhere (or with --run)."""
        app = app_of(self)
        if event.data_table.id != "runs-table" or app.mode != "runs":
            return
        run = self.highlighted_run()
        if run is not None:
            app.current_run = run

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id != "runs-table":
            return
        run = next((item for item in self.shown if item.run == event.row_key.value), None)
        if run is not None:
            app_of(self).open_run(run)

    # -- actions -----------------------------------------------------------------------------

    def action_focus_filter(self) -> None:
        self.query_one("#runs-filter", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "runs-filter":
            return
        self.filter_text = event.value.strip()
        self.render_chips()
        self.render_runs()
        self.render_status()
        self.focus_primary()

    def action_escape(self) -> None:
        """Esc in the filter box goes back to the table without applying anything."""
        if self.query_one("#runs-filter", Input).has_focus:
            self.focus_primary()

    def action_toggle_active(self) -> None:
        self.active_only = not self.active_only
        self.render_chips()
        self.render_runs()
        self.render_status()

    def action_next_table(self, step: int) -> None:
        """Tab walks runs, boxes and judges; from the filter box it starts at the runs."""
        focused = self.app.focused
        name = f"#{focused.id}" if focused is not None else ""
        current = TABLES.index(name) if name in TABLES else -1
        target = TABLES[(current + step) % len(TABLES)]
        self.query_one(target, DataTable).focus()

    def action_tail(self) -> None:
        run = self.highlighted_run()
        if run is not None:
            app_of(self).open_tail(run)

    def action_pause_or_resume(self) -> None:
        run = self.highlighted_run()
        if run is not None:
            app_of(self).pause_or_resume(run)

    def action_stop_run(self) -> None:
        run = self.highlighted_run()
        if run is not None:
            app_of(self).stop_run(run)

    def action_attach(self) -> None:
        run = self.highlighted_run()
        if run is not None:
            app_of(self).attach(run)

    def action_start_box(self) -> None:
        box = self.highlighted_box()
        if box is None:
            return
        if box.state != "stopped":
            app_of(self).notify(f"{box.name} is {box.state}", severity="warning")
            return
        app_of(self).start_box(box.name)

    def action_stop_box(self) -> None:
        box = self.highlighted_box()
        if box is None:
            return
        if box.state != "running":
            app_of(self).notify(f"{box.name} is {box.state}", severity="warning")
            return
        app_of(self).stop_box(box.name)


def contact_cell(widget: Widget, box: BoxRow, contact: Contact | None) -> Text:
    """When a running box last answered, or since when it has not; a dash for a box that is
    not running (nothing to reach)."""
    if box.state != "running":
        return muted(widget, "-", "gray-dim")
    if contact is not None and contact.failing:
        since = time_since(contact.failing_since)
        return Text(f"unreachable for {since}", style=theme_style(widget, "warning"))
    if contact is not None and contact.ok_at is not None:
        return muted(widget, f"ok {time_since(contact.ok_at)} ago")
    return muted(widget, "-", "gray-dim")


def run_order(run: RunRow) -> tuple[int, float, str]:
    """The Runs table's order: by state (`status_rank`), then the newest first."""
    created = run.created_at.timestamp() if run.created_at is not None else 0.0
    return status_rank(run.status), -created, run.run
