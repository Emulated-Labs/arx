"""The run page: one run's facts and budget, its scores over time, the ways to look into it, and
every submission.

It is reached from the runs page and is not a rail destination. Under the facts, a Views list
holds what the run can be read as: its transcript, the prompt the agent was given, and its logs
(the agent's stderr, the oracle's output, the proxy's record of every host tried, the raw
agent.jsonl); Enter opens one.
Below it the submissions are a plain list; Enter on one shows everything the judge recorded
about it. Tab moves between the two.

The page reads nothing itself: the app reads every run's status on its own timer and hands each
new reading here (or the cached one while the box or the judge is out of reach), and the page
says when that was. p, X and a pause or resume, stop and attach, each after a confirmation.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Static

from arx import cache
from arx.tui.chart import ScoreChart
from arx.tui.format import format_age, format_budget_time, format_metric, format_size
from arx.tui.glyphs import BULLET, CHEVRON
from arx.tui.scores import (
    SubmissionsTable,
    fill_submissions,
    read_note,
)
from arx.tui.screens.scores import SubmissionScreen
from arx.tui.source import RunRow, RunStatus
from arx.tui.store import Snapshot
from arx.tui.widgets import (
    VimTable,
    add_columns,
    app_of,
    budget_bar,
    escape,
    failure,
    key_hint,
    loading,
    muted,
    stat_line,
    status_line,
    styled_status,
    sync_rows,
)

# What a run can be read as, in the order the Views list shows them: (key, name, what it is).
# The key is the tail's log kind, or "transcript" for the rendered transcript.
VIEWS = (
    ("transcript", "Transcript", "the agent's sessions as a document"),
    ("prompt", "Prompt", "the instruction the agent was given"),
    ("stderr", "Agent stderr", "what Claude Code wrote to stderr"),
    ("oracle", "Oracle log", "the output of an oracle run"),
    ("proxy", "Proxy log", "every host the agent tried to reach"),
    ("agent", "Raw transcript", "agent.jsonl as it is written"),
)
VIEW_COLUMNS = ("view", "what", "cached")
TABLES = ("#views-table", "#submissions-table")


class RunView(Vertical):
    BINDINGS = [
        Binding("t", "tail", "tail", show=False),
        Binding("p", "pause_or_resume", "pause", show=False),
        Binding("X", "stop_run", "stop", show=False),
        Binding("a", "attach", "attach", show=False),
        Binding("tab", "next_table(1)", "next pane", show=False),
        Binding("shift+tab", "next_table(-1)", "previous pane", show=False),
        Binding("v", "app.cycle_metric", "next metric", show=False),
        Binding("o", "app.toggle_ranked", "time or ranked order", show=False),
        Binding("w", "app.toggle_chart_time", "hours or wall clock", show=False),
    ]

    def __init__(self, id: str) -> None:  # noqa: A002  Textual's own parameter name
        super().__init__(id=id)
        self.run: RunRow | None = None
        self.snapshot: Snapshot[RunStatus | None] | None = None

    @property
    def status(self) -> RunStatus | None:
        return self.snapshot.value if self.snapshot is not None else None

    @property
    def crumbs(self) -> str:
        name = escape(self.run.run) if self.run else "run"
        return f"runs {CHEVRON} {name}"

    @property
    def footer_hints(self) -> str:
        return key_hint(
            [
                ("j/k", "move"),
                ("Enter", "open"),
                ("Tab", "views/submissions"),
                ("t", "tail"),
                ("p", "pause/resume"),
                ("X", "stop"),
                ("a", "attach"),
                ("v", "metric"),
                ("o", "order"),
                ("Esc", "back"),
            ]
        )

    def compose(self) -> ComposeResult:
        with Horizontal(id="run-upper"):
            yield Static("", classes="facts", id="run-facts")
            chart_box = Vertical(classes="chart-box", id="run-chart")
            chart_box.border_title = "Scores"
            with chart_box:
                yield ScoreChart(id="run-score-chart")
        views = VimTable(id="views-table")
        views.border_title = "Views"
        add_columns(views, VIEW_COLUMNS, {"view": 16})
        yield views
        submissions = SubmissionsTable(id="submissions-table")
        submissions.border_title = "Submissions"
        yield submissions
        yield Static("open a run from the runs page", classes="status-strip", id="run-status")

    def on_mount(self) -> None:
        self.app.theme_changed_signal.subscribe(self, lambda _theme: self.render_all())

    def focus_primary(self) -> None:
        self.query_one("#views-table", DataTable).focus()

    # -- data ----------------------------------------------------------------------------------

    def show(self, run: RunRow) -> None:
        """Open a run: whatever is known about it shows at once (the last reading, else the
        cache), and the app is asked for a fresh reading."""
        app = app_of(self)
        if self.run is None or self.run.run != run.run:
            self.snapshot = app.statuses.get(run.run) or app.store.cached_status(run.run)
        self.run = run
        app.refresh_chrome()
        self.render_all()
        app.refresh_scores(run.run)

    def show_status(self, run: str, snapshot: Snapshot[RunStatus | None]) -> None:
        """A new reading of a run's status from the app; ignored unless it is this page's run.
        A failed reading with nothing cached keeps what the page already shows."""
        if self.run is None or run != self.run.run:
            return
        if snapshot.value is not None or self.snapshot is None:
            self.snapshot = snapshot
        else:
            self.snapshot = Snapshot(
                self.snapshot.value, self.snapshot.read_at, False, snapshot.error
            )
        self.render_all()

    def refresh_ages(self) -> None:
        self.render_chart()
        self.render_status()

    def refresh_now(self) -> None:
        if self.run is not None:
            self.set_status(loading("reading the run's state and the judge's records"))
            app_of(self).refresh_scores(self.run.run)

    # -- rendering -----------------------------------------------------------------------------

    def render_all(self) -> None:
        self.render_facts()
        self.render_chart()
        self.render_views()
        self.render_submissions()
        self.render_status()

    def render_facts(self) -> None:
        """The run's name and task, where it runs, its state, budget and result: from the
        latest status reading when there is one, else from the listing."""
        run = self.run
        if run is None:
            return
        status = self.status
        title = f"[b $text-primary]{escape(run.run)}[/]  [$gray-dim]{escape(run.task)}[/]"
        if status is None:
            used, budget = run.used_seconds or 0, run.budget_seconds
            where = stat_line([("Agent", run.agent), ("Box", run.box)])
            state = f"[$gray]Status:[/] {styled_status(run.status)}"
            lines = [title, "", where, state]
        else:
            used, budget = status.used_seconds, status.budget_seconds
            judge = status.judge_app or f"on {status.box}"
            where = stat_line([("Agent", status.agent), ("Box", status.box)])
            where += "\n" + stat_line([("Judge", f"{status.judge_location}, {judge}")])
            container = "up" if status.container_up else "down"
            created = format_age(status.created_at)
            state = status_line(
                [
                    f"[$gray]Status:[/] {styled_status(run_state(status))}",
                    stat_line([("Container", container), ("Created", f"{created} ago")]),
                ]
            )
            lines = [title, "", where, state]

        spent = f"{format_budget_time(used)} of {format_budget_time(budget)}"
        lines.append(f"[$gray]Budget:[/] {budget_bar(used, budget)}  [$text-primary]{spent}[/]")
        if status is not None:
            lines.append(result_line(status))
        self.query_one("#run-facts", Static).update("\n".join(lines))

    def render_chart(self) -> None:
        box = self.query_one("#run-chart", Vertical)
        chart = self.query_one("#run-score-chart", ScoreChart)
        snapshot = self.snapshot
        if snapshot is None or snapshot.value is None:
            chart.show(None, False)
            box.border_subtitle = ""
            return
        live = self.run is not None and self.run.is_live
        chart.show(snapshot.value, live)
        box.border_subtitle = read_note(snapshot.read_at, snapshot.fresh)

    def render_views(self) -> None:
        """The Views list, each with how much of it is cached on this machine."""
        table = self.query_one("#views-table", DataTable)
        if self.run is None:
            sync_rows(table, [])
            return
        prompt = app_of(self).prompt_of(self.run.run)
        rows = []
        for key, name, what in VIEWS:
            kind = "agent" if key == "transcript" else key
            size = cache.log_size(self.run.run, kind)
            if key == "prompt":
                size = len(prompt.text.encode()) if prompt is not None else 0
            cached = format_size(size) if size else "-"
            rows.append((key, (Text(name), muted(self, what), muted(self, cached, "gray-dim"))))
        sync_rows(table, rows)

    def render_submissions(self) -> None:
        """The submissions as a leaderboard for the shown metric (see `fill_submissions`)."""
        table = self.query_one("#submissions-table", DataTable)
        if self.status is None:
            table.clear()
            return
        fill_submissions(table, self, self.status)

    def render_status(self) -> None:
        """The strip under the page: the submissions and when they were read, whether the run
        is live, and what cannot be reached."""
        run = self.run
        snapshot = self.snapshot
        if run is None:
            return
        app = app_of(self)
        parts: list[str] = []
        if snapshot is not None and snapshot.value is not None:
            status = snapshot.value
            count = len(status.submissions)
            scored = sum(1 for item in status.submissions if item.status == "scored")
            parts += [
                f"[$text-secondary]{count} submissions[/]",
                f"{scored} scored",
                read_note(snapshot.read_at, snapshot.fresh),
            ]
        if run.is_live:
            parts.append(f"[$accent-running]{BULLET} live[/]")
        note = app.contact_note(run)
        if note:
            parts.append(note)
        elif snapshot is not None and snapshot.error:
            parts.append(failure(snapshot.error))
        self.set_status(status_line(parts))

    def set_status(self, markup: str) -> None:
        self.query_one("#run-status", Static).update(markup)

    # -- actions -------------------------------------------------------------------------------

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        """Enter on a row: a view opens its page or modal; a submission opens everything the
        judge recorded about it."""
        event.stop()
        run = self.run
        if run is None:
            return
        key = event.row_key.value
        if event.data_table.id == "views-table":
            if key == "transcript":
                app_of(self).open_transcript(run)
            elif key == "prompt":
                app_of(self).show_prompt(run.run)
            elif key is not None:
                app_of(self).open_tail(run, key)
            return
        status = self.status
        if status is None:
            return
        submission = next((item for item in status.submissions if item.id == key), None)
        if submission is not None:
            self.app.push_screen(SubmissionScreen(submission, status))

    def action_next_table(self, step: int) -> None:
        focused = self.app.focused
        name = f"#{focused.id}" if focused is not None else ""
        current = TABLES.index(name) if name in TABLES else -1
        following = TABLES[(current + step) % len(TABLES)]
        self.query_one(following, DataTable).focus()

    def action_tail(self) -> None:
        if self.run is not None:
            app_of(self).open_tail(self.run)

    def action_pause_or_resume(self) -> None:
        run = self.current_row()
        if run is not None:
            app_of(self).pause_or_resume(run)

    def action_stop_run(self) -> None:
        run = self.current_row()
        if run is not None:
            app_of(self).stop_run(run)

    def action_attach(self) -> None:
        run = self.current_row()
        if run is not None:
            app_of(self).attach(run)

    def current_row(self) -> RunRow | None:
        """The run as last listed, with the state this page read more recently."""
        if self.run is None or self.status is None:
            return self.run
        return RunRow(
            run=self.run.run,
            task=self.run.task,
            agent=self.run.agent,
            box=self.run.box,
            status=run_state(self.status),
            used_seconds=self.status.used_seconds,
            budget_seconds=self.status.budget_seconds,
            judge_app=self.run.judge_app,
            created_at=self.run.created_at,
        )


def run_state(status: RunStatus) -> str:
    """The run's word the way `arx ls` says it: a run whose containers are down is paused."""
    return "paused" if status.is_paused else status.status


def result_line(status: RunStatus) -> str:
    """The final pick and its two scores, or what is still missing."""
    if status.final_id is None:
        return "[$gray]Result:[/] [$gray-dim]no scored submission yet[/]"
    pairs = [
        (status.public_key, format_metric(status.final_public, "")),
        (status.private_key, format_metric(status.final_private, "")),
    ]
    pick = f"[$accent-success]{BULLET}[/] [b $text-primary]{status.final_id}[/]"
    line = f"[$gray]Result:[/] {pick}  {stat_line(pairs)}"
    if status.chosen_id is not None:
        times = "choice" if status.choices == 1 else "choices"
        line += f"  [$gray]Chosen:[/] {status.chosen_id} [$gray-dim]({status.choices} {times})[/]"
    return line
