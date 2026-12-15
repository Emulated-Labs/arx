"""Two modals about scores: the scores overlay (`s` on the transcript page) and one submission's
detail (Enter on a submission on the run page).

Both are square modals like the key help. The overlay shows the chart and every submission and
updates in place whenever the app reads the scores again, so it can stay open while the agent
works; its footer says when the scores were read.
"""

from __future__ import annotations

from datetime import datetime

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import DataTable, Static

from arx.tui.chart import ScoreChart
from arx.tui.format import format_duration, format_score
from arx.tui.scores import (
    SubmissionsTable,
    fill_submissions,
    read_note,
)
from arx.tui.source import RunStatus, Submission
from arx.tui.widgets import escape, modal_hint, section_head, stat_line, styled_status


class ScoresScreen(ModalScreen[None]):
    BINDINGS = [
        Binding("escape,s,q", "dismiss", "close", show=False),
        Binding("v", "app.cycle_metric", "next metric", show=False),
        Binding("o", "app.toggle_ranked", "time or ranked order", show=False),
        Binding("w", "app.toggle_chart_time", "hours or wall clock", show=False),
    ]

    def __init__(
        self,
        run: str,
        status: RunStatus | None,
        read_at: datetime | None,
        live: bool = False,
    ) -> None:
        super().__init__()
        self.run = run
        self.status = status
        self.read_at = read_at
        self.live = live
        self.fresh = True

    def compose(self) -> ComposeResult:
        modal = Vertical(classes="modal -wide", id="scores-modal")
        modal.border_title = f"Scores {escape(self.run)}"
        with modal:
            yield ScoreChart(id="scores-chart")
            table = SubmissionsTable(id="scores-table")
            yield table
            yield Static("", classes="modal-note", id="scores-read")
            hints = [
                ("v", "metric"),
                ("o", "order"),
                ("w", "hours/wall"),
                ("s", "close"),
                ("Esc", "close"),
            ]
            yield Static(modal_hint(hints), classes="modal-footer")

    def on_mount(self) -> None:
        self.render_scores()
        self.query_one("#scores-table", DataTable).focus()

    def show(self, status: RunStatus | None, read_at: datetime | None, fresh: bool) -> None:
        """Newer scores for the same run, while the overlay is open."""
        self.status = status
        self.read_at = read_at
        self.fresh = fresh
        self.render_scores()

    def render_scores(self) -> None:
        status = self.status
        self.query_one("#scores-chart", ScoreChart).show(status, self.live)
        table = self.query_one("#scores-table", DataTable)
        if status is None:
            table.clear()
        else:
            fill_submissions(table, self, status)
        note = read_note(self.read_at, self.fresh)
        self.query_one("#scores-read", Static).update(note)


class SubmissionScreen(ModalScreen[None]):
    """Everything the judge recorded about one submission: its state and times, every key of
    its reward (the public and private ones and any others), its error, and the tail of the
    grading log."""

    BINDINGS = [
        Binding("escape,q,enter", "dismiss", "close", show=False),
        Binding("j", "scroll(1)", "down", show=False),
        Binding("k", "scroll(-1)", "up", show=False),
    ]

    def __init__(self, submission: Submission, status: RunStatus) -> None:
        super().__init__()
        self.submission = submission
        self.status = status

    def compose(self) -> ComposeResult:
        submission = self.submission
        modal = Vertical(classes="modal", id="submission-modal")
        title = f"Submission {submission.id}"
        if submission.label:
            title += f" {submission.label}"
        modal.border_title = escape(title)
        with modal:
            with VerticalScroll(id="submission-scroll"):
                yield Static(self.facts(), classes="modal-help")
                yield Static(section_head("Reward"), classes="section-head")
                yield Static(self.reward(), classes="modal-help")
                if submission.error:
                    yield Static(section_head("Error"), classes="section-head")
                    yield Static(f"[$accent-error]{escape(submission.error)}[/]")
                if submission.log_tail:
                    yield Static(section_head("Grading log, last lines"), classes="section-head")
                    yield Static(escape(submission.log_tail.rstrip()), classes="modal-code")
            hint = modal_hint([("j/k", "scroll"), ("Esc", "close")])
            yield Static(hint, classes="modal-footer")

    def facts(self) -> str:
        """The submission's state, when it came in, how long grading took, and whether it is
        the run's final pick or the agent's choice."""
        submission = self.submission
        start = self.status.created_at
        submitted = ""
        if submission.submitted_at is not None:
            submitted = f"{submission.submitted_at:%H:%M:%S} UTC"
            if start is not None:
                elapsed = (submission.submitted_at - start).total_seconds()
                submitted += f", {format_duration(elapsed)} into the run"
        graded = ""
        if submission.finished_at is not None and submission.submitted_at is not None:
            took = (submission.finished_at - submission.submitted_at).total_seconds()
            graded = format_duration(took)
        final = "yes" if submission.id == self.status.final_id else ""
        chosen = "yes" if submission.id == self.status.chosen_id else ""
        state = f"[$gray]Status:[/] {styled_status(submission.status)}"
        pairs = [
            ("Submitted", submitted),
            ("Graded in", graded),
            ("Final pick", final),
            ("Chosen", chosen),
        ]
        return f"{state}\n{stat_line(pairs)}"

    def reward(self) -> str:
        """Every reward key, the public and private ones first and named as such."""
        reward = self.submission.reward
        if not reward:
            return "[$gray-dim]no reward recorded[/]"
        public_key, private_key = self.status.public_key, self.status.private_key
        ordered = [key for key in (public_key, private_key) if key in reward]
        ordered += sorted(key for key in reward if key not in (public_key, private_key))
        lines: list[str] = []
        for key in ordered:
            role = " (public)" if key == public_key else " (private)" if key == private_key else ""
            value = reward[key]
            shown = format_score(value) if isinstance(value, int | float) else str(value)
            lines.append(f"[$gray]{escape(key)}{role}:[/] [$text-primary]{escape(shown)}[/]")
        return "\n".join(lines)

    def action_scroll(self, delta: int) -> None:
        scroll = self.query_one("#submission-scroll", VerticalScroll)
        scroll.scroll_relative(y=delta * 3, animate=False)
