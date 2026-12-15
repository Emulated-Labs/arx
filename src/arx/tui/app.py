"""The arx tui app: a stable frame around four pages.

The header (wordmark, breadcrumb, a few chips), the nav rail and the footer never move; one
ContentSwitcher holds the pages, so switching repaints only the content. Every arx call runs
through `spawn`, a thread worker that posts `Loaded` or `Failed` back to whoever asked, so no
worker ever touches a widget and a slow ssh call never freezes the screen.

Pages read through the store (store.py), which caches every reading and falls back to the
cache when a read fails; so the app shows the last known state at once when it starts, and keeps
working when the box, the judge or the network is out of reach. The header says what cannot be
reached and since when. A run's scores are read on their own timer, whichever page is showing,
and handed to every page that shows them.

Actions that change something (pause, resume, stop, attach, box start and stop) go through
`confirm` first and run only on a `y`.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult, SuspendNotSupported
from textual.binding import Binding
from textual.containers import Horizontal
from textual.message_pump import MessagePump
from textual.widget import Widget
from textual.widgets import ContentSwitcher, Static

from arx.tui.chart import ChartView, ScoreChart
from arx.tui.config import Prefs
from arx.tui.format import time_since
from arx.tui.glyphs import BULLET, CHEVRON, HOLLOW
from arx.tui.messages import Failed, Loaded
from arx.tui.screens.confirm import ConfirmScreen
from arx.tui.screens.help import HelpScreen
from arx.tui.screens.prompt import PromptScreen
from arx.tui.screens.run import RunView
from arx.tui.screens.runs import RunsView
from arx.tui.screens.scores import ScoresScreen
from arx.tui.screens.tail import TailView
from arx.tui.screens.transcript import TranscriptView
from arx.tui.source import (
    Listing,
    MetricSpec,
    RunPrompt,
    RunRow,
    RunStatus,
    Source,
)
from arx.tui.store import Contact, Snapshot, Store, part_title
from arx.tui.theme import DAY, NIGHT, THEMES
from arx.tui.widgets import NavRail, RailItem, escape, separator

MODES = ("runs", "run", "transcript", "tail")

# Pages reached from the runs page, which keep Runs lit in the rail while they show.
DRILL_DOWNS = ("run",)
AGES_REFRESH_SECONDS = 5

# Escape climbs one level: a run's pages lead back to the run, the run back to the list.
PARENT = {"transcript": "run", "tail": "run", "run": "runs"}


class ReadPool(ThreadPoolExecutor):
    """The threads the pages' reads run in: the event loop's default executor, which is where
    Textual runs a thread worker. Quitting must not wait for them. A read can be held by a box for
    its whole timeout, and asyncio's shutdown otherwise waits (up to five minutes) for every read
    on its way and every read queued behind it. So shutting this pool down drops what has not
    started and does not wait for the rest. `arx tui` then ends the process without joining the
    threads still in a read (launch.py): each read only reads, and the cache writes atomically."""

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        super().shutdown(wait=False, cancel_futures=True)


class ArxApp(App[None]):
    CSS_PATH = Path(__file__).with_name("app.tcss")
    TITLE = "arx"
    ENABLE_COMMAND_PALETTE = False

    BINDINGS = [
        Binding("1", "switch('runs')", "runs", show=False),
        Binding("2", "switch('transcript')", "transcript", show=False),
        Binding("3", "switch('tail')", "tail", show=False),
        Binding("ctrl+t", "toggle_theme", "theme", show=False),
        Binding("z", "zoom", "zoom", show=False),
        Binding("r", "refresh", "refresh", show=False),
        Binding("question_mark", "help", "help", show=False),
        Binding("escape", "go_back", "back", show=False),
        Binding("q", "quit", "quit", show=False),
    ]

    def __init__(self, source: Source, prefs: Prefs | None = None, open_run: str = "") -> None:
        super().__init__()
        self.source = source
        self.store = Store(source)
        self.prefs = prefs or Prefs()
        self.open_run_name = open_run
        self.listing = Listing()
        self.listing_read_at: datetime | None = None
        self.listing_error = ""

        # The latest reading of each run's status (from the judge, or the cache), by run.
        self.statuses: dict[str, Snapshot[RunStatus | None]] = {}
        self._scores_in_flight: set[str] = set()

        # How scores show everywhere: which metric (v), hours or wall clock (w), and the
        # submissions in time order or ranked (o).
        self.chart_view = ChartView()

        # Each run's prompt once read (it never changes while the run lives), by run.
        self.prompts: dict[str, RunPrompt] = {}
        self.current_run: RunRow | None = None
        self.mode = "runs"
        self.zoomed = False

    # -- frame -----------------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        with Horizontal(id="header-band"):
            yield Static("[b $text-primary]arx[/]", id="wordmark")
            yield Static("runs", id="crumbs")
            yield Static("", id="residency")
        with Horizontal(id="body"):
            yield NavRail(classes="nav-rail", id="rail")
            with ContentSwitcher(initial="runs", id="content"):
                yield RunsView(id="runs")
                yield RunView(id="run")
                yield TranscriptView(id="transcript")
                yield TailView(id="tail")
        with Horizontal(id="footer"):
            yield Static("", id="footer-keys")
            yield Static("", id="footer-status")

    def get_theme_variable_defaults(self) -> dict[str, str]:
        # Custom variables must resolve at the first CSS parse, before on_mount sets the theme.
        return dict(NIGHT.variables)

    def on_mount(self) -> None:
        pool = ReadPool(thread_name_prefix="arx-tui")
        asyncio.get_running_loop().set_default_executor(pool)
        self.register_theme(NIGHT)
        self.register_theme(DAY)
        self.theme = self.prefs.theme if self.prefs.theme in THEMES else NIGHT.name
        self.refresh_residency()
        self.goto_mode("runs")
        self.query_one(RunsView).start()
        self.set_interval(self.prefs.scores_refresh_seconds, self.refresh_scores)

        # Ages ("unreachable for 3m", "read 5s ago") move on even when nothing new is read.
        self.set_interval(AGES_REFRESH_SECONDS, self.refresh_ages)

    # -- navigation --------------------------------------------------------------------------

    def view(self, mode: str) -> Widget:
        return self.query_one(f"#{mode}")

    def goto_mode(self, mode: str) -> None:
        """Show a page: switch the content to it, light its rail entry, redraw the crumbs and
        hints, and focus its main widget."""
        if mode not in MODES:
            return
        self.mode = mode
        self.query_one("#content", ContentSwitcher).current = mode

        # The run page is a drill-down from the list, so the rail keeps Runs lit.
        self.query_one("#rail", NavRail).set_active("runs" if mode in DRILL_DOWNS else mode)
        self.refresh_chrome()
        focus = getattr(self.view(mode), "focus_primary", None)
        if focus is not None:
            focus()

    def rail_activate(self, mode: str) -> None:
        """A rail entry was chosen: open it and hand focus to the page."""
        if mode == "help":
            self.action_help()
            return
        if mode == "theme":
            self.action_toggle_theme()
            return
        self.action_switch(mode)
        self.focus_content()

    def focus_rail(self) -> None:
        """h or left at the edge of a pane: focus the rail entry of the current page."""
        items = list(self.query_one("#rail", NavRail).query(RailItem))
        active_mode = "runs" if self.mode in DRILL_DOWNS else self.mode
        target = next((item for item in items if item.mode == active_mode), None)
        if target is not None:
            target.focus()

    def focus_content(self) -> None:
        """l, right, Enter or Esc in the rail: focus the current page's main widget."""
        focus = getattr(self.view(self.mode), "focus_primary", None)
        if focus is not None:
            focus()

    def refresh_chrome(self) -> None:
        """Pages call this after their state changes, so the crumbs and hints stay honest."""
        view = self.view(self.mode)
        crumbs = crumbs_markup(getattr(view, "crumbs", self.mode))
        self.query_one("#crumbs", Static).update(crumbs)
        self.query_one("#footer-keys", Static).update(getattr(view, "footer_hints", ""))

    def open_run(self, run: RunRow) -> None:
        self.current_run = run
        self.goto_mode("run")
        self.query_one(RunView).show(run)

    def open_transcript(self, run: RunRow) -> None:
        self.current_run = run
        self.goto_mode("transcript")
        self.query_one(TranscriptView).show(run)

    def open_tail(self, run: RunRow, kind: str = "") -> None:
        self.current_run = run
        self.goto_mode("tail")
        self.query_one(TailView).show(run, kind)

    def adopt_listing(self, snapshot: Snapshot[Listing]) -> None:
        """A listing from the runs page (fresh, or cached while a cloud is out of reach): keep the
        current run's row current on every page, and open the run named on the command line
        once it appears (a cached listing that lacks it waits for a fresh one)."""
        listing = snapshot.value
        self.listing = listing
        self.listing_read_at = snapshot.read_at
        self.listing_error = snapshot.error
        if self.current_run is not None:
            name = self.current_run.run
            row = next((row for row in listing.runs if row.run == name), None)
            if row is not None:
                self.current_run = row
                self.query_one(TranscriptView).update_row(row)
        if self.open_run_name:
            wanted = next((row for row in listing.runs if row.run == self.open_run_name), None)
            if wanted is not None:
                self.open_run_name = ""
                self.open_run(wanted)
            elif snapshot.fresh:
                self.open_run_name = ""
                self.notify("no such run in the listing", severity="warning")
        self.refresh_residency()

    # -- services for pages ------------------------------------------------------------------

    def spawn(
        self,
        target: MessagePump,
        topic: str,
        key: object,
        job: Callable[..., Any],
        *args: Any,
        group: str | None = None,
    ) -> None:
        """Run `job(*args)` in a thread and post its result to `target` as Loaded or Failed."""

        def work() -> None:
            try:
                payload = job(*args)
            except Exception as error:  # noqa: BLE001  surface it; never hang the UI
                target.post_message(Failed(topic, key, describe_error(error)))
                return
            target.post_message(Loaded(topic, key, payload))

        self.run_worker(work, thread=True, group=group or topic, exit_on_error=False)

    def refresh_scores(self, run: str | None = None) -> None:
        """Read a run's status and scores in the background (the current run's by default);
        a reading already on its way is not asked for twice."""
        name = run or (self.current_run.run if self.current_run is not None else "")
        if not name or name in self._scores_in_flight:
            return
        self._scores_in_flight.add(name)
        self.spawn(self, "run-scores", name, self.store.status, name, group=f"scores-{name}")

    def adopt_scores(self, run: str, snapshot: Snapshot[RunStatus | None]) -> None:
        """A new reading of a run's scores: keep it (a failed reading with nothing cached keeps
        the last one's values), and hand it to every place that shows it."""
        previous = self.statuses.get(run)
        if snapshot.value is None and previous is not None and previous.value is not None:
            snapshot = Snapshot(previous.value, previous.read_at, False, snapshot.error)
        self.statuses[run] = snapshot
        self.query_one(RunView).show_status(run, snapshot)
        self.query_one(TranscriptView).show_scores(run, snapshot)
        if snapshot.value is not None:
            self.query_one(RunsView).show_status(run, snapshot.value)
        screen = self.screen
        if isinstance(screen, ScoresScreen) and screen.run == run:
            screen.show(snapshot.value, snapshot.read_at, snapshot.fresh)
        self.refresh_residency()

    def action_cycle_metric(self) -> None:
        """v: show the next metric (public score, private score, then the task's own) in the
        charts, the submissions leaderboard and the runs page's best column. The choices are
        the shown run's metrics, or on the runs page every listed task's."""
        choices = self.metric_choices()
        if not choices:
            return
        keys = [metric.key for metric in choices]
        current = self.chart_view.metric_key
        following = keys[(keys.index(current) + 1) % len(keys)] if current in keys else keys[0]
        self.chart_view = replace(self.chart_view, metric_key=following)
        chosen = choices[keys.index(following)]
        self.notify(f"{chosen.label}, {chosen.direction}", timeout=2)
        self.redraw_scores()

    def action_toggle_ranked(self) -> None:
        """o: the submissions in time order, or ranked by the shown metric, best first."""
        self.chart_view = replace(self.chart_view, ranked=not self.chart_view.ranked)
        self.redraw_scores()

    def metric_choices(self) -> list[MetricSpec]:
        screen = self.screen
        if isinstance(screen, ScoresScreen):
            return list(screen.status.ranking) if screen.status is not None else []
        if self.mode == "runs":
            return self.query_one(RunsView).metrics()
        run = self.current_run
        snapshot = self.statuses.get(run.run) if run is not None else None
        return list(snapshot.value.ranking) if snapshot and snapshot.value else []

    def redraw_scores(self) -> None:
        """Everything that depends on the shown metric or order: every chart, the run page's
        and the overlay's leaderboards, and the runs page's best column."""
        self.redraw_charts()
        self.query_one(RunView).render_submissions()
        self.query_one(RunsView).render_runs()
        screen = self.screen
        if isinstance(screen, ScoresScreen):
            screen.render_scores()

    def action_toggle_chart_time(self) -> None:
        """w: the charts' x axis in hours since the run started, or on the wall clock."""
        other = "wall" if self.chart_view.time_mode == "hours" else "hours"
        self.chart_view = replace(self.chart_view, time_mode=other)
        self.redraw_charts()

    def redraw_charts(self) -> None:
        for screen in self.screen_stack:
            for chart in screen.query(ScoreChart):
                chart.refresh()

    def show_scores_overlay(self, run: str) -> None:
        """`s` on the transcript page: the scores overlay, which stays current while open."""
        snapshot = self.statuses.get(run) or self.store.cached_status(run)
        status = snapshot.value if snapshot is not None else None
        read_at = snapshot.read_at if snapshot is not None else None
        row = self.current_run
        live = row is not None and row.run == run and row.is_live
        overlay = ScoresScreen(run, status, read_at, live)
        overlay.fresh = snapshot.fresh if snapshot is not None else True
        self.push_screen(overlay)
        self.refresh_scores(run)

    def prompt_of(self, run: str) -> RunPrompt | None:
        """The run's prompt as known so far: read this session, else cached here."""
        return self.prompts.get(run) or self.store.cached_prompt(run)

    def load_prompt(self, run: str) -> None:
        """Read the run's prompt in the background, unless it was read from its box already."""
        known = self.prompts.get(run)
        if known is not None and known.source == "box":
            return
        self.spawn(self, "prompt", run, self.store.prompt, run, group=f"prompt-{run}")

    def show_prompt(self, run: str) -> None:
        """The prompt modal, with what is known at once, updated when the read comes back."""
        modal = PromptScreen(run, self.prompt_of(run))
        self.push_screen(modal)
        self.load_prompt(run)

    def adopt_prompt(self, run: str, snapshot: Snapshot[RunPrompt | None]) -> None:
        """A read of a run's prompt came back: keep it and show it on the transcript and in an
        open prompt modal; when there is none, say why."""
        prompt = snapshot.value
        if prompt is None:
            if snapshot.error:
                self.notify(snapshot.error, title="prompt", severity="warning")
            return
        self.prompts[run] = prompt
        self.query_one(TranscriptView).show_prompt_entry(run, prompt)
        screen = self.screen
        if isinstance(screen, PromptScreen) and screen.run == run:
            screen.show(prompt)

    def contact_note(self, run: RunRow) -> str:
        """What a page about `run` should say when its box or judge is not answering: which,
        since when, and how old the data on screen is. Empty when everything answers."""
        box = self.store.health.contact("box", run.box)
        judge = self.store.health.contact("judge", run.judge_app or "")
        place = next(
            (
                listed.place
                for listed in self.listing.boxes
                if listed.name == run.box and listed.place
            ),
            self.store.region,
        )
        cloud = self.store.health.contact("cloud", place)
        shown = self.statuses.get(run.run)
        cached_from = shown.read_at if shown is not None else self.listing_read_at
        for label, contact in (
            (run.box, box),
            (f"judge {run.judge_app}", judge),
            (part_title("cloud", place), cloud),
        ):
            if contact is not None and contact.failing:
                words = unreachable_words(label, contact, cached_from)
                return f"[$warning]{words}[/]"
        return ""

    def refresh_ages(self) -> None:
        """Redraw everything that says how long ago: the header, and the current page's."""
        self.refresh_residency()
        refresh = getattr(self.view(self.mode), "refresh_ages", None)
        if refresh is not None:
            refresh()

    def refresh_residency(self) -> None:
        """The header chips: the regions with boxes, the boxes that are up, and whether anything
        is live; or, while something is not answering, what and since when, and how old the data
        is."""
        listing = self.listing
        running = [box for box in listing.boxes if box.state == "running"]
        active = [run for run in listing.runs if not run.is_over]
        boxes = f"{len(running)} of {len(listing.boxes)} boxes up" if listing.boxes else "no boxes"
        problems = self.store.health.problems()
        if problems:
            part, name, contact = problems[0]
            label = part_title(part, name)
            words = unreachable_words(label, contact, self.listing_read_at)
            more = f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""
            state = f"[$warning]{HOLLOW} {escape(words)}{more}[/]"
        elif active:
            words = "1 active run" if len(active) == 1 else f"{len(active)} active runs"
            state = f"[$accent-running]{BULLET}[/] [$gray]{words}[/]"
        else:
            state = f"[$gray-dim]{HOLLOW} idle[/]"
        regions = sorted({box.region for box in listing.boxes if box.region}) or [self.store.region]
        chips = [
            f"[$text-secondary]{escape(', '.join(regions))}[/]",
            f"[$gray]{boxes}[/]",
            state,
        ]
        self.query_one("#residency", Static).update(separator().join(chips))

    def run_in_terminal(self, command: list[str]) -> int:
        """Leave the screen to a command that owns the terminal, then repaint. Headless (in
        tests) there is nothing to suspend, so the command simply runs."""
        try:
            with self.suspend():
                return subprocess.call(command)
        except SuspendNotSupported:
            return subprocess.call(command)
        except FileNotFoundError:
            return 127

    # -- actions that change things ----------------------------------------------------------

    def confirm(
        self,
        title: str,
        lines: list[str],
        note: str,
        then: Callable[[], None],
    ) -> None:
        """Ask first; run `then` only when the answer is yes."""

        def decided(yes: bool | None) -> None:
            if yes:
                then()

        self.push_screen(ConfirmScreen(title, lines, note), decided)

    def change(self, what: str, job: Callable[..., Any], *args: Any) -> None:
        """Run an action in a worker; say so when it is done and refresh the page."""
        self.notify(f"{what}...", timeout=3)
        self.spawn(self, "change", what, job, *args, group="change")

    def pause_or_resume(self, run: RunRow) -> None:
        """Confirm, then resume a paused run or pause a live one; a run that is over can do
        neither."""
        if run.is_over:
            self.notify(f"{run.run} is {run.status}; it cannot be paused", severity="warning")
            return
        if run.status == "paused":
            self.confirm(
                "Resume run",
                [f"[$text-primary]{escape(run.run)}[/]"],
                "Its containers start again and its clock carries on where it stopped.",
                lambda: self.change(f"resuming {run.run}", self.source.resume, run.run),
            )
            return
        self.confirm(
            "Pause run",
            [f"[$text-primary]{escape(run.run)}[/]"],
            "Its containers stop and its clock stops with them; resume carries on.",
            lambda: self.change(f"pausing {run.run}", self.source.pause, run.run),
        )

    def stop_run(self, run: RunRow) -> None:
        if run.is_over:
            self.notify(f"{run.run} is already {run.status}", severity="warning")
            return
        self.confirm(
            "Stop run",
            [f"[$text-primary]{escape(run.run)}[/]"],
            "The run ends for good: its containers are removed, every file is kept on the box.",
            lambda: self.change(f"stopping {run.run}", self.source.stop, run.run),
        )

    def attach(self, run: RunRow) -> None:
        self.confirm(
            "Attach",
            [f"[$text-primary]{escape(run.run)}[/]"],
            "A shell in the agent's container, as the agent's user. Exit it to come back.",
            lambda: self.spawn(self, "attach", run.run, self.source.attach_command, run.run),
        )

    def start_box(self, name: str) -> None:
        self.confirm(
            "Start box",
            [f"[$text-primary]{escape(name)}[/]"],
            "Billing starts again; its runs resume on their own once it is up.",
            lambda: self.change(f"starting {name}", self.source.start_box, name),
        )

    def stop_box(self, name: str) -> None:
        self.confirm(
            "Stop box",
            [f"[$text-primary]{escape(name)}[/]"],
            "Billing stops and the disk is kept; its runs pause until it starts again.",
            lambda: self.change(f"stopping {name}", self.source.stop_box, name),
        )

    # -- messages ----------------------------------------------------------------------------

    def on_loaded(self, message: Loaded) -> None:
        """A worker the app spawned finished: hand its result on by topic."""
        if message.topic == "prompt":
            self.adopt_prompt(message.key, message.payload)
        elif message.topic == "run-scores":
            self._scores_in_flight.discard(message.key)
            self.adopt_scores(message.key, message.payload)
        elif message.topic == "change":
            self.notify(f"{message.key}: done", timeout=4)
            self.action_refresh()
        elif message.topic == "attach":
            code = self.run_in_terminal(message.payload)
            if code not in (0, 130):
                self.notify(f"attach exited {code}", severity="warning")

    def on_failed(self, message: Failed) -> None:
        if message.topic == "run-scores":
            self._scores_in_flight.discard(message.key)
            return
        self.notify(message.error, title=str(message.key or message.topic), severity="error")

    # -- key actions -------------------------------------------------------------------------

    def action_switch(self, mode: str) -> None:
        """Number keys: the transcript and the tail open for the current run, if there is one."""
        run = self.current_run
        if mode == "transcript" and run is not None:
            self.open_transcript(run)
        elif mode == "tail" and run is not None:
            self.open_tail(run)
        else:
            self.goto_mode(mode)

    def action_zoom(self) -> None:
        """z: hide the rail so the page takes the full width; press again to restore."""
        self.zoomed = not self.zoomed
        self.screen.set_class(self.zoomed, "-zoom")

    def action_toggle_theme(self) -> None:
        self.theme = DAY.name if self.theme == NIGHT.name else NIGHT.name

    def action_help(self) -> None:
        self.push_screen(HelpScreen(self.mode))

    def action_refresh(self) -> None:
        refresh = getattr(self.view(self.mode), "refresh_now", None)
        if refresh is not None:
            refresh()

    def action_go_back(self) -> None:
        if self.mode in PARENT:
            self.goto_mode(PARENT[self.mode])

    def copy_to_clipboard(self, text: str) -> None:
        """Textual copies through an OSC 52 escape, which macOS Terminal ignores; pbcopy too."""
        super().copy_to_clipboard(text)
        if shutil.which("pbcopy"):
            subprocess.run(["pbcopy"], input=text.encode(), check=False)
        lines = text.count("\n") + 1
        plural = f" ({lines} lines)" if lines > 1 else ""
        self.notify(f"copied {len(text)} characters{plural}", timeout=2)


def describe_error(error: Exception) -> str:
    """An error as one short line: arx's own errors read well as they are, others get their
    type in front; only the last line of a long message is kept."""
    text = str(error).strip() or type(error).__name__
    lines = [line for line in text.splitlines() if line.strip()]
    short = lines[0] if len(lines) == 1 else f"{lines[0]} {lines[-1]}"
    if isinstance(error, (LookupError, RuntimeError, ValueError)):
        return short[:300]
    return f"{type(error).__name__}: {short}"[:300]


def crumbs_markup(crumbs: str) -> str:
    """A page's breadcrumb, parts joined by a chevron: earlier parts `gray-dim`, the page you
    are on `text-secondary`, the chevrons `faint`. Crumbs arrive already escaped."""
    parts = crumbs.split(f" {CHEVRON} ")
    styled = [f"[$gray-dim]{part}[/]" for part in parts[:-1]]
    styled.append(f"[$text-secondary]{parts[-1]}[/]")
    return f" [$faint]{CHEVRON}[/] ".join(styled)


def unreachable_words(label: str, contact: Contact, cached_from: datetime | None) -> str:
    """`box-4c45 unreachable for 3m, showing cached data from 4m ago`, the spans relative to
    now so they read the same wherever the laptop is."""
    since = contact.failing_since
    words = f"{label} unreachable for {time_since(since)}" if since else f"{label} unreachable"
    if cached_from is not None:
        words += f", showing cached data from {time_since(cached_from)} ago"
    return words
