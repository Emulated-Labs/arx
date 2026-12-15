"""The runs page under refresh: the runs listed by state then newest first, a refresh that
changes rows in place (the cursor stays on its row and the table where it was scrolled to),
listings that never overlap, and a status sweep that leaves alone the runs that cannot change."""

import asyncio
import copy
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import Any

from textual.pilot import Pilot
from textual.widgets import DataTable

from arx.tui.app import ArxApp
from arx.tui.config import Prefs
from arx.tui.screens.run import RunView
from arx.tui.screens.runs import RunsView
from arx.tui.source import status_rank
from arx.tui.store import Snapshot
from arx.tui.widgets import highlighted_row_key, sync_rows
from tests.tui.fakes import FakeSource, raw_listing

SIZE = (150, 46)
START = datetime(2026, 9, 26, 9, 0, tzinfo=UTC)
PREFS = Prefs(
    runs_refresh_seconds=3600,
    run_refresh_seconds=3600,
    scores_refresh_seconds=3600,
    transcript_refresh_seconds=3600,
    follow_seconds=3600,
)


def run_row(name: str, status: str, hours: float) -> dict[str, Any]:
    """A listed run of the fixture's tokenizer task, created `hours` after START."""
    template = raw_listing()["runs"][0]
    created = (START + timedelta(hours=hours)).isoformat()
    return dict(template, run=name, status=status, created_at=created)


def listing_of(runs: list[dict[str, Any]]) -> dict[str, Any]:
    listing = raw_listing()
    listing["runs"] = runs
    return listing


async def wait_for(pilot: Pilot, condition: Callable[[], bool], tries: int = 150) -> None:
    for _ in range(tries):
        await pilot.pause(0.02)
        if condition():
            return
    raise AssertionError("the page never got there")


def drive(app: ArxApp, steps: Callable[[Pilot], Awaitable[None]]) -> None:
    async def inner() -> None:
        async with app.run_test(size=SIZE) as pilot:
            runs = app.query_one(RunsView)
            await wait_for(pilot, lambda: bool(runs.shown) and runs.fresh)
            await steps(pilot)

    asyncio.run(inner())


def test_runs_are_listed_live_first_then_paused_ended_and_on_a_stopped_box() -> None:
    runs = [
        run_row("old-finished", "finished", 1),
        run_row("box-off", "box stopped", 9),
        run_row("new-finished", "finished", 8),
        run_row("old-running", "running", 2),
        run_row("stopped", "stopped", 3),
        run_row("paused", "paused", 4),
        run_row("waiting", "waiting", 5),
        run_row("new-running", "running", 7),
        run_row("unknown", "unknown", 6),
    ]
    app = ArxApp(FakeSource(listing_result=listing_of(runs)), PREFS)
    seen = {}

    async def steps(pilot: Pilot) -> None:
        view = app.query_one(RunsView)
        table = app.query_one("#runs-table", DataTable)
        seen["shown"] = [run.run for run in view.shown]
        seen["table"] = [row.key.value for row in table.ordered_rows]

    drive(app, steps)
    assert seen["shown"] == [
        "new-running",
        "old-running",
        "waiting",
        "paused",
        "unknown",
        "stopped",
        "new-finished",
        "old-finished",
        "box-off",
    ]
    assert seen["table"] == seen["shown"]


def test_status_rank_orders_every_state_arx_reports() -> None:
    states = ["box stopped", "finished", "stopped", "box running", "paused", "starting"]
    ordered = sorted(states, key=status_rank)
    assert ordered == ["starting", "paused", "box running", "stopped", "finished", "box stopped"]


def test_a_refresh_keeps_the_cursor_on_its_row_and_the_scroll_where_it_was() -> None:
    runs = [run_row(f"run-{index:02d}", "running", -index) for index in range(60)]
    source = FakeSource(listing_result=listing_of(runs))
    app = ArxApp(source, PREFS)
    seen: dict[str, Any] = {}

    async def steps(pilot: Pilot) -> None:
        view = app.query_one(RunsView)
        table = app.query_one("#runs-table", DataTable)
        table.focus()
        table.move_cursor(row=50)
        await pilot.pause(0.1)

        # Back up a few rows: the table stays scrolled, the cursor off its edge.
        table.move_cursor(row=45)
        await pilot.pause(0.1)
        seen["before"] = (highlighted_row_key(table), table.scroll_y)

        # Every refresh the page has: a fresh listing, a run's scores, the ages.
        view.refresh_now()
        await wait_for(pilot, lambda: not view.is_loading)
        status = app.store.status("run-10").value
        view.show_status("run-10", status)
        app.refresh_ages()
        await pilot.pause(0.1)
        seen["after"] = (highlighted_row_key(table), table.scroll_y)

        # A newer run arrives at the top and one above the cursor ends: the cursor follows
        # its run.
        newest = run_row("run-new", "running", 1)
        changed = [newest, *(dict(run) for run in source.listing_result["runs"])]
        changed[5]["status"] = "finished"
        source.listing_result = listing_of(changed)
        view.refresh_now()
        await wait_for(pilot, lambda: "run-new" in [run.run for run in view.shown])
        await pilot.pause(0.1)
        seen["moved"] = highlighted_row_key(table)
        seen["scrolled"] = table.scroll_y

    drive(app, steps)
    key, scroll = seen["before"]
    assert key == "run-45" and scroll > 0
    assert seen["after"] == seen["before"]
    assert seen["moved"] == "run-45"
    assert seen["scrolled"] > 0


def test_an_unchanged_refresh_changes_no_row() -> None:
    app = ArxApp(FakeSource(), PREFS)
    seen = {}

    async def steps(pilot: Pilot) -> None:
        view = app.query_one(RunsView)
        table = app.query_one("#runs-table", DataTable)
        rows = [(row.run, view.cells(row)) for row in view.rows]
        seen["changed"] = sync_rows(table, rows)

    drive(app, steps)
    assert seen["changed"] is False


def test_two_boxes_with_one_name_both_list() -> None:
    listing = raw_listing()
    listing["boxes"].append(copy.deepcopy(listing["boxes"][-1]))
    app = ArxApp(FakeSource(listing_result=listing), PREFS)
    seen = {}

    async def steps(pilot: Pilot) -> None:
        table = app.query_one("#boxes-table", DataTable)
        seen["boxes"] = [row.key.value for row in table.ordered_rows]

    drive(app, steps)
    assert seen["boxes"] == ["box-c86e", "box-41aa", "box-41aa#2"]


@dataclass
class SlowSource(FakeSource):
    """Holds every listing until `release` is set, and counts how many run at once; counts
    each run's status reads too."""

    release: threading.Event = field(default_factory=threading.Event)
    running: int = 0
    most_at_once: int = 0
    listings: int = 0
    status_reads: dict[str, int] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def listing(self) -> dict[str, Any]:
        with self.lock:
            self.running += 1
            self.listings += 1
            self.most_at_once = max(self.most_at_once, self.running)
        try:
            self.release.wait(10)
            return super().listing()
        finally:
            with self.lock:
                self.running -= 1

    def status(self, run: str) -> dict[str, Any]:
        with self.lock:
            self.status_reads[run] = self.status_reads.get(run, 0) + 1
        return super().status(run)


def test_listings_never_overlap_and_a_refresh_asked_meanwhile_runs_once_after() -> None:
    source = SlowSource()
    app = ArxApp(source, PREFS)
    seen = {}

    async def inner() -> None:
        async with app.run_test(size=SIZE) as pilot:
            view = app.query_one(RunsView)
            await wait_for(pilot, lambda: source.listings == 1)
            for _ in range(5):
                view.refresh_now()
                view._tick()
            await pilot.pause(0.2)
            seen["while_held"] = source.listings
            source.release.set()
            await wait_for(pilot, lambda: source.listings == 2 and not view.is_loading)
            await pilot.pause(0.2)

    asyncio.run(inner())
    assert seen["while_held"] == 1
    assert source.listings == 2
    assert source.most_at_once == 1


def test_the_status_sweep_reads_an_ended_run_once_and_a_run_on_a_stopped_box_never() -> None:
    source = SlowSource()
    source.release.set()
    app = ArxApp(source, PREFS)

    async def steps(pilot: Pilot) -> None:
        view = app.query_one(RunsView)
        for _ in range(2):
            await wait_for(pilot, lambda: not view._reading_statuses)
            view.refresh_now()
            await wait_for(pilot, lambda: not view.is_loading)
        await wait_for(pilot, lambda: not view._reading_statuses)

    drive(app, steps)
    reads = source.status_reads
    assert reads["fast-tokenizer-0926-0900-a1f3"] == 3  # running: every sweep
    assert reads["fast-tokenizer-0926-0900-77c0"] == 3  # paused: it can resume
    assert reads["attribution-tracer-0925-1410-5d2e"] == 1  # finished: once
    assert "fixture-answer-0924-1741-5143" not in reads  # its box is stopped


def test_new_scores_keep_the_submissions_cursor_on_its_submission() -> None:
    app = ArxApp(FakeSource(), PREFS)
    seen = {}

    async def steps(pilot: Pilot) -> None:
        await pilot.press("enter")
        page = app.query_one(RunView)
        await wait_for(pilot, lambda: page.status is not None)
        table = app.query_one("#submissions-table", DataTable)
        table.move_cursor(row=3)
        await pilot.pause(0.05)
        seen["before"] = highlighted_row_key(table)

        # The same run read again, with one more submission above the cursor.
        snapshot = app.statuses[page.run.run]
        status = snapshot.value
        first = status.submissions[0]
        extra = replace(first, id="s0000", label="new")
        changed = replace(status, submissions=(extra, *status.submissions))
        page.show_status(page.run.run, Snapshot(changed, snapshot.read_at, True))
        await pilot.pause(0.05)
        seen["after"] = highlighted_row_key(table)
        seen["rows"] = table.row_count

    drive(app, steps)
    assert seen["after"] == seen["before"]
    assert seen["rows"] == 7
