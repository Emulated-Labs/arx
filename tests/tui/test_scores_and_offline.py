"""The run page's views and submissions, the transcript's scores chip and overlay, scores read
on their own timer, and the TUI working from the cache when parts are out of reach."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import timedelta

from textual.pilot import Pilot
from textual.widgets import DataTable, Static

from arx.tui.app import ArxApp
from arx.tui.config import Prefs
from arx.tui.screens.help import HelpScreen
from arx.tui.screens.run import RunView
from arx.tui.screens.runs import RunsView
from arx.tui.screens.scores import ScoresScreen, SubmissionScreen
from arx.tui.screens.tail import TailView
from arx.tui.screens.transcript import TranscriptView
from arx.tui.store import Snapshot
from tests.tui.fakes import FakeSource

SIZE = (150, 46)
RUN = "fast-tokenizer-0926-0900-a1f3"


def make_app(source: FakeSource, scores_seconds: float = 3600) -> ArxApp:
    prefs = Prefs(
        runs_refresh_seconds=3600,
        run_refresh_seconds=3600,
        scores_refresh_seconds=scores_seconds,
        transcript_refresh_seconds=3600,
        follow_seconds=3600,
    )
    return ArxApp(source, prefs)


async def wait_for(pilot: Pilot, condition: Callable[[], bool], tries: int = 150) -> None:
    for _ in range(tries):
        await pilot.pause(0.02)
        if condition():
            return
    raise AssertionError("the page never got there")


def drive(
    app: ArxApp, steps: Callable[[Pilot], Awaitable[None]], wait_for_runs: bool = True
) -> None:
    async def inner() -> None:
        async with app.run_test(size=SIZE) as pilot:
            if wait_for_runs:
                runs = app.query_one(RunsView)
                await wait_for(pilot, lambda: bool(runs.shown))
            await steps(pilot)

    asyncio.run(inner())


def plain(widget: Static) -> str:
    return str(widget.render())


def test_the_run_page_opens_views_and_shows_a_submission_in_full() -> None:
    app = make_app(FakeSource())
    seen = {}

    async def steps(pilot: Pilot) -> None:
        await pilot.press("enter")
        page = app.query_one(RunView)
        await wait_for(pilot, lambda: page.status is not None)
        seen["views"] = app.query_one("#views-table", DataTable).row_count
        seen["focus"] = app.focused.id

        await pilot.press("j", "j", "enter")
        await wait_for(pilot, lambda: app.mode == "tail")
        seen["tail"] = app.query_one(TailView).kind
        await pilot.press("escape")
        await pilot.press("k", "k", "enter")
        await wait_for(pilot, lambda: app.mode == "transcript")
        await pilot.press("escape")

        await pilot.press("tab", "j", "j", "enter")
        await wait_for(pilot, lambda: isinstance(app.screen, SubmissionScreen))
        detail = app.screen
        seen["submission"] = detail.submission.id
        seen["text"] = " ".join(plain(widget) for widget in detail.query(Static))
        await pilot.press("escape")
        seen["back"] = app.mode
        await pilot.press("2")
        seen["two"] = app.mode

    drive(app, steps)
    assert seen["views"] == 6
    assert seen["focus"] == "views-table"
    assert seen["tail"] == "stderr"
    assert seen["submission"] == "s0003"
    assert "grading timed out after 120s" in seen["text"]
    assert "bench: round 2 of 5" in seen["text"]
    assert seen["back"] == "run"
    assert seen["two"] == "transcript"


def test_every_reward_key_is_in_the_submission_detail() -> None:
    app = make_app(FakeSource())
    seen = {}

    async def steps(pilot: Pilot) -> None:
        await pilot.press("enter")
        page = app.query_one(RunView)
        await wait_for(pilot, lambda: page.status is not None)
        await pilot.press("tab", "j", "j", "j", "enter")
        await wait_for(pilot, lambda: isinstance(app.screen, SubmissionScreen))
        seen["text"] = " ".join(plain(widget) for widget in app.screen.query(Static))

    drive(app, steps)
    for words in ("public (public): 0.903", "private (private): 0.851", "mean_seconds", "rounds"):
        assert words in seen["text"]


def test_the_transcript_shows_scores_in_a_chip_and_an_overlay_that_stay_current() -> None:
    app = make_app(FakeSource())
    seen = {}

    async def steps(pilot: Pilot) -> None:
        await pilot.press("2")
        view = app.query_one(TranscriptView)
        await wait_for(pilot, lambda: view.scores is not None and view.scores.fresh)
        chip = plain(app.query_one("#tx-scores", Static))
        seen["chip"] = chip
        seen["budget_before"] = plain(app.query_one("#tx-head", Static))

        await pilot.press("s")
        await wait_for(pilot, lambda: isinstance(app.screen, ScoresScreen))
        overlay = app.screen
        seen["rows_before"] = overlay.query_one("#scores-table", DataTable).row_count

        # A newer reading arrives from the timer: one more submission, more budget spent.
        current = app.statuses[RUN]
        extra = replace(current.value.submissions[0], id="s0007", label="newest")
        newer = replace(
            current.value,
            submissions=(*current.value.submissions, extra),
            used_seconds=current.value.used_seconds + 600,
        )
        app.adopt_scores(RUN, Snapshot(newer, current.read_at, True))
        await pilot.pause(0.2)
        seen["rows_after"] = overlay.query_one("#scores-table", DataTable).row_count
        await pilot.press("s")
        await pilot.pause(0.1)
        seen["closed"] = not isinstance(app.screen, ScoresScreen)
        seen["budget_after"] = plain(app.query_one("#tx-head", Static))

    drive(app, steps)
    assert "Best: 0.903" in seen["chip"]
    assert "Final: s0004 0.903" in seen["chip"]
    assert "1 grading" in seen["chip"]
    assert "read" in seen["chip"] and "ago" in seen["chip"]
    assert seen["rows_after"] == seen["rows_before"] + 1
    assert seen["closed"]
    assert "3h07m of 10h00m" in seen["budget_before"]
    assert "3h17m of 10h00m" in seen["budget_after"]


def test_scores_are_read_on_their_own_timer_whichever_page_shows() -> None:
    app = make_app(FakeSource(), scores_seconds=0.2)
    readings = []

    async def steps(pilot: Pilot) -> None:
        await pilot.press("2")
        await wait_for(pilot, lambda: RUN in app.statuses)
        readings.append(app.statuses[RUN].read_at)
        await pilot.press("1")
        await pilot.pause(1.3)
        readings.append(app.statuses[RUN].read_at)

    drive(app, steps)
    assert readings[1] > readings[0]


def fill_cache() -> None:
    """One session online, so the cache holds the listing, the run's status and transcript."""
    app = make_app(FakeSource())

    async def steps(pilot: Pilot) -> None:
        await pilot.press("2")
        view = app.query_one(TranscriptView)
        await wait_for(pilot, lambda: bool(view.rows) and RUN in app.statuses)
        await pilot.pause(0.3)

    drive(app, steps)


def test_with_the_network_gone_everything_shows_from_the_cache_and_recovers() -> None:
    fill_cache()
    source = FakeSource(aws_down=True, box_down=True)
    app = make_app(source)
    seen = {}

    async def steps(pilot: Pilot) -> None:
        runs = app.query_one(RunsView)
        await wait_for(pilot, lambda: bool(runs.shown) and runs.error != "")
        seen["runs"] = len(runs.shown)
        seen["runs_status"] = plain(app.query_one("#runs-status", Static))
        seen["header"] = plain(app.query_one("#residency", Static))

        await pilot.press("2")
        view = app.query_one(TranscriptView)
        await wait_for(pilot, lambda: bool(view.rows))
        await wait_for(pilot, lambda: view.read_error != "")
        seen["transcript_rows"] = len(view.rows)
        seen["transcript_status"] = plain(app.query_one("#tx-status", Static))
        seen["chip"] = plain(app.query_one("#tx-scores", Static))

        source.aws_down = False
        source.box_down = False
        app.query_one(RunsView).refresh_now()
        await wait_for(pilot, lambda: runs.fresh)
        app.refresh_scores(RUN)
        await wait_for(pilot, lambda: app.statuses[RUN].fresh)
        await pilot.pause(0.2)
        app.refresh_residency()
        seen["problems_after"] = app.store.health.problems()
        seen["header_after"] = plain(app.query_one("#residency", Static))

    drive(app, steps, wait_for_runs=False)
    assert seen["runs"] == 4
    assert "cached" in seen["runs_status"]
    assert "AWS us-west-2 unreachable for " in seen["header"]
    assert "showing cached data from " in seen["header"] and seen["header"].endswith(" ago")
    assert seen["transcript_rows"] > 10
    assert "box-c86e unreachable for " in seen["transcript_status"]
    assert "cached" in seen["chip"]
    assert seen["problems_after"] == []
    assert "unreachable" not in seen["header_after"]


class SlowSource(FakeSource):
    """A listing that takes as long as a box that has gone quiet."""

    def listing(self) -> dict:
        time.sleep(1.5)
        return super().listing()


def test_a_slow_read_never_blocks_the_keys() -> None:
    app = make_app(SlowSource())
    seen = {}

    async def steps(pilot: Pilot) -> None:
        started = time.monotonic()
        await pilot.press("question_mark")
        await pilot.pause(0.1)
        seen["help"] = isinstance(app.screen, HelpScreen)
        seen["seconds"] = time.monotonic() - started

    drive(app, steps, wait_for_runs=False)
    assert seen["help"]
    assert seen["seconds"] < 1.0


def test_the_unreachable_messages_age_as_time_passes() -> None:
    """The header and the Boxes pane say for how long, and the app redraws them on its own."""
    source = FakeSource(box_down=True)
    app = make_app(source)
    seen = {}

    async def steps(pilot: Pilot) -> None:
        runs = app.query_one(RunsView)
        await wait_for(pilot, lambda: bool(app.store.health.problems()))
        contact = app.store.health._contacts[("box", "box-c86e")]
        contact.failing_since -= timedelta(hours=2, minutes=15)
        app.refresh_ages()
        await pilot.pause(0.1)
        seen["header"] = plain(app.query_one("#residency", Static))
        seen["boxes"] = str(runs.query_one("#boxes-table", DataTable).get_row("box-c86e"))

    drive(app, steps)
    assert "box-c86e unreachable for 2h 15m" in seen["header"]
    assert "unreachable for 2h 15m" in seen["boxes"]
