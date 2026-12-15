"""The TUI end to end on the fake source: every page opens, the key grammar moves between
them, the transcript folds, filters, searches and follows, and every action asks first and
then calls the source (never arx itself)."""

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable

from textual.pilot import Pilot
from textual.widgets import ContentSwitcher, DataTable

from arx.tui.app import ArxApp, ReadPool
from arx.tui.config import Prefs
from arx.tui.screens.confirm import ConfirmScreen
from arx.tui.screens.help import HelpScreen
from arx.tui.screens.run import RunView
from arx.tui.screens.runs import RunsView
from arx.tui.screens.tail import TailView
from arx.tui.screens.transcript import TranscriptView
from tests.tui.fakes import TRANSCRIPT, FakeSource

SIZE = (150, 46)


def make_app(source: FakeSource | None = None) -> ArxApp:
    prefs = Prefs(
        runs_refresh_seconds=3600,
        run_refresh_seconds=3600,
        transcript_refresh_seconds=3600,
        follow_seconds=3600,
    )
    return ArxApp(source or FakeSource(), prefs)


async def wait_for(pilot: Pilot, condition: Callable[[], bool], tries: int = 100) -> None:
    for _ in range(tries):
        await pilot.pause(0.02)
        if condition():
            return
    raise AssertionError("the page never got there")


def drive(app: ArxApp, steps: Callable[[Pilot], Awaitable[None]]) -> None:
    async def inner() -> None:
        async with app.run_test(size=SIZE) as pilot:
            runs = app.query_one(RunsView)
            await wait_for(pilot, lambda: bool(runs.shown))
            await steps(pilot)

    asyncio.run(inner())


def focused(app: ArxApp) -> str:
    widget = app.focused
    return f"{type(widget).__name__}#{widget.id}" if widget is not None else ""


def test_every_page_opens_and_escape_climbs_back() -> None:
    app = make_app()
    seen = []

    async def steps(pilot: Pilot) -> None:
        switcher = app.query_one("#content", ContentSwitcher)
        await pilot.press("enter")
        run = app.query_one(RunView)
        await wait_for(pilot, lambda: run.status is not None)
        seen.append((switcher.current, run.query_one("#submissions-table", DataTable).row_count))

        await pilot.press("enter")
        transcript = app.query_one(TranscriptView)
        await wait_for(pilot, lambda: bool(transcript.rows))
        seen.append((switcher.current, len(transcript.visible_rows)))

        await pilot.press("3")
        tail = app.query_one(TailView)
        await wait_for(pilot, lambda: tail.read_at is not None)
        seen.append((switcher.current, tail.kind))

        await pilot.press("escape")
        seen.append((switcher.current, 0))
        await pilot.press("escape")
        seen.append((switcher.current, 0))

    drive(app, steps)
    assert seen[0] == ("run", 6)
    assert seen[1][0] == "transcript" and seen[1][1] > 20
    assert seen[2] == ("tail", "stderr")
    assert [page for page, _ in seen[3:]] == ["run", "runs"]


def test_h_and_l_hand_focus_between_the_page_and_the_rail() -> None:
    app = make_app()
    seen = []

    async def steps(pilot: Pilot) -> None:
        app.query_one("#runs-table", DataTable).focus()
        await pilot.press("j", "h")
        seen.append(focused(app))
        await pilot.press("j")
        seen.append(focused(app))
        await pilot.press("k", "l")
        seen.append(focused(app))
        await pilot.press("tab")
        seen.append(focused(app))
        await pilot.press("tab")
        seen.append(focused(app))

    drive(app, steps)
    assert seen == [
        "RailItem#rail-runs",
        "RailItem#rail-transcript",
        "VimTable#runs-table",
        "VimTable#boxes-table",
        "VimTable#judges-table",
    ]


def test_filter_active_only_help_zoom_and_theme() -> None:
    app = make_app()
    seen = {}

    async def steps(pilot: Pilot) -> None:
        runs = app.query_one(RunsView)
        await pilot.press("s")
        seen["active"] = len(runs.shown)
        await pilot.press("s", "slash", *"attribution", "enter")
        seen["filtered"] = [run.run for run in runs.shown]
        await pilot.press("question_mark")
        seen["help"] = isinstance(app.screen, HelpScreen)
        await pilot.press("escape", "z")
        seen["zoomed"] = app.screen.has_class("-zoom")
        await pilot.press("ctrl+t")
        seen["theme"] = app.theme

    drive(app, steps)
    assert seen["active"] == 3  # running, paused, and one on a stopped box
    assert seen["filtered"] == ["attribution-tracer-0925-1410-5d2e"]
    assert seen["help"] and seen["zoomed"]
    assert seen["theme"] == "day"


def test_actions_ask_first_and_run_only_on_yes() -> None:
    source = FakeSource()
    app = make_app(source)
    seen = []

    async def steps(pilot: Pilot) -> None:
        await pilot.press("p")
        seen.append(isinstance(app.screen, ConfirmScreen))
        await pilot.press("escape")
        await pilot.pause(0.1)
        seen.append(list(source.calls))

        await pilot.press("p", "y")
        await wait_for(pilot, lambda: bool(source.calls))
        await pilot.press("j", "p", "y")
        await wait_for(pilot, lambda: len(source.calls) == 2)
        await pilot.press("k", "X", "y")
        await wait_for(pilot, lambda: len(source.calls) == 3)
        await pilot.press("a", "y")
        await wait_for(pilot, lambda: len(source.calls) == 4)

        app.query_one("#boxes-table", DataTable).focus()
        await pilot.press("S", "y")
        await wait_for(pilot, lambda: len(source.calls) == 5)
        await pilot.press("j", "B", "y")
        await wait_for(pilot, lambda: len(source.calls) == 6)

    drive(app, steps)
    assert seen == [True, []]
    run = "fast-tokenizer-0926-0900-a1f3"
    assert source.calls == [
        ("pause", run),
        ("resume", "fast-tokenizer-0926-0900-77c0"),
        ("stop", run),
        ("attach", run),
        ("stop_box", "box-c86e"),
        ("start_box", "box-41aa"),
    ]


def test_a_finished_run_cannot_be_paused_or_stopped() -> None:
    source = FakeSource()
    app = make_app(source)

    async def steps(pilot: Pilot) -> None:
        await pilot.press("j", "j", "p", "X")
        await pilot.pause(0.1)
        assert not isinstance(app.screen, ConfirmScreen)

    drive(app, steps)
    assert source.calls == []


def test_the_transcript_moves_folds_filters_and_searches() -> None:
    app = make_app()
    seen = {}

    async def steps(pilot: Pilot) -> None:
        await pilot.press("2")
        view = app.query_one(TranscriptView)
        await wait_for(pilot, lambda: bool(view.rows))
        seen["opens_at_end"] = view.focused == len(view.visible_rows) - 1
        await pilot.press("g", "g", "j", "j", "j")
        seen["after_j"] = view.focused
        total = len(view.visible_rows)

        await pilot.press("right_square_bracket")
        seen["section"] = view.visible_rows[view.focused].kind

        # The prompt is the first entry; the first shell call is the sixth.
        await pilot.press("g", "g", "j", "j", "j", "j", "j", "enter")
        await pilot.pause(0.1)
        turn = next(turn for turn in view._turns() if turn.position == view.focused)
        seen["folded"] = (turn.row.kind, turn.mode)

        await pilot.press("b")
        seen["without_bash"] = len(view.visible_rows)
        await pilot.press("b", "slash", *"tokenizer.py", "enter")
        seen["hits"] = len(view.visible_rows)
        await pilot.press("escape")
        seen["cleared"] = len(view.visible_rows) == total
        await pilot.press("E")
        seen["unfold_all"] = view.unfold_all
        await pilot.press("h")
        seen["rail"] = focused(app)

    drive(app, steps)
    assert seen["opens_at_end"]
    assert seen["after_j"] == 3
    assert seen["section"] == "arx"
    assert seen["folded"] == ("tool", "collapsed")
    assert seen["hits"] < seen["without_bash"]
    assert seen["cleared"] and seen["unfold_all"]
    assert seen["rail"] == "RailItem#rail-transcript"


def test_follow_appends_without_moving_a_reader_who_scrolled_up() -> None:
    source = FakeSource()
    app = make_app(source)
    seen = {}

    async def steps(pilot: Pilot) -> None:
        await pilot.press("2")
        view = app.query_one(TranscriptView)
        await wait_for(pilot, lambda: bool(view.rows))
        seen["follow"] = view.follow
        await pilot.press("g", "g")
        await pilot.pause(0.2)
        top_event = view.visible_rows[view.focused].event.index
        rows_before = len(view.rows)

        source.transcript = TRANSCRIPT + (
            b'{"type":"assistant","message":{"content":[{"type":"text","text":"More."}]}}\n'
        )
        view._tick()
        await wait_for(pilot, lambda: len(view.rows) > rows_before)
        seen["grew"] = len(view.rows) - rows_before
        seen["stayed"] = view.visible_rows[view.focused].event.index == top_event

    drive(app, steps)
    assert seen["follow"]
    assert seen["grew"] == 1
    assert seen["stayed"]


def test_the_tail_steps_through_the_logs() -> None:
    app = make_app()
    kinds = []

    async def steps(pilot: Pilot) -> None:
        await pilot.press("t")
        tail = app.query_one(TailView)
        await wait_for(pilot, lambda: tail.read_at is not None)
        for _ in range(4):
            kinds.append(tail.kind)
            await pilot.press("tab")
            await pilot.pause(0.05)

    drive(app, steps)
    assert kinds == ["stderr", "oracle", "proxy", "agent"]


def test_a_run_opened_by_name_stays_current_through_a_refresh() -> None:
    """--run opens a run that is not the table's first row; a later refresh re-highlights the
    table, and the transcript page must still show the opened run."""
    wanted = "attribution-tracer-0925-1410-5d2e"
    prefs = Prefs(
        runs_refresh_seconds=3600,
        run_refresh_seconds=3600,
        transcript_refresh_seconds=3600,
        follow_seconds=3600,
    )
    app = ArxApp(FakeSource(), prefs, open_run=wanted)

    async def steps(pilot: Pilot) -> None:
        await wait_for(pilot, lambda: app.mode == "run")
        app.query_one(RunsView).refresh_now()
        await pilot.pause(0.3)
        await pilot.press("2")
        await wait_for(pilot, lambda: app.mode == "transcript")

        assert app.current_run is not None
        assert app.current_run.run == wanted

    drive(app, steps)


def test_quitting_does_not_wait_for_reads_on_their_way() -> None:
    # A read held by a slow box must not hold up quitting: shutting the read pool down returns
    # at once, without waiting for the running read, and drops the reads queued behind it.
    pool = ReadPool(max_workers=1)
    release = threading.Event()
    running = pool.submit(release.wait, 30)
    queued = pool.submit(lambda: "read")

    started = time.monotonic()
    pool.shutdown(wait=True)
    took = time.monotonic() - started
    release.set()

    assert took < 1.0
    assert queued.cancelled()
    assert running.result(timeout=5) is True
