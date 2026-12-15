"""The transcript page on a real Claude Code run: every entry starts open with long outputs
clipped, Enter and E fold as documented, and follow mode adds to the document in place without
re-folding anything or moving a reader who is not at the bottom."""

import asyncio
from collections.abc import Awaitable, Callable

from textual.pilot import Pilot

from arx.tui.app import ArxApp
from arx.tui.config import Prefs
from arx.tui.screens.runs import RunsView
from arx.tui.screens.transcript import COLLAPSED, FULL, OPEN, TranscriptView, Turn
from tests.tui.fakes import REAL_TRANSCRIPT, FakeSource

SIZE = (150, 46)

# The first session's opening: the supervisor's start, the init line and seven shell calls.
OPENING_LINES = 40


def real_source(data: bytes) -> FakeSource:
    """The fake source with the real transcript as the live first run's agent.jsonl."""
    return FakeSource(transcript=data)


def make_app(source: FakeSource) -> ArxApp:
    prefs = Prefs(
        runs_refresh_seconds=3600,
        run_refresh_seconds=3600,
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
    source: FakeSource, steps: Callable[[ArxApp, Pilot, TranscriptView], Awaitable[None]]
) -> None:
    app = make_app(source)

    async def inner() -> None:
        async with app.run_test(size=SIZE) as pilot:
            runs = app.query_one(RunsView)
            await wait_for(pilot, lambda: bool(runs.shown))
            await pilot.press("2")
            view = app.query_one(TranscriptView)
            await wait_for(pilot, lambda: bool(view.rows))
            await pilot.pause(0.2)
            await steps(app, pilot, view)

    asyncio.run(inner())


def turn_for(view: TranscriptView, row_id: int) -> Turn:
    return next(turn for turn in view._turns() if turn.row.row_id == row_id)


def test_every_entry_starts_open_and_only_long_output_is_clipped() -> None:
    seen = {}

    async def steps(app: ArxApp, pilot: Pilot, view: TranscriptView) -> None:
        tools = [row for row in view.visible_rows if row.kind == "tool"]
        seen["modes"] = {view.mode_of(row, view.folds.get(row.row_id)) for row in tools}
        await pilot.press("g", "g")
        await pilot.pause(0.3)
        turns = [turn for turn in view._turns() if turn.row.kind == "tool"]
        seen["one_line_tools"] = [turn for turn in turns if turn.has_class("-oneline")]
        seen["clipped"] = sum(1 for turn in turns if turn.block is not None and turn.block.clipped)
        seen["no_empty_rows"] = all(
            turn.row.kind in ("task_prompt", "tool", "arx", "session") for turn in view._turns()
        )

    drive(real_source(REAL_TRANSCRIPT), steps)
    assert seen["modes"] == {OPEN}
    assert seen["one_line_tools"] == []
    assert seen["clipped"] >= 1
    assert seen["no_empty_rows"]


def test_enter_shows_a_clipped_entry_whole_then_folds_it_and_e_shows_everything() -> None:
    seen = []

    async def steps(app: ArxApp, pilot: Pilot, view: TranscriptView) -> None:
        clipped = next(
            turn for turn in view._turns() if turn.block is not None and turn.block.clipped
        )
        view.focus_row(clipped.position)
        await pilot.pause(0.2)
        for _ in range(3):
            await pilot.press("enter")
            await pilot.pause(0.1)
            seen.append(view.folds[clipped.row.row_id])
        await pilot.press("E")
        await pilot.pause(0.1)
        seen.append(view.mode_of(clipped.row, view.folds.get(clipped.row.row_id)))
        await pilot.press("E")
        await pilot.pause(0.1)
        seen.append(view.mode_of(clipped.row, view.folds.get(clipped.row.row_id)))

    drive(real_source(REAL_TRANSCRIPT), steps)
    assert seen == [FULL, COLLAPSED, OPEN, FULL, OPEN]


def cut_after_lines(data: bytes, count: int) -> int:
    """The byte offset just after the first `count` lines."""
    offset = 0
    for _ in range(count):
        offset = data.index(b"\n", offset) + 1
    return offset


def test_follow_adds_in_place_keeping_folds_and_the_readers_place() -> None:
    """The real transcript arrives the way a live run writes it: the opening first, then the
    rest in chunks, some cut mid-line. A reader who folded an entry and scrolled up keeps both;
    once they go to the end, they follow the newest entry."""
    opening = cut_after_lines(REAL_TRANSCRIPT, OPENING_LINES)
    rest = REAL_TRANSCRIPT[opening:]
    chunk = len(rest) // 4 + 1
    pieces = [rest[start : start + chunk] for start in range(0, len(rest), chunk)]
    source = real_source(REAL_TRANSCRIPT[:opening])
    seen = {}

    async def grow(pilot: Pilot, view: TranscriptView, piece: bytes) -> None:
        before = view.reader.byte_count
        source.transcript += piece
        view._tick()
        await wait_for(pilot, lambda: view.reader.byte_count == before + len(piece))
        await pilot.pause(0.3)

    async def steps(app: ArxApp, pilot: Pilot, view: TranscriptView) -> None:
        seen["follow"] = view.follow
        first_rows = len(view.rows)

        # Past the prompt, the start break and the init line: the first shell call.
        await pilot.press("g", "g", "j", "j", "j")
        await pilot.pause(0.2)
        folded_id = view.visible_rows[view.focused].row_id
        await pilot.press("enter")
        await pilot.pause(0.3)
        seen["folded_at_start"] = view.folds.get(folded_id)
        anchor = view._reading_anchor()
        opening_modes = {
            row.row_id: view.mode_of(row, view.folds.get(row.row_id)) for row in view.visible_rows
        }

        for piece in pieces[:-1]:
            await grow(pilot, view, piece)
        seen["grew"] = len(view.rows) > first_rows
        seen["anchor_kept"] = view._reading_anchor() == anchor
        seen["folded_later"] = turn_for(view, folded_id).mode
        seen["modes_kept"] = all(
            view.mode_of(row, view.folds.get(row.row_id)) == mode
            for row in view.visible_rows
            if (mode := opening_modes.get(row.row_id)) is not None
        )

        await pilot.press("G")
        await pilot.pause(0.3)
        await grow(pilot, view, pieces[-1])
        scroll = view.query_one("#events")
        seen["pinned_to_newest"] = view.focused == len(view.visible_rows) - 1
        seen["at_bottom"] = scroll.scroll_y >= scroll.max_scroll_y - 1

    drive(source, steps)
    assert seen["follow"]
    assert seen["folded_at_start"] == COLLAPSED
    assert seen["grew"]
    assert seen["anchor_kept"]
    assert seen["folded_later"] == COLLAPSED
    assert seen["modes_kept"]
    assert seen["pinned_to_newest"] and seen["at_bottom"]


def test_a_call_that_completes_stays_open_and_gains_its_output() -> None:
    """The newest call is running when the page opens; when its result arrives it is redrawn
    in place, still open, now with its output, and the entry widget is the same one."""
    running_end = REAL_TRANSCRIPT.rindex(b'"type": "tool_result"')
    cut = REAL_TRANSCRIPT.rindex(b"\n", 0, running_end) + 1
    source = real_source(REAL_TRANSCRIPT[:cut])
    seen = {}

    async def steps(app: ArxApp, pilot: Pilot, view: TranscriptView) -> None:
        running = [row for row in view.visible_rows if row.kind == "tool" and row.result is None]
        row_id = running[-1].row_id
        widget = turn_for(view, row_id)
        seen["running_open"] = view.mode_of(running[-1], view.folds.get(row_id)) == OPEN
        before = len(REAL_TRANSCRIPT[:cut])
        source.transcript = REAL_TRANSCRIPT
        view._tick()
        await wait_for(pilot, lambda: view.reader.byte_count > before)
        await pilot.pause(0.3)
        after = turn_for(view, row_id)
        seen["same_widget"] = after is widget
        seen["answered"] = after.row.result is not None
        seen["still_open"] = after.block is not None and after.block.mode == OPEN
        seen["has_body"] = after.block is not None and bool(after.block.body)

    drive(source, steps)
    assert seen == {
        "running_open": True,
        "same_widget": True,
        "answered": True,
        "still_open": True,
        "has_body": True,
    }
