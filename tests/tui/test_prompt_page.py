"""The prompt a run's agent was given: the Prompt view on the run page, the `p` overlay on the
transcript page, the prompt as the transcript's first entry, and the resume message under each
supervisor `continue` break."""

import asyncio
import io
from collections.abc import Awaitable, Callable

from rich.console import Console
from textual.content import Content
from textual.pilot import Pilot
from textual.widgets import Static

from arx.tui.app import ArxApp
from arx.tui.config import Prefs
from arx.tui.screens.prompt import PromptScreen
from arx.tui.screens.run import RunView
from arx.tui.screens.runs import RunsView
from arx.tui.screens.transcript import FULL, OPEN, TranscriptView, Turn
from tests.tui.fakes import PROMPT, FakeSource

SIZE = (150, 46)
LONG_PROMPT = "# A long task\n\n" + "\n".join(f"- step {number}" for number in range(1, 101))


def make_app(source: FakeSource) -> ArxApp:
    prefs = Prefs(
        runs_refresh_seconds=3600,
        run_refresh_seconds=3600,
        scores_refresh_seconds=3600,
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


def drive(source: FakeSource, steps: Callable[[ArxApp, Pilot], Awaitable[None]]) -> None:
    app = make_app(source)

    async def inner() -> None:
        async with app.run_test(size=SIZE) as pilot:
            runs = app.query_one(RunsView)
            await wait_for(pilot, lambda: bool(runs.shown))
            await steps(app, pilot)

    asyncio.run(inner())


def plain(widget: Static) -> str:
    """What a Static shows, as plain text, whatever renderable it holds."""
    content = widget.content
    if isinstance(content, str):
        return Content.from_markup(content).plain
    console = Console(width=140, record=True, file=io.StringIO())
    console.print(content)
    return console.export_text()


def modal_text(screen: PromptScreen) -> str:
    return " ".join(plain(widget) for widget in screen.query(Static))


def first_turn(view: TranscriptView) -> Turn:
    return next(turn for turn in view._turns() if turn.position == 0)


def test_the_prompt_view_on_the_run_page_shows_the_instruction() -> None:
    seen = {}

    async def steps(app: ArxApp, pilot: Pilot) -> None:
        await pilot.press("enter")
        page = app.query_one(RunView)
        await wait_for(pilot, lambda: page.status is not None)
        await pilot.press("j", "enter")
        await wait_for(pilot, lambda: isinstance(app.screen, PromptScreen))
        await wait_for(pilot, lambda: app.screen.prompt is not None)
        await pilot.pause(0.1)
        seen["text"] = modal_text(app.screen)
        await pilot.press("escape")
        seen["back"] = (type(app.screen).__name__, app.mode)

    drive(FakeSource(), steps)
    assert "Make the tokenizer fast" in seen["text"]
    assert "Keep a short log of what you tried" in seen["text"]
    assert "the copy the run was started with" in seen["text"]
    assert seen["back"] == ("Screen", "run")


def test_p_toggles_the_prompt_over_the_transcript() -> None:
    seen = []

    async def steps(app: ArxApp, pilot: Pilot) -> None:
        await pilot.press("2")
        view = app.query_one(TranscriptView)
        await wait_for(pilot, lambda: bool(view.rows))
        await pilot.press("p")
        await wait_for(pilot, lambda: isinstance(app.screen, PromptScreen))
        seen.append(app.screen.run)
        await pilot.press("p")
        await pilot.pause(0.1)
        seen.append(isinstance(app.screen, PromptScreen))
        seen.append(app.mode)

    drive(FakeSource(), steps)
    assert seen == ["fast-tokenizer-0926-0900-a1f3", False, "transcript"]


def test_the_prompt_is_the_first_entry_and_open() -> None:
    seen = {}

    async def steps(app: ArxApp, pilot: Pilot) -> None:
        await pilot.press("2")
        view = app.query_one(TranscriptView)
        await wait_for(pilot, lambda: bool(view.rows) and view.rows[0].kind == "task_prompt")
        await pilot.press("g", "g")
        await pilot.pause(0.3)
        turn = first_turn(view)
        seen["kind"] = turn.row.kind
        seen["mode"] = turn.block.mode
        seen["clipped"] = turn.block.clipped
        seen["title"] = plain(turn.query_one(".turn-title", Static))
        seen["body"] = plain(turn.query_one(".turn-body", Static))

    drive(FakeSource(), steps)
    assert seen["kind"] == "task_prompt"
    assert seen["mode"] == OPEN
    assert not seen["clipped"]
    assert "Prompt" in seen["title"] and "instruction.md, 20 lines" in seen["title"]
    assert "Make the tokenizer fast" in seen["body"]
    assert PROMPT.startswith("# Make the tokenizer fast")


def test_a_long_prompt_is_clipped_like_a_long_output() -> None:
    class LongPrompt(FakeSource):
        def prompt(self, run: str) -> dict[str, str]:
            return {"text": LONG_PROMPT, "source": "box"}

    seen = {}

    async def steps(app: ArxApp, pilot: Pilot) -> None:
        await pilot.press("2")
        view = app.query_one(TranscriptView)
        await wait_for(pilot, lambda: bool(view.rows) and view.rows[0].kind == "task_prompt")
        await pilot.press("g", "g")
        await pilot.pause(0.3)
        turn = first_turn(view)
        seen["clipped"] = turn.block.clipped
        seen["folded_body"] = plain(turn.query_one(".turn-body", Static))
        await pilot.press("enter")
        await pilot.pause(0.2)
        seen["after_enter"] = view.folds.get(turn.row.row_id)
        seen["whole_body"] = plain(first_turn(view).query_one(".turn-body", Static))

    drive(LongPrompt(), steps)
    assert seen["clipped"]
    assert "+47 lines" in seen["folded_body"]
    assert "step 60" not in seen["folded_body"]
    assert seen["after_enter"] == FULL
    assert "step 60" in seen["whole_body"]


def test_a_continue_break_shows_the_message_the_supervisor_sent() -> None:
    seen = {}

    async def steps(app: ArxApp, pilot: Pilot) -> None:
        await pilot.press("2")
        view = app.query_one(TranscriptView)
        await wait_for(pilot, lambda: bool(view.rows))
        await pilot.press("g", "g")
        await pilot.press("right_square_bracket", "right_square_bracket", "right_square_bracket")
        await pilot.pause(0.3)
        turn = next(turn for turn in view._turns() if turn.position == view.focused)
        seen["event"] = turn.row.event.data.get("event")
        seen["oneline"] = turn.has_class("-oneline")
        seen["body"] = plain(turn.query_one(".turn-body", Static))

    drive(FakeSource(), steps)
    assert seen["event"] == "continue"
    assert not seen["oneline"]
    assert "Your session ended but your time is not up" in seen["body"]


def test_with_the_box_out_of_reach_the_local_task_stands_in_and_says_so() -> None:
    seen = {}

    async def steps(app: ArxApp, pilot: Pilot) -> None:
        app.show_prompt("fast-tokenizer-0926-0900-a1f3")
        await wait_for(pilot, lambda: isinstance(app.screen, PromptScreen))
        await wait_for(pilot, lambda: app.screen.prompt is not None)
        await pilot.pause(0.1)
        seen["text"] = modal_text(app.screen)

    drive(FakeSource(box_down=True), steps)
    assert "task's instruction.md on this machine; it may have changed since" in seen["text"]
