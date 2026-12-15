"""Screenshots of every page in both themes, for docs/tui-screens/.

Offline and side-effect free: the data comes from the test fixtures through the fake source,
so nothing reaches EC2, a box or Modal. Each page is saved as SVG by Textual and turned into
PNG with `qlmanage -t` (macOS), cropped to the page's own aspect with `sips`.

    uv run python scripts/tui_screenshots.py          # both themes
    uv run python scripts/tui_screenshots.py day      # one
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from textual.pilot import Pilot

if TYPE_CHECKING:
    from arx.tui.app import ArxApp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCREENS = ROOT / "docs" / "tui-screens"
SIZE = (150, 46)
PNG_SIZE = 2400

# Where the real transcript is cut for its first screenshot: the opening of its first session.
REAL_OPENING_LINES = 40


class Shooter:
    """Saves the current screen as `<name>-<theme>.svg` once it has settled."""

    def __init__(self, app: ArxApp, pilot: Pilot, theme: str, directory: Path) -> None:
        self.app = app
        self.pilot = pilot
        self.theme = theme
        self.directory = directory

    async def __call__(self, name: str, settle: float = 0.5) -> None:
        await self.pilot.pause(settle)
        filename = f"{name}-{self.theme}.svg"
        self.app.save_screenshot(filename=filename, path=str(self.directory))
        print(f"  {name}-{self.theme}")


async def wait_until(pilot: Pilot, condition: Callable[[], bool], tries: int = 100) -> None:
    for _ in range(tries):
        await pilot.pause(0.05)
        if condition():
            return
    raise RuntimeError("timed out waiting for the page")


async def shoot_theme(theme: str, svg_dir: Path) -> None:
    from tests.tui.fakes import FakeSource

    from arx.tui.app import ArxApp
    from arx.tui.config import Prefs
    from arx.tui.screens.run import RunView
    from arx.tui.screens.runs import RunsView
    from arx.tui.screens.tail import TailView
    from arx.tui.screens.transcript import TranscriptView

    prefs = Prefs(
        theme=theme,
        runs_refresh_seconds=3600,
        run_refresh_seconds=3600,
        transcript_refresh_seconds=3600,
        follow_seconds=3600,
    )
    app = ArxApp(FakeSource(), prefs)
    async with app.run_test(size=SIZE) as pilot:
        shoot = Shooter(app, pilot, theme, svg_dir)
        runs = app.query_one(RunsView)
        await wait_until(pilot, lambda: bool(runs.shown) and bool(runs.statuses))
        await shoot("01-runs")

        await pilot.press("enter")
        run = app.query_one(RunView)
        await wait_until(pilot, lambda: run.status is not None)
        await shoot("02-run", settle=0.8)
        await pilot.press("o", "v", "v")
        await shoot("20-run-ranked-time", settle=0.6)
        await pilot.press("v", "v")
        await shoot("21-run-ranked-memory", settle=0.6)
        await pilot.press("v", "v", "v", "o")
        await pilot.press("tab", "j", "j", "enter")
        await shoot("15-submission-detail", settle=0.5)
        await pilot.press("escape")
        app.query_one("#views-table").focus()
        await pilot.press("j", "enter")
        await shoot("19-prompt", settle=0.6)
        await pilot.press("escape", "k")

        await pilot.press("enter")
        transcript = app.query_one(TranscriptView)
        await wait_until(pilot, lambda: bool(transcript.rows))
        await shoot("03-transcript-end", settle=0.8)
        await pilot.press("s")
        await shoot("16-scores-overlay", settle=0.6)
        await pilot.press("s")
        await pilot.press("g", "g")
        await shoot("04-transcript-top", settle=0.6)
        await pilot.press("j", "j", "j", "j", "j", "enter")
        await shoot("05-transcript-shell-open", settle=0.6)
        edit = next(
            position
            for position, row in enumerate(transcript.visible_rows)
            if row.event.tool == "Edit"
        )
        transcript.focus_row(edit)
        await shoot("06-transcript-edit", settle=0.8)
        await pilot.press("right_square_bracket")
        await pilot.press("right_square_bracket")
        await shoot("07-transcript-sessions", settle=0.8)

        await pilot.press("escape", "t")
        tail = app.query_one(TailView)
        await wait_until(pilot, lambda: tail.read_at is not None)
        await shoot("08-tail", settle=0.6)

        await pilot.press("escape", "escape")
        await pilot.press("question_mark")
        await shoot("09-help")
        await pilot.press("escape")
        await pilot.press("p")
        await shoot("10-confirm-pause")
        await pilot.press("escape")
        await pilot.press("z")
        await shoot("11-runs-zoomed", settle=0.8)
        await pilot.press("z")


async def shoot_real_transcript(theme: str, svg_dir: Path) -> None:
    """The transcript of a real Claude Code run (the trimmed fixture), as a live run shows it:
    first while its opening is all there is, then after the rest has been followed in."""
    from tests.tui.fakes import REAL_TRANSCRIPT, FakeSource

    from arx.tui.app import ArxApp
    from arx.tui.config import Prefs
    from arx.tui.screens.runs import RunsView
    from arx.tui.screens.transcript import TranscriptView

    prefs = Prefs(
        theme=theme,
        runs_refresh_seconds=3600,
        run_refresh_seconds=3600,
        transcript_refresh_seconds=3600,
        follow_seconds=3600,
    )
    opening = 0
    for _ in range(REAL_OPENING_LINES):
        opening = REAL_TRANSCRIPT.index(b"\n", opening) + 1
    source = FakeSource(transcript=REAL_TRANSCRIPT[:opening])
    app = ArxApp(source, prefs)
    async with app.run_test(size=SIZE) as pilot:
        shoot = Shooter(app, pilot, theme, svg_dir)
        runs = app.query_one(RunsView)
        await wait_until(pilot, lambda: bool(runs.shown))
        await pilot.press("2")
        transcript = app.query_one(TranscriptView)
        await wait_until(pilot, lambda: bool(transcript.rows))
        await shoot("12-transcript-real-opening", settle=0.8)
        await pilot.press("g", "g")
        await shoot("13-transcript-real-top", settle=0.6)

        await pilot.press("G")
        await pilot.pause(0.3)
        source.transcript = REAL_TRANSCRIPT
        transcript._tick()
        await wait_until(pilot, lambda: transcript.reader.byte_count == len(REAL_TRANSCRIPT))
        await shoot("14-transcript-real-followed", settle=0.8)


async def shoot_offline(theme: str, svg_dir: Path) -> None:
    """The laptop off the network after a session online: AWS and the box are out of reach, so
    every page shows the cache and says what is unreachable and how old the data is."""
    from tests.tui.fakes import FakeSource

    from arx.tui.app import ArxApp
    from arx.tui.config import Prefs
    from arx.tui.screens.runs import RunsView
    from arx.tui.screens.transcript import TranscriptView

    prefs = Prefs(
        theme=theme,
        runs_refresh_seconds=3600,
        run_refresh_seconds=3600,
        transcript_refresh_seconds=3600,
        follow_seconds=3600,
    )
    app = ArxApp(FakeSource(aws_down=True, box_down=True), prefs)
    async with app.run_test(size=SIZE) as pilot:
        shoot = Shooter(app, pilot, theme, svg_dir)
        runs = app.query_one(RunsView)
        await wait_until(pilot, lambda: bool(runs.shown) and bool(runs.error))
        await shoot("17-offline-runs", settle=0.8)
        await pilot.press("2")
        transcript = app.query_one(TranscriptView)
        await wait_until(pilot, lambda: bool(transcript.rows) and bool(transcript.read_error))
        await shoot("18-offline-transcript", settle=0.8)


def to_png(svg_dir: Path) -> None:
    """qlmanage renders each SVG through WebKit and names its output `<file>.svg.png`."""
    SCREENS.mkdir(parents=True, exist_ok=True)
    svgs = sorted(svg_dir.glob("*.svg"))
    subprocess.run(
        ["qlmanage", "-t", "-s", str(PNG_SIZE), "-o", str(svg_dir), *map(str, svgs)],
        check=True,
        capture_output=True,
    )
    for svg in svgs:
        target = SCREENS / f"{svg.stem}.png"
        shutil.copyfile(svg_dir / f"{svg.name}.png", target)
        crop_to_svg(svg, target)
        shutil.copyfile(svg, SCREENS / svg.name)


def crop_to_svg(svg: Path, png: Path) -> None:
    """qlmanage draws the page centred on a square thumbnail; crop to the page's own aspect."""
    match = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg.read_text())
    if match is None:
        return
    width, height = float(match.group(1)), float(match.group(2))
    rows = round(PNG_SIZE * height / width) if width >= height else PNG_SIZE
    columns = PNG_SIZE if width >= height else round(PNG_SIZE * width / height)
    subprocess.run(
        ["sips", "--cropToHeightWidth", str(rows), str(columns), str(png)],
        check=True,
        capture_output=True,
    )


def main() -> None:
    themes = sys.argv[1:] or ["night", "day"]
    svg_dir = Path(tempfile.mkdtemp(prefix="arx-tui-screens-"))
    for theme in themes:
        print(theme)

        # A fresh arx home per theme: the TUI writes its cache there, never into the real one,
        # and the offline pages show what the online session cached.
        pages_home = tempfile.mkdtemp(prefix="arx-tui-home-")
        os.environ["ARX_HOME"] = pages_home
        asyncio.run(shoot_theme(theme, svg_dir))
        asyncio.run(shoot_offline(theme, svg_dir))
        real_transcript_home = tempfile.mkdtemp(prefix="arx-tui-home-")
        os.environ["ARX_HOME"] = real_transcript_home
        asyncio.run(shoot_real_transcript(theme, svg_dir))

    to_png(svg_dir)
    shutil.rmtree(svg_dir, ignore_errors=True)
    print(f"saved to {SCREENS}")


if __name__ == "__main__":
    main()
