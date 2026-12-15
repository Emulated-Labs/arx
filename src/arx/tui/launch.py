"""Starting the TUI, for `arx tui`.

arx tui                          the runs page
arx tui --run <run>              open straight on a run
arx tui --theme day              start in the light theme
arx tui --screenshot runs.svg    render the runs page once, headless, and exit
"""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import replace
from pathlib import Path

from arx.tui.app import ArxApp
from arx.tui.config import load_prefs
from arx.tui.screens.runs import RunsView
from arx.tui.source import ArxSource

SCREENSHOT_SIZE = (150, 46)
SCREENSHOT_TIMEOUT_SECONDS = 120


async def save_screenshot(app: ArxApp, path: Path) -> None:
    """Run the app headless until a fresh listing has arrived (or the read failed and the page
    fell back to the cache), then save the screen.
    A check that the TUI works against the real boxes without a terminal to look at."""
    async with app.run_test(size=SCREENSHOT_SIZE) as pilot:
        view = app.query_one(RunsView)
        for _ in range(SCREENSHOT_TIMEOUT_SECONDS * 10):
            await pilot.pause(0.1)
            if view.fresh or view.error:
                break
        await pilot.pause(1.0)
        app.save_screenshot(filename=path.name, path=str(path.parent.resolve()))


def run_tui(open_run: str = "", theme: str | None = None, screenshot: Path | None = None) -> None:
    """Run the TUI in this terminal, or with `screenshot` save one headless render instead.
    After a quit the process exits here rather than returning (see the note at the end)."""
    prefs = load_prefs()
    if theme:
        prefs = replace(prefs, theme=theme)
    app = ArxApp(ArxSource(), prefs, open_run=open_run)

    if screenshot:
        asyncio.run(save_screenshot(app, screenshot))
        print(f"saved {screenshot}")
        return
    app.run()

    # The terminal is restored by now. Reads still on their way (a box can hold one for its
    # whole timeout) would keep the process alive while Python joins their threads, so quitting
    # ends it here (app.ReadPool).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(app.return_code or 0)
