"""the TUI's preferences: defaults, overridden by `~/.config/arx/tui.toml` when it exists.

The file is optional and every key in it is optional:

    theme = "day"                 # or "night", the default
    runs_refresh_seconds = 30     # the runs page (an EC2 call and one ssh call per box)
    run_refresh_seconds = 15      # the run page (its box's state and the judge's records)
    scores_refresh_seconds = 10       # the current run's status and scores, on any page
    transcript_refresh_seconds = 15   # the transcript while it follows a live run
    follow_seconds = 5            # the tail while it follows a live run
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from arx.settings import home

PREFS_FILE = "tui.toml"


@dataclass(frozen=True)
class Prefs:
    theme: str = "night"
    runs_refresh_seconds: float = 30.0
    run_refresh_seconds: float = 15.0
    scores_refresh_seconds: float = 10.0
    transcript_refresh_seconds: float = 15.0
    follow_seconds: float = 5.0


def load_prefs(path: Path | None = None) -> Prefs:
    """An absent or unreadable file means the defaults; a key of the wrong type is ignored."""
    target = path or home() / PREFS_FILE
    try:
        values = tomllib.loads(target.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return Prefs()

    defaults = Prefs()
    chosen: dict[str, float | str] = {}
    for option in fields(Prefs):
        value = values.get(option.name)
        default = getattr(defaults, option.name)
        if isinstance(default, float) and isinstance(value, int | float):
            chosen[option.name] = float(value)
        elif isinstance(default, str) and isinstance(value, str):
            chosen[option.name] = value
    return Prefs(**chosen)
