"""Display formatters shared by every page, so a number reads the same wherever it shows."""

from __future__ import annotations

from datetime import UTC, datetime

from arx.tui.glyphs import ELLIPSIS


def format_duration(seconds: float | None, compact: bool = False) -> str:
    """`45s`, `12m 05s`, `2h 05m`, `3d 4h`; compact drops the second unit."""
    if seconds is None:
        return ""
    total = int(seconds)
    if total < 60:
        return f"{total}s"
    minutes, remainder = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m" if compact else f"{minutes}m {remainder:02d}s"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h" if compact else f"{hours}h {minutes:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d" if compact else f"{days}d {hours}h"


def format_budget_time(seconds: float | None) -> str:
    """Budget time the way arx prints it, `1h05m`, so the TUI and `arx ls` agree."""
    if seconds is None:
        return "-"
    minutes = int(seconds) // 60
    return f"{minutes // 60}h{minutes % 60:02d}m"


def format_elapsed(seconds: float) -> str:
    """A span for people, at the precision that matters at its size: `45s`, `12m`, `2h 15m`,
    `1d 3h`. How long something has been unreachable, and how old cached data is, read this way
    everywhere."""
    total = max(int(seconds), 0)
    if total < 60:
        return f"{total}s"
    minutes = total // 60
    if minutes < 60:
        return f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {minutes}m" if minutes else f"{hours}h"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h" if hours else f"{days}d"


def time_since(moment: datetime, now: datetime | None = None) -> str:
    """`format_elapsed` of the time from `moment` until now."""
    current = now or datetime.now(UTC)
    return format_elapsed((current - moment).total_seconds())


def format_age(moment: datetime | None, now: datetime | None = None) -> str:
    """How long ago, compact: `12s`, `5m`, `3h`, `4d`; empty when unknown."""
    if moment is None:
        return ""
    current = now or datetime.now(UTC)
    seconds = max((current - moment).total_seconds(), 0)
    return format_duration(seconds, compact=True)


def format_ms(milliseconds: float | None) -> str:
    """`304ms`, `2.1s`, `1m 12s`, for how long a tool call or a session took."""
    if milliseconds is None:
        return ""
    if milliseconds < 1000:
        return f"{int(milliseconds)}ms"
    seconds = milliseconds / 1000
    if seconds < 60:
        return f"{seconds:.1f}s"
    return format_duration(seconds)


def format_size(size: float | None) -> str:
    """`812 B`, `3.4 KB`, `14.2 MB`."""
    if size is None:
        return ""
    value = float(size)
    for unit in ("B", "KB", "MB"):
        if value < 1024:
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def format_money(amount: float | None) -> str:
    """`$48.97`, or three decimals under a dollar so a short session is not `$0.00`."""
    if amount is None:
        return ""
    if amount >= 1:
        return f"${amount:,.2f}"
    return f"${amount:.3f}"


def format_tokens(count: float | None) -> str:
    """`753`, `12.6k`, `1.2M`."""
    if count is None:
        return ""
    if count < 1000:
        return str(int(count))
    if count < 1_000_000:
        return f"{count / 1000:.1f}k"
    return f"{count / 1_000_000:.1f}M"


def format_score(score: float | None) -> str:
    """Four significant figures: task metrics range from rewards in [0, 1] to raw losses."""
    if score is None:
        return ""
    return f"{score:.4g}"


# Units written straight after the number; any other unit gets a space first.
TIGHT_UNITS = ("s", "x", "%")


def format_metric(value: float | None, unit: str) -> str:
    """A metric's value as every view writes it, the table and the chart's axis alike: four
    significant figures and its unit (`0.903`, `1.24s`, `12.84 GB`, `3.1x`), `-` when missing."""
    if value is None:
        return "-"
    number = format_score(value)
    if not unit:
        return number
    return f"{number}{unit}" if unit in TIGHT_UNITS else f"{number} {unit}"


def parse_time(value: str | None) -> datetime | None:
    """An ISO 8601 time as arx and its judge write them (`...Z` or `+00:00`); None if absent."""
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def clip(text: str, width: int) -> str:
    """Cut to at most `width` characters, an ellipsis marking the cut."""
    if len(text) <= width:
        return text
    return text[: max(width - 1, 0)] + ELLIPSIS
