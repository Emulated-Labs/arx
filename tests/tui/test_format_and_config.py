from datetime import UTC, datetime, timedelta

from arx.tui.app import unreachable_words
from arx.tui.config import Prefs, load_prefs
from arx.tui.format import (
    clip,
    format_budget_time,
    format_duration,
    format_elapsed,
    format_score,
    parse_time,
)
from arx.tui.store import Contact


def test_formatters() -> None:
    assert format_duration(59) == "59s"
    assert format_duration(3900) == "1h 05m"
    assert format_duration(3900, compact=True) == "1h"
    assert format_budget_time(3900) == "1h05m"
    assert format_budget_time(None) == "-"
    assert format_score(0.9523809523809523) == "0.9524"
    assert format_score(None) == ""
    assert clip("abcdef", 4).startswith("abc") and len(clip("abcdef", 4)) == 4
    assert clip("abc", 4) == "abc"


def test_times_from_arx_and_its_judge_parse_to_utc() -> None:
    expected = datetime(2026, 9, 26, 17, 43, 42, tzinfo=UTC)

    assert parse_time("2026-09-26T17:43:42Z") == expected
    assert parse_time("2026-09-26T17:43:42+00:00") == expected
    assert parse_time("") is None
    assert parse_time("yesterday") is None


def test_prefs_file_overrides_only_what_it_sets(tmp_path) -> None:
    path = tmp_path / "tui.toml"
    path.write_text('theme = "day"\nfollow_seconds = 2\nrun_refresh_seconds = "soon"\n')

    prefs = load_prefs(path)

    assert prefs.theme == "day"
    assert prefs.follow_seconds == 2.0
    assert prefs.run_refresh_seconds == Prefs().run_refresh_seconds
    assert load_prefs(tmp_path / "missing.toml") == Prefs()


def test_spans_read_at_the_precision_that_matters() -> None:
    assert format_elapsed(45) == "45s"
    assert format_elapsed(3 * 60 + 20) == "3m"
    assert format_elapsed(2 * 3600 + 15 * 60) == "2h 15m"
    assert format_elapsed(2 * 3600) == "2h"
    assert format_elapsed(27 * 3600 + 5 * 60) == "1d 3h"
    assert format_elapsed(-5) == "0s"


def test_the_unreachable_message_is_relative_and_moves_on() -> None:
    """No clock times: how long the part has been out of reach and how old the data shown is."""
    now = datetime.now(UTC)
    contact = Contact(ok_at=None, failing_since=now - timedelta(minutes=3, seconds=5))

    words = unreachable_words("box-4c45", contact, now - timedelta(minutes=4, seconds=10))
    long_ago = Contact(ok_at=None, failing_since=now - timedelta(days=1, hours=3, minutes=2))

    assert words == "box-4c45 unreachable for 3m, showing cached data from 4m ago"
    assert unreachable_words("AWS", long_ago, None) == "AWS unreachable for 1d 3h"
    assert "UTC" not in words
