"""The score chart on the run page and in the scores overlay: the run page keeps its earlier 52
column panel, a little taller, with the Views and Submissions as before; the overlay's is tall;
and the split switcher (public first) and time axis toggle are shared by both places."""

import asyncio
import io
from collections.abc import Awaitable, Callable

import pytest
from rich.console import Console
from textual.pilot import Pilot
from textual.widgets import DataTable

from arx.tui.app import ArxApp
from arx.tui.chart import FOOTER_ROWS, ScoreChart
from arx.tui.config import Prefs
from arx.tui.format import format_metric
from arx.tui.glyphs import BOTTOM_LEFT, BULLET, TEE_LEFT
from arx.tui.screens.run import RunView
from arx.tui.screens.runs import RunsView
from arx.tui.screens.scores import ScoresScreen
from tests.tui.fakes import FakeSource


def make_app() -> ArxApp:
    prefs = Prefs(
        runs_refresh_seconds=3600,
        run_refresh_seconds=3600,
        scores_refresh_seconds=3600,
        transcript_refresh_seconds=3600,
        follow_seconds=3600,
    )
    return ArxApp(FakeSource(), prefs)


async def wait_for(pilot: Pilot, condition: Callable[[], bool], tries: int = 150) -> None:
    for _ in range(tries):
        await pilot.pause(0.02)
        if condition():
            return
    raise AssertionError("the page never got there")


def drive(size: tuple[int, int], steps: Callable[[ArxApp, Pilot], Awaitable[None]]) -> None:
    app = make_app()

    async def inner() -> None:
        async with app.run_test(size=size) as pilot:
            runs = app.query_one(RunsView)
            await wait_for(pilot, lambda: bool(runs.shown))
            await pilot.press("enter")
            page = app.query_one(RunView)
            await wait_for(pilot, lambda: page.status is not None)
            await pilot.pause(0.3)
            await steps(app, pilot)

    asyncio.run(inner())


def drawn(chart: ScoreChart) -> list[str]:
    """The chart as the lines it draws."""
    size = chart.content_size
    console = Console(width=size.width, record=True, file=io.StringIO())
    console.print(chart.render())
    return console.export_text().splitlines()


def plot_shape(lines: list[str]) -> tuple[int, int]:
    """Rows and columns of the plot area: the rows drawn left of the x axis, and the axis
    length."""
    axis = next(line for line in lines if BOTTOM_LEFT in line)
    columns = len(axis.strip()) - 1
    rows = lines.index(axis)
    return rows, columns


@pytest.mark.parametrize("width", [120, 150, 200])
def test_the_run_page_chart_keeps_its_earlier_width_and_is_a_little_taller(width: int) -> None:
    seen = {}

    async def steps(app: ArxApp, pilot: Pilot) -> None:
        chart = app.query_one("#run-score-chart", ScoreChart)
        seen["shape"] = plot_shape(drawn(chart))
        seen["chart_size"] = chart.content_size
        seen["box"] = app.query_one("#run-chart").outer_size
        seen["views_height"] = app.query_one("#views-table", DataTable).outer_size.height
        seen["submissions_height"] = app.query_one("#submissions-table").outer_size.height

    drive((width, 46), steps)
    rows, columns = seen["shape"]

    # The earlier panel was 52 by 11 with a 6-row plot; now 52 by 15 with a 10-row plot.
    assert (seen["box"].width, seen["box"].height) == (52, 15)
    assert 9 <= rows <= 11
    assert rows == seen["chart_size"].height - FOOTER_ROWS
    assert seen["chart_size"].width - columns <= 8
    assert seen["views_height"] == 9
    assert seen["submissions_height"] >= 8


def cells(table: DataTable) -> list[list[str]]:
    """The table's rows as plain text, in the order shown."""
    return [[str(cell) for cell in table.get_row_at(row)] for row in range(table.row_count)]


def test_v_cycles_every_metric_and_w_the_time_axis_everywhere() -> None:
    seen = {}

    async def steps(app: ArxApp, pilot: Pilot) -> None:
        run_chart = app.query_one("#run-score-chart", ScoreChart)
        captions = [drawn(run_chart)[-1]]
        for _ in range(7):
            await pilot.press("v")
            await pilot.pause(0.1)
            captions.append(drawn(run_chart)[-1])
        seen["captions"] = captions
        await pilot.press("v", "v", "w")
        await pilot.pause(0.1)
        seen["wall"] = drawn(run_chart)
        await pilot.press("2")
        await pilot.pause(0.3)
        await pilot.press("s")
        await wait_for(pilot, lambda: isinstance(app.screen, ScoresScreen))
        await pilot.pause(0.2)
        overlay = app.screen.query_one("#scores-chart", ScoreChart)
        seen["overlay"] = drawn(overlay)
        seen["overlay_rows"] = plot_shape(seen["overlay"])[0]
        await pilot.press("v", "w")
        await pilot.pause(0.1)
        seen["overlay_next"] = drawn(overlay)[-1]

        # Back on the run page (hidden, the chart has no size to draw in), same choice there.
        await pilot.press("s", "escape")
        await pilot.pause(0.3)
        seen["run_back"] = drawn(run_chart)[-1]

    drive((150, 46), steps)
    captions = seen["captions"]
    assert "public score, higher is better" in captions[0]
    assert "private score, higher is better" in captions[1]
    assert "time per prompt, lower is better" in captions[2]
    assert "prepare time, lower is better" in captions[3]
    assert "peak GPU memory, lower is better" in captions[4]
    assert "speedup, higher is better" in captions[5]
    assert "memory ratio, higher is better" in captions[6]
    assert "public score" in captions[7]
    assert "time per prompt" in seen["wall"][-1]
    assert any(":" in line for line in seen["wall"][-3:-1])
    assert "time per prompt" in seen["overlay"][-1]
    assert seen["overlay_rows"] >= 18
    assert "prepare time" in seen["overlay_next"]
    assert "prepare time" in seen["run_back"]


def keyed(table: DataTable) -> list[dict[str, str]]:
    """The table's rows as plain text by column key, in the order shown."""
    keys = [str(key.value) for key in table.columns]
    return [dict(zip(keys, row, strict=True)) for row in cells(table)]


def test_the_submissions_rank_on_the_shown_metric_and_mark_its_best() -> None:
    seen = {}

    async def steps(app: ArxApp, pilot: Pilot) -> None:
        table = app.query_one("#submissions-table", DataTable)
        seen["time_order"] = [row["id"] for row in keyed(table)]
        seen["plain"] = keyed(table)
        await pilot.press("o")
        await pilot.pause(0.1)
        seen["by_public"] = keyed(table)
        await pilot.press("v", "v")
        await pilot.pause(0.1)
        seen["by_time"] = keyed(table)
        await pilot.press("v", "v")
        await pilot.pause(0.1)
        seen["by_memory"] = keyed(table)

    drive((150, 46), steps)
    assert seen["time_order"] == ["s0001", "s0002", "s0003", "s0004", "s0005", "s0006"]

    # s0002 failed a gate: it is listed, says so, and ranks nowhere.
    by_id = {row["id"]: row for row in seen["plain"]}
    assert by_id["s0002"]["status"] == "failed gate"
    assert by_id["s0006"]["metric:public"] == "-"

    def order(rows: list[dict[str, str]]) -> list[str]:
        return [row["id"] for row in rows]

    def marked(rows: list[dict[str, str]]) -> list[str]:
        return [row["id"] for row in rows if row["mark"] == BULLET]

    # Public score, higher is better: 0.903 first and marked; the unranked follow in time order.
    assert order(seen["by_public"]) == ["s0004", "s0005", "s0001", "s0002", "s0003", "s0006"]
    assert marked(seen["by_public"]) == ["s0004"]

    # Time per prompt, lower is better: s0002's 0.81s is faster but does not count.
    assert order(seen["by_time"])[:3] == ["s0004", "s0005", "s0001"]
    assert seen["by_time"][0]["metric:seconds_per_prompt"] == "0.94s"
    assert marked(seen["by_time"]) == ["s0004"]

    # Peak GPU memory, lower is better: 17.6 GB wins over the gated 15.1 GB.
    assert seen["by_memory"][0]["id"] == "s0005"
    assert seen["by_memory"][0]["metric:peak_gpu_gb"] == "17.6 GB"
    assert marked(seen["by_memory"]) == ["s0005"]
    assert order(seen["by_memory"])[-3:] == ["s0002", "s0003", "s0006"]


def test_the_best_mark_stays_green_under_the_cursor() -> None:
    seen = {}

    async def steps(app: ArxApp, pilot: Pilot) -> None:
        table = app.query_one("#submissions-table", DataTable)
        await pilot.press("o", "tab")
        await pilot.pause(0.2)
        seen["cursor"] = table.cursor_row
        seen["focused"] = app.focused is table
        strip = table.render_line(table.header_height)
        segments = [segment for segment in strip if segment.text.strip()]
        seen["mark"] = next(segment for segment in segments if BULLET in segment.text)
        seen["value"] = next(segment for segment in segments if "0.903" in segment.text)
        seen["green"] = app.theme_variables["accent-success"]

    drive((150, 46), steps)
    assert seen["cursor"] == 0 and seen["focused"]
    green = seen["green"].lower()
    assert seen["mark"].style.color.get_truecolor().hex == green
    assert seen["value"].style.color.get_truecolor().hex == green
    assert seen["value"].style.bold


def test_the_submissions_fit_the_width_and_keep_the_shown_metric() -> None:
    seen = {}

    async def steps(app: ArxApp, pilot: Pilot) -> None:
        table = app.query_one("#submissions-table", DataTable)
        for _ in range(7):
            keys = [str(key.value) for key in table.columns]
            headers = [str(column.label) for column in table.columns.values()]
            seen.setdefault("layouts", []).append((keys, headers, table.max_scroll_x))
            await pilot.press("v")
            await pilot.pause(0.1)

    drive((150, 46), steps)
    required = ["mark", "id", "label", "status", "metric:public", "metric:private"]
    shown = [
        ("metric:public", "public score"),
        ("metric:private", "private score"),
        ("metric:seconds_per_prompt", "time per prompt"),
        ("metric:prepare_seconds", "prepare time"),
        ("metric:peak_gpu_gb", "peak GPU memory"),
        ("metric:speedup", "speedup"),
        ("metric:memory_ratio", "memory ratio"),
    ]
    for (keys, headers, scroll), (key, label) in zip(seen["layouts"], shown, strict=True):
        assert scroll == 0
        assert all(item in keys for item in required)
        assert headers[keys.index(key)] == label

    # The others go by their short names, as many as fit.
    keys, headers, _scroll = seen["layouts"][0]
    assert headers[keys.index("metric:private")] == "private"
    assert "GPU mem" in headers


def test_a_wide_table_shows_every_column() -> None:
    seen = {}

    async def steps(app: ArxApp, pilot: Pilot) -> None:
        table = app.query_one("#submissions-table", DataTable)
        seen["keys"] = [str(key.value) for key in table.columns]
        seen["scroll"] = table.max_scroll_x

    drive((240, 46), steps)
    assert seen["keys"][4:11] == [
        "metric:public",
        "metric:private",
        "metric:seconds_per_prompt",
        "metric:prepare_seconds",
        "metric:peak_gpu_gb",
        "metric:speedup",
        "metric:memory_ratio",
    ]
    assert seen["keys"][-3:] == ["submitted", "graded", "error"]
    assert seen["scroll"] == 0


def test_the_chart_axis_writes_values_as_the_table_does() -> None:
    seen = {}

    async def steps(app: ArxApp, pilot: Pilot) -> None:
        await pilot.press("v", "v", "v", "v")
        await pilot.pause(0.2)
        seen["lines"] = drawn(app.query_one("#run-score-chart", ScoreChart))

    drive((150, 46), steps)
    labels = [line.split(TEE_LEFT)[0].strip() for line in seen["lines"] if TEE_LEFT in line]
    assert labels
    for label in labels:
        number, unit = label.split(" ")
        assert unit == "GB"
        assert format_metric(float(number), "GB") == label

    # The gated 15.1 GB is not drawn on a memory chart; the axis starts above it.
    assert min(float(label.split(" ")[0]) for label in labels) > 15.1


def test_the_runs_page_best_column_follows_the_metric() -> None:
    app = make_app()
    seen = {}

    async def inner() -> None:
        async with app.run_test(size=(150, 46)) as pilot:
            runs = app.query_one(RunsView)
            await wait_for(pilot, lambda: bool(runs.shown) and len(runs.statuses) == 4)
            table = app.query_one("#runs-table", DataTable)
            seen["public"] = (str(list(table.columns.values())[-1].label), cells(table))
            await pilot.press("v", "v")
            await pilot.pause(0.1)
            seen["time"] = (str(list(table.columns.values())[-1].label), cells(table))

    asyncio.run(inner())
    header, rows = seen["public"]
    assert header == "best public score"
    # The run on a stopped box is never read (nothing can reach it) and has nothing cached.
    assert [row[-1] for row in rows] == ["0.903", "0.903", "0.903", ""]
    header, rows = seen["time"]
    assert header == "best time per prompt"

    # The tokenizer runs rank on time; the other tasks do not declare it.
    assert [row[-1] for row in rows] == ["0.94s", "0.94s", "-", ""]
