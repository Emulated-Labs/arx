"""The transcript page: a run's agent.jsonl read as a document.

Rows come from `arx.tui.transcript.build_rows`. Each is laid out in scrollback columns
(docs/tui-style.md): a bullet before tool and thinking headers, bodies under the bullet after a
blank row, output on a `bg-dark` panel, diffs as numbered bands, an accent rail beside open
shell and generic tool blocks, one blank row between entries and none between one-line
entries, and a thin selection box around the focused one. The supervisor's events are section
breaks across the page, so the document reads as sessions.

Every entry is shown whole, as a terminal agent shows its own scrollback; only an output
longer than 60 lines is clipped to its first 40 and last 15 around `+N lines`. Enter shows a
clipped entry whole, then folds it to its header, then opens it again; E shows everything
whole. A fold the reader chose belongs to the entry, not to its widget, so it survives every
refresh.

Follow mode re-reads only what was appended, then changes the document in place: an entry that
gained something (a call that got its result, a heartbeat, a task notice) is redrawn where it
is, new entries are added at the end, and nothing else is touched. A reader at the bottom stays
at the bottom; anyone else keeps the line they were reading exactly where it was on screen.
Rows mount in chunks so a long transcript opens at once. Filters hide families and search
narrows to matching rows and marks the terms.

The transcript is cached on this machine as it is read, so the page opens on the cached copy at
once and asks the box only for what came after; while the box is out of reach the page keeps
showing the cached copy and says so. The run's scores sit in a chip at the top right and in an
overlay (`s`), both updated whenever the app reads the scores again.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import Any

from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.theme import Theme
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Input, Static

from arx.agents import transcript_format
from arx.logs import TOOL_ARGUMENT, one_line
from arx.tui.document import (
    BandRow,
    Colors,
    SectionBreak,
    diff_band,
    fold_row,
    guess_lexer,
    highlight,
    highlight_terms,
    hunks_from_patch,
    hunks_from_strings,
    markdown,
    numbered_panel,
    output_panel,
)
from arx.tui.format import (
    format_budget_time,
    format_duration,
    format_money,
    format_ms,
    format_size,
    format_tokens,
    parse_time,
)
from arx.tui.glyphs import (
    BOTTOM_LEFT,
    BOTTOM_RIGHT,
    BULLET,
    CHECK,
    CHEVRON,
    ELLIPSIS,
    GROUP,
    HOLLOW,
    PROMPT,
    TOP_LEFT,
    TOP_RIGHT,
)
from arx.tui.messages import Failed, Loaded
from arx.tui.scores import scores_chip
from arx.tui.source import RunPrompt, RunRow, RunStatus
from arx.tui.store import Snapshot
from arx.tui.transcript import (
    Event,
    Metrics,
    Row,
    TranscriptReader,
    build_rows,
    summarize_other,
    transcript_metrics,
)
from arx.tui.widgets import (
    PromptBox,
    app_of,
    chip,
    escape,
    failure,
    key_hint,
    loading,
    stat_line,
    status_line,
)

CHUNK = 120
COMMAND_LINES = 8
ARGUMENT_WIDTH = 100
FOLD_AFTER = 60
FOLD_HEAD = 40
FOLD_TAIL = 15
THINKING_FADE = 0.7
FAMILY_LABELS = (
    ("thinking", "t"),
    ("message", "m"),
    ("tool", "o"),
    ("bash", "b"),
    ("error", "x"),
    ("info", "i"),
)

# The three ways a foldable row can show: its header alone, open with long outputs clipped
# (the default), or entirely.
COLLAPSED = "collapsed"
OPEN = "open"
FULL = "full"

# Rows that fold: tool calls, thinking and grouped lines. Everything else is always open.
FOLDABLE_KINDS = frozenset({"tool", "thinking", "info_group", "task_prompt"})

# The prompt the run was started with is not in agent.jsonl (the supervisor pipes it to Claude
# on stdin); the page puts it first, as this row, under an id no transcript event can have.
PROMPT_ROW_ID = -1
ONE_LINE_KINDS = frozenset({"session", "arx", "raw", "line", "rate_limit"})

# Claude Code's tool names, grouped by how the document draws them.
EDIT_TOOLS = frozenset({"edit", "multiedit"})
READ_TOOLS = frozenset({"read"})
WRITE_TOOLS = frozenset({"write", "notebookedit"})
SEARCH_TOOLS = frozenset({"grep", "glob"})
LIST_TOOLS = frozenset({"ls"})
TODO_TOOLS = frozenset({"todowrite"})
PATH_KEYS = ("file_path", "path", "notebook_path")

# The supervisor's exit codes for a session the budget cut off (timeout, then its kill).
CUT_OFF_CODES = ("124", "137")
_NUMBERED_LINE = re.compile(r"^\s*(\d+)(?:\u2192|\t)")


@dataclass
class Block:
    """A rendered row: the bullet before its header, the header, the body under it, the rail
    beside it, and whether something in it was clipped (so Enter would show more)."""

    bullet: str
    title: RenderableType
    body: Sequence[RenderableType] = ()
    rail: str = ""
    clipped: bool = False
    mode: str = OPEN
    muted_title: RenderableType | None = None


def row_key(row: Row) -> tuple[object, ...]:
    """What makes two versions of a row draw the same, for an incremental refresh."""
    result_index = row.result.index if row.result is not None else None
    return (
        row.kind,
        row.event.index,
        result_index,
        len(row.events),
        row.revisions,
        len(row.tasks),
        row.elapsed_seconds,
    )


def strip_line_numbers(lines: list[str]) -> tuple[list[str], int]:
    """A Read result that numbers its own lines (`cat -n` style, or Claude's arrow form): the
    text without the numbers and the first number, so the panel's gutter carries them. A
    number is taken only when it is the line's own, so a line that merely starts with digits
    keeps them."""
    first = _NUMBERED_LINE.match(lines[0]) if lines else None
    if first is None:
        return lines, 1
    start = int(first.group(1))
    stripped: list[str] = []
    for offset, line in enumerate(lines):
        match = _NUMBERED_LINE.match(line)
        if match and int(match.group(1)) == start + offset:
            line = line[match.end() :]
        stripped.append(line)
    return stripped, start


def is_oneline(row: Row, mode: str) -> bool:
    """Rows drawn as a single line, which stack with no gap between them."""
    if row.kind in FOLDABLE_KINDS:
        return mode == COLLAPSED
    if row.kind == "raw":
        return "\n" not in row.event.text.strip()
    if row.kind == "arx" and row.event.data.get("message"):
        return False
    return row.kind in ONE_LINE_KINDS


def row_text(row: Row) -> str:
    """Everything a search should see in a row: its text, its tool input and its result."""
    parts = [row.event.text, row.event.tool]
    inputs = row.event.data.get("input")
    if isinstance(inputs, dict):
        parts.append(json.dumps(inputs))
    if row.result is not None:
        parts.append(row.result.text)
    if row.kind == "arx":
        data = row.event.data
        parts.append(f"{data.get('event', '')} {data.get('detail', '')} {data.get('message', '')}")
    for event in row.events:
        parts.append(summarize_other(event))
    return "\n".join(part for part in parts if part).lower()


def tool_argument(tool: str, inputs: dict[str, Any]) -> str:
    """The one input that says what a tool call is about (a fetch's url, a task's
    description), as arx's own log printer picks it; else every input on one line, cut short.
    The full inputs are in the body when the call is opened."""
    key = TOOL_ARGUMENT.get(tool)
    if key and inputs.get(key):
        return one_line(str(inputs[key]), ARGUMENT_WIDTH)
    return one_line(json.dumps(inputs), ARGUMENT_WIDTH) if inputs else ""


def background_state(row: Row) -> str:
    """How a call's background task stands, for its header: Claude Code sends a notice when it
    starts a task for a call and another when the task ends. A task that runs in the foreground
    (a long command the agent waits for) says nothing the call's own result does not."""
    backgrounded = {
        task.data.get("task_id")
        for task in row.tasks
        if task.data.get("subtype") == "task_started" and task.data.get("is_backgrounded")
    }
    if not backgrounded:
        return ""
    endings = [
        str(task.data.get("status") or "done")
        for task in row.tasks
        if task.data.get("subtype") == "task_notification"
        and task.data.get("task_id") in backgrounded
    ]
    return f"background, {endings[-1]}" if endings else "background, running"


class Corners:
    """The corners of the selection box, drawn in the gap row above or below the selected
    entry with nothing between them. A renderable, because the corners sit at the row's two
    edges and only render time knows how far apart those are."""

    def __init__(self, top: bool, colour: str) -> None:
        self.top = top
        self.colour = colour

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        left, right = (TOP_LEFT, TOP_RIGHT) if self.top else (BOTTOM_LEFT, BOTTOM_RIGHT)
        gap = " " * max(options.max_width - 2, 0)
        yield Text(left + gap + right, style=self.colour, no_wrap=True, overflow="crop")


class EventScroll(VerticalScroll, can_focus=True):
    """The document. Tells the page when the reader nears either end so the next chunk mounts."""

    def watch_scroll_y(self, old: float, new: float) -> None:
        super().watch_scroll_y(old, new)
        owner = self.parent
        if not isinstance(owner, TranscriptView):
            return
        if new >= self.max_scroll_y - 8:
            owner.mount_later()
        elif new <= 8:
            owner.mount_earlier()


class Turn(Vertical):
    """One entry of the document: a gap row on top that also carries the selection corners,
    then a frame whose sides are the selection box, a rail column inside it, and the content
    padded two columns each side. The header is a two-cell bullet beside the title, so a
    wrapped title hangs under itself; the body runs under the bullet. Every child is built with
    its final content in compose, so a mounted turn never changes height later."""

    def __init__(self, view: TranscriptView, position: int, row: Row) -> None:
        super().__init__(classes="turn")
        self.view = view
        self.position = position
        self.row = row
        self.block: Block | None = None
        self._painted: tuple[object, ...] | None = None
        self._flags: tuple[bool, bool, bool] | None = None
        self.set_class(row.is_error, "-error")
        self.set_class(row.kind == "prompt", "-prompt")

    @property
    def mode(self) -> str | None:
        """The reader's fold for this entry, if any. The page keeps it by entry, so it outlives
        this widget through remounts, filters and refreshes."""
        return self.view.folds.get(self.row.row_id)

    def compose(self) -> ComposeResult:
        block = self.build()
        yield Static("", classes="turn-gap")
        with Vertical(classes="turn-frame"), Vertical(classes="turn-rail"):
            with Horizontal(classes="turn-head"):
                marker = Static(block.bullet, classes="turn-marker")
                marker.styles.width = 2 if block.bullet else 0
                yield marker
                yield Static(block.title, classes="turn-title")
            body = Static(Group(*block.body) if block.body else "", classes="turn-body")
            body.display = bool(block.body)
            yield body
        yield Static("", classes="turn-gap-bottom")

    def on_mount(self) -> None:
        self.apply_rail()
        self.paint_selection()

    def build(self) -> Block:
        """Describe the row and set the classes that follow from it."""
        mode = self.view.mode_of(self.row, self.mode)
        block = self.view.render_row(self.row, mode)
        self.block = block
        self.set_class(is_oneline(self.row, mode), "-oneline")
        self.set_class(self.view.dense(self.position, mode), "-dense")
        return block

    def update_dense(self) -> None:
        """Recompute whether this turn stacks tight under the one above, without rebuilding
        it: opening or closing a row changes only its neighbour's gap."""
        mode = self.view.mode_of(self.row, self.mode)
        self.set_class(self.view.dense(self.position, mode), "-dense")

    def apply_rail(self) -> None:
        """The accent rail's colour, one class per rail token."""
        rail = self.query_one(".turn-rail", Vertical)
        token = self.block.rail if self.block is not None else ""
        for name in (
            "accent-success",
            "accent-error",
            "accent-running",
            "accent-tool",
            "gray-dim",
            "warning",
        ):
            rail.set_class(token == name, f"-rail-{name}")

    def replace_row(self, row: Row) -> None:
        """A newer version of the same entry (it got its result, a heartbeat or a task notice):
        redraw it in place, keeping its fold."""
        self.row = row
        self.set_class(row.is_error, "-error")
        self.refresh_text()

    def refresh_text(self) -> None:
        """Rebuild the turn's content in place, for a newer row, a new fold or a new theme."""
        self._painted = None
        block = self.build()
        marker = self.query_one(".turn-marker", Static)
        marker.update(block.bullet)
        marker.styles.width = 2 if block.bullet else 0
        self.query_one(".turn-title", Static).update(block.title)
        body = self.query_one(".turn-body", Static)
        body.display = bool(block.body)
        body.update(Group(*block.body) if block.body else "")
        self.apply_rail()

    def show_selection(self, focused: bool, below_focused: bool, last: bool) -> None:
        """The selection box: its sides on the focused turn, its corners in the gap rows. A
        focused one-line turn gets a band instead of corners; a foldable one shows a chevron in
        place of its bullet. A turn whose children are not composed yet keeps the state and
        paints it on mount."""
        flags = (focused, below_focused, last)
        if flags == self._flags and self._painted is not None:
            return
        self._flags = flags
        self.set_class(focused, "-focused")
        self.set_class(below_focused, "-below-focused")
        self.set_class(last, "-last")
        if self.is_mounted and self.query(".turn-gap"):
            self.paint_selection()

    def paint_selection(self) -> None:
        """Draw the selection corners and the header (muted or not, bullet or chevron) for the
        state `show_selection` set."""

        # A turn on its way out (a rebuild removed it) may have lost its children already.
        if not self.query(".turn-title"):
            self._painted = None
            return
        focused = self.has_class("-focused")
        below_focused = self.has_class("-below-focused")
        last = self.has_class("-last")
        colour = self.view.palette()["selection-border"]
        oneline = self.has_class("-oneline")

        # Moving the cursor repaints every mounted turn; only the two or three whose state
        # changed need new content, and skipping the rest keeps j/k and Enter quick.
        state = (focused, below_focused, last, oneline, colour, id(self.block))
        if state == self._painted:
            return
        self._painted = state

        top = self.query_one(".turn-gap", Static)
        if focused and not oneline:
            top.update(Corners(True, colour))
        elif below_focused:
            top.update(Corners(False, colour))
        else:
            top.update("")
        bottom = self.query_one(".turn-gap-bottom", Static)
        bottom.update(Corners(False, colour) if focused and last and not oneline else "")

        block = self.block
        if block is None:
            return

        # A collapsed row reads muted until it is selected, its bullet stepped down to faint.
        collapsed = block.mode == COLLAPSED
        muted = collapsed and not focused and block.muted_title is not None
        title = block.muted_title if muted and block.muted_title is not None else block.title
        self.query_one(".turn-title", Static).update(title)
        if block.bullet:
            marker = block.bullet
            if collapsed and not focused and "$accent-error" not in marker:
                marker = f"[$faint]{BULLET if BULLET in marker else GROUP}[/]"
            if focused and (block.clipped or block.mode == COLLAPSED):
                marker = marker.replace(BULLET, CHEVRON).replace(GROUP, CHEVRON)
            self.query_one(".turn-marker", Static).update(marker)

    def on_click(self) -> None:
        self.view.focus_row(self.position)
        self.view.action_unfold()


class TranscriptView(Vertical):
    BINDINGS = [
        Binding("j,down", "move(1)", "next", show=False),
        Binding("k,up", "move(-1)", "previous", show=False),
        Binding("ctrl+d,d", "page(1)", "half page down", show=False),
        Binding("ctrl+u,u", "page(-1)", "half page up", show=False),
        Binding("g", "top_tap", "first", show=False),
        Binding("G", "last", "last", show=False),
        Binding("enter,l,right", "unfold", "unfold", show=False),
        Binding("h,left", "leave", "rail", show=False),
        Binding("E", "unfold_all", "unfold all", show=False),
        Binding("slash", "search", "search", show=False),
        Binding("escape", "escape", "clear search or back", show=False),
        Binding("n", "next_hit", "next hit", show=False),
        Binding("N", "previous_hit", "previous hit", show=False),
        Binding("f", "follow", "follow", show=False),
        Binding("s", "scores", "scores", show=False),
        Binding("p", "prompt", "prompt", show=False),
        Binding("left_square_bracket", "section(-1)", "previous session", show=False),
        Binding("right_square_bracket", "section(1)", "next session", show=False),
        Binding("t", "family('thinking')", "thinking", show=False),
        Binding("m", "family('message')", "messages", show=False),
        Binding("o", "family('tool')", "tools", show=False),
        Binding("b", "family('bash')", "bash", show=False),
        Binding("x", "family('error')", "errors", show=False),
        Binding("i", "family('info')", "info", show=False),
    ]

    def __init__(self, id: str) -> None:  # noqa: A002  Textual's own parameter name
        super().__init__(id=id)
        self.run: RunRow | None = None
        self.reader = TranscriptReader("raw")
        self.rows: list[Row] = []
        self.visible_rows: list[Row] = []
        self.metrics = Metrics()
        self.families: dict[str, bool] = {name: True for name, _ in FAMILY_LABELS}
        self.terms: list[str] = []
        self.focused = 0
        self.window_start = 0
        self.window_end = 0
        self.pinned = True
        self.updated_at: datetime | None = None
        self.unfold_all = False
        self.folds: dict[int, str] = {}
        self.follow = False
        self.read_error = ""
        self.scores: Snapshot[RunStatus | None] | None = None
        self.prompt_row: Row | None = None
        self._timer: Timer | None = None
        self._last_g = 0.0
        self._loading = False
        self._colors: Colors | None = None

    @property
    def crumbs(self) -> str:
        name = escape(self.run.run) if self.run is not None else "run"
        return f"runs {CHEVRON} {name} {CHEVRON} transcript"

    @property
    def footer_hints(self) -> str:
        hints = [
            ("j/k", "entry"),
            ("d/u", "page"),
            ("Enter", "fold"),
            ("[ ]", "session"),
            ("/", "search"),
            ("t m o b x i", "filters"),
            ("f", "follow"),
            ("s", "scores"),
            ("p", "prompt"),
            ("Esc", "back"),
        ]
        return key_hint(hints)

    def compose(self) -> ComposeResult:
        with Horizontal(id="tx-top"):
            yield Static("", classes="toolbar", id="tx-head")
            yield Static("", id="tx-scores")
        yield Static("", classes="chip-row", id="tx-chips")
        field = Input(
            placeholder="search: words are ANDed; Enter applies, Esc clears",
            id="tx-search",
        )
        yield PromptBox(field, id="tx-search-box")
        yield EventScroll(id="events")
        yield Static("open a run from the runs page", classes="status-strip", id="tx-status")

    def on_mount(self) -> None:
        self.query_one("#tx-search-box", PromptBox).display = False
        self.render_chips()
        self.app.theme_changed_signal.subscribe(self, self._theme_changed)

    def focus_primary(self) -> None:
        self.query_one("#events", EventScroll).focus()

    def palette(self) -> Colors:
        """The active theme's colours for building bodies; cached until the theme changes."""
        if self._colors is None:
            app = app_of(self)
            dark = bool(getattr(app.current_theme, "dark", True))
            self._colors = Colors(app.theme_variables, dark)
        return self._colors

    def _theme_changed(self, theme: Theme) -> None:
        """Bodies carry resolved colours, so a theme switch rebuilds the mounted turns."""
        self._colors = None
        for turn in self._turns():
            turn.refresh_text()
        self._apply_focus_class(scroll_to=False)

    # -- loading -----------------------------------------------------------------------------

    def show(self, run: RunRow) -> None:
        """Open a run's transcript. The same run again only resumes following; another starts
        from the cached copy at once and reads what came after it."""
        app = app_of(self)
        same = self.run is not None and self.run.run == run.run
        self.run = run
        app.refresh_chrome()
        self.render_head()
        if same and self.reader.events:
            if run.is_live and not self.follow:
                self.follow = True
                self._reschedule()
            return

        self.reader = TranscriptReader(transcript_format(run.agent_kind))
        self.rows = []
        self.visible_rows = []
        self.folds = {}
        self.unfold_all = False
        self.query_one("#events", EventScroll).remove_children()
        self.window_start = self.window_end = 0
        self.follow = run.is_live
        self.pinned = True
        self.scores = app.statuses.get(run.run) or app.store.cached_status(run.run)
        self.render_scores()
        prompt = app.prompt_of(run.run)
        self.prompt_row = prompt_row(prompt) if prompt is not None else None
        app.load_prompt(run.run)
        cached = app.store.cached_log(run.run, "agent")
        if cached:
            self.reader.feed(cached)
            self.rows = self.compose_rows()
            self.metrics = transcript_metrics(self.reader.events)
            self.render_head()
            self.apply_filters(anchor="end")
        self.load()
        self._reschedule()
        app.refresh_scores(run.run)

    def _reschedule(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        if self.follow:
            seconds = app_of(self).prefs.transcript_refresh_seconds
            self._timer = self.set_interval(seconds, self._tick)

    def _tick(self) -> None:
        if self.follow and not self._loading and app_of(self).mode == "transcript":
            scroll = self.query_one("#events", EventScroll)
            self.pinned = scroll.scroll_y >= scroll.max_scroll_y - 3
            self.load(quiet=True)

    def refresh_now(self) -> None:
        self.load()

    def load(self, quiet: bool = False) -> None:
        """Read what was appended since the last read (the whole file the first time)."""
        run = self.run
        if run is None:
            return
        app = app_of(self)
        self._loading = True
        if not quiet:
            self.set_status(loading("reading the transcript"))
        offset = self.reader.byte_count
        key = (run.run, offset)
        app.spawn(self, "transcript", key, app.store.read_log, run.run, "agent", offset)

    def on_loaded(self, message: Loaded) -> None:
        """New bytes of agent.jsonl: the first read lays the document out, a later one merges
        into it. An answer for another run or offset is dropped."""
        run = self.run
        if message.topic != "transcript" or run is None:
            return
        if message.key != (run.run, self.reader.byte_count):
            return
        self._loading = False
        self.updated_at = datetime.now(UTC)
        self.read_error = ""
        first_load = not self.rows
        added = self.reader.feed(message.payload)
        if not added and not first_load:
            self.render_status()
            return

        self.rows = self.compose_rows()
        self.metrics = transcript_metrics(self.reader.events)
        self.render_head()
        if first_load:
            self.apply_filters(anchor="end")
        else:
            self.merge_rows()

    def on_failed(self, message: Failed) -> None:
        if message.topic == "transcript":
            message.stop()
            self._loading = False
            self.read_error = message.error
            self.render_status()

    # -- filtering and mounting --------------------------------------------------------------

    def row_visible(self, row: Row) -> bool:
        family = row.family
        if family in self.families and not self.families[family]:
            return False
        if row.is_error and not self.families["error"]:
            return False
        if not self.terms:
            return True
        haystack = row_text(row)
        return all(term in haystack for term in self.terms)

    def apply_filters(self, anchor: str = "focus") -> None:
        """Recompute the visible rows and remount a window of them.

        `anchor` says where the reader lands: `end` (a fresh transcript opens at the bottom),
        `focus` (the same event stays in view after a filter or search change), or `scroll`
        (the scroll offset is kept, for a rebuild after an update).
        """
        scroll = self.query_one("#events", EventScroll)
        previous_event = None
        if self.visible_rows and self.focused < len(self.visible_rows):
            previous_event = self.visible_rows[self.focused].event.index
        previous_y = scroll.scroll_y

        self.visible_rows = [row for row in self.rows if self.row_visible(row)]
        total = len(self.visible_rows)
        target = max(total - 1, 0)
        if anchor != "end" and previous_event is not None:
            target = next(
                (
                    position
                    for position, row in enumerate(self.visible_rows)
                    if row.event.index >= previous_event
                ),
                target,
            )
        self.focused = target
        self.remount_around(target)
        self.render_chips()
        self.render_status()

        if anchor == "end":
            self.call_after_refresh(self._scroll_end)
        elif anchor == "scroll":
            self.call_after_refresh(partial(scroll.scroll_to, y=previous_y, animate=False))
            self._apply_focus_class(scroll_to=False)
        else:
            self.call_after_refresh(self._apply_focus_class, True)

    def remount_around(self, position: int) -> None:
        """Replace the mounted window with one that contains `position`."""
        scroll = self.query_one("#events", EventScroll)
        scroll.remove_children()
        total = len(self.visible_rows)
        start = max(0, min(position - CHUNK // 2, total - CHUNK)) if total > CHUNK else 0
        self.window_start = self.window_end = start
        self.mount_range(start, min(total, start + CHUNK))

    def mount_range(self, start: int, end: int, before_first: bool = False) -> None:
        """Mount visible rows [start, end) after the window, or before it when `before_first`."""
        if end <= start:
            return
        scroll = self.query_one("#events", EventScroll)
        widgets: list[Widget] = [
            Turn(self, position, self.visible_rows[position]) for position in range(start, end)
        ]
        if before_first:
            first = next(iter(scroll.query(Turn)), None)
            if first is not None:
                scroll.mount_all(widgets, before=first)
            else:
                scroll.mount_all(widgets)
            self.window_start = start
        else:
            scroll.mount_all(widgets)
            self.window_end = end
        self.render_status()

    def mount_later(self) -> None:
        total = len(self.visible_rows)
        if self.window_end < total:
            self.mount_range(self.window_end, min(total, self.window_end + CHUNK))

    def mount_earlier(self) -> None:
        """Prepend the previous chunk and keep what the reader sees where it is."""
        if self.window_start <= 0:
            return
        scroll = self.query_one("#events", EventScroll)
        old_max = scroll.max_scroll_y
        old_y = scroll.scroll_y
        start = max(0, self.window_start - CHUNK)
        self.mount_range(start, self.window_start, before_first=True)

        def restore() -> None:
            added = scroll.max_scroll_y - old_max
            scroll.scroll_to(y=old_y + added, animate=False)

        self.call_after_refresh(restore)

    def merge_rows(self) -> None:
        """After a follow read, change only what changed.

        When the entries on screen are still there in the same order (the usual case: new
        entries only ever arrive at the end), each one whose content changed is redrawn in
        place with its fold kept, and the new ones are mounted after them. Otherwise (a todo
        list rewritten, two lines folded into a group) the window is rebuilt, still with every
        fold kept. Either way a reader pinned to the end follows the newest entry, and anyone
        else keeps the line they were reading where it was.
        """
        fresh = [row for row in self.rows if self.row_visible(row)]
        old_ids = [row.row_id for row in self.visible_rows]
        fresh_ids = [row.row_id for row in fresh]
        anchor = None if self.pinned else self._reading_anchor()
        if fresh_ids[: len(old_ids)] != old_ids:
            self.visible_rows = fresh
            self.focused = min(self.focused, max(len(fresh) - 1, 0))
            self.remount_around(self.focused)
        else:
            changed = {
                position
                for position, (old, new) in enumerate(zip(self.visible_rows, fresh, strict=False))
                if row_key(old) != row_key(new)
            }
            for turn in self._turns():
                if turn.position in changed:
                    turn.replace_row(fresh[turn.position])
            window_reached_end = self.window_end >= len(self.visible_rows)
            self.visible_rows = fresh
            if window_reached_end:
                self.mount_range(self.window_end, len(fresh))

        self.render_chips()
        if self.pinned and self.visible_rows:
            self.focused = len(self.visible_rows) - 1
            self.call_after_refresh(self._scroll_end)
        elif anchor is not None:
            self.call_after_refresh(self._restore_anchor, anchor)
        self._apply_focus_class(scroll_to=False)

    def _reading_anchor(self) -> tuple[int, float] | None:
        """The entry at the top of the view and how far into it the view starts, so a refresh
        can put that line back at the same place on screen."""
        scroll = self.query_one("#events", EventScroll)
        top = scroll.scroll_y
        for turn in self._turns():
            region = turn.virtual_region
            if region.y + region.height > top:
                return turn.row.row_id, top - region.y
        return None

    def _restore_anchor(self, anchor: tuple[int, float]) -> None:
        row_id, offset = anchor
        turn = next((turn for turn in self._turns() if turn.row.row_id == row_id), None)
        if turn is None:
            return
        scroll = self.query_one("#events", EventScroll)
        scroll.scroll_to(y=turn.virtual_region.y + offset, animate=False)

    def _scroll_end(self) -> None:
        scroll = self.query_one("#events", EventScroll)
        scroll.scroll_end(animate=False)
        self._apply_focus_class(scroll_to=False)

    def dense(self, position: int, mode: str) -> bool:
        """No gap row above this entry: it and the one before it are both one-liners."""
        if position <= 0 or position >= len(self.visible_rows):
            return False
        if not is_oneline(self.visible_rows[position], mode):
            return False
        previous = self.visible_rows[position - 1]
        override = self.folds.get(previous.row_id)
        return is_oneline(previous, self.mode_of(previous, override))

    # -- folding -----------------------------------------------------------------------------

    def row_running(self, row: Row) -> bool:
        """A tool call still waiting for its result, or the thinking at the very end, in the
        latest session of a live run. An unanswered call from an earlier session was cut off."""
        if self.run is None or not self.run.is_live or not self.visible_rows:
            return False
        latest_session = self.rows[-1].session if self.rows else 0
        if row.kind == "tool":
            return row.result is None and row.session == latest_session
        return row is self.visible_rows[-1]

    def default_mode(self, row: Row) -> str:
        """Every entry starts open, long outputs clipped; only a group of bookkeeping lines
        starts folded, since it is there to be skipped."""
        return COLLAPSED if row.kind == "info_group" else OPEN

    def mode_of(self, row: Row, override: str | None) -> str:
        """E shows every foldable row whole; otherwise the reader's fold, else the default."""
        if row.kind not in FOLDABLE_KINDS:
            return OPEN
        if self.unfold_all:
            return FULL
        return override or self.default_mode(row)

    def next_mode(self, current: str, clipped: bool) -> str:
        """What Enter does: an open entry with something clipped shows it whole, and a whole
        or unclipped one folds to its header; a folded one opens again."""
        if current == OPEN and clipped:
            return FULL
        if current == COLLAPSED:
            return OPEN
        return COLLAPSED

    def render_row(self, row: Row, mode: str) -> Block:
        """The row in a mode: open and full are the whole description, clipped or not;
        collapsed keeps the header alone, on one line, with no rail and a muted copy."""
        if row.kind not in FOLDABLE_KINDS:
            return self.describe(row, False)
        block = self.describe(row, mode == FULL)
        block.mode = mode
        if mode == COLLAPSED:
            block.body = ()
            block.rail = ""
            if isinstance(block.title, Text):
                # A folded row is one line: a shell call with a description keeps the
                # description and drops its `$ command` lines.
                first_line = block.title
                if "\n" in block.title.plain:
                    first_line = block.title.split("\n")[0]
                block.title = first_line
                muted = first_line.copy()
                muted.stylize(self.palette()["gray"])
                block.muted_title = muted
        return block

    def text(self, value: str, style: str) -> Text:
        """Plain text in a colour, with the search terms marked."""
        return highlight_terms(Text(value, style=style), self.terms)

    def fold(self, lines: list[str], unfolded: bool) -> tuple[list[str], int]:
        """A long output keeps its head and tail: the lines to show and how many are hidden
        (at position FOLD_HEAD). Unfolded shows everything."""
        if unfolded or len(lines) <= FOLD_AFTER:
            return lines, 0
        omitted = len(lines) - FOLD_HEAD - FOLD_TAIL
        return lines[:FOLD_HEAD] + lines[-FOLD_TAIL:], omitted

    def panel_rows(
        self,
        lines: list[str],
        style: str,
        unfolded: bool,
    ) -> tuple[list[BandRow], bool]:
        """Output lines as panel rows, folded, with a `+N lines` marker where they fold."""
        colors = self.palette()
        shown, hidden = self.fold(lines, unfolded)
        rows = [BandRow(Text(""), self.text(line, style)) for line in shown]
        if hidden:
            rows.insert(FOLD_HEAD, fold_row(hidden, colors))
        return rows, bool(hidden)

    def head(
        self,
        verb: str,
        argument: Text | None = None,
        details: list[str] | None = None,
    ) -> Text:
        """A tool header, `Verb argument (details)`: the verb bold `text-primary`, the details
        `gray-dim`."""
        colors = self.palette()
        title = Text(verb, style=f"bold {colors['text-primary']}")
        if argument is not None and argument.plain:
            title.append(" ")
            title.append_text(argument)
        shown = [detail for detail in details or [] if detail]
        if shown:
            title.append(f"  ({', '.join(shown)})", style=colors["gray-dim"])
        return highlight_terms(title, self.terms)

    def bullet(self, token: str, glyph: str = BULLET) -> str:
        return f"[${token}]{glyph}[/]"

    # -- describing rows ---------------------------------------------------------------------

    def describe(self, row: Row, unfolded: bool) -> Block:
        """The bullet, header, body and rail for one row."""
        event = row.event
        data = event.data
        colors = self.palette()
        gray = colors["gray"]

        if row.kind == "arx":
            return self.describe_arx(row)
        if row.kind == "session":
            tools = data.get("tools")
            parts = [
                str(data["model"]) if data.get("model") else "",
                f"in {data['cwd']}" if data.get("cwd") else "",
                f"{len(tools)} tools" if isinstance(tools, list) else "",
            ]
            detail = ", ".join(part for part in parts if part)
            title = f"{data.get('agent', 'Claude Code')} session"
            heading = f"{title}: {detail}" if detail else title
            return Block("", self.text(heading, gray))
        if row.kind == "prompt":
            title = self.text(event.text.strip(), colors["text-primary"])
            return Block(self.bullet("accent-user", PROMPT), title)
        if row.kind == "task_prompt":
            return self.describe_task_prompt(row, unfolded)
        if row.kind == "prose":
            blocks = markdown(event.text, colors, self.terms)
            return Block("", Group(*blocks))
        if row.kind == "thinking":
            live_tail = self.row_running(row)
            label = f"Thinking{ELLIPSIS}" if live_tail else "Thought"
            title = self.text(label, f"bold {gray}")
            body = markdown(event.text, colors.faded(THINKING_FADE), self.terms)
            return Block(self.bullet("gray-bright"), title, body, rail="gray-dim")
        if row.kind == "tool":
            return self.describe_tool(row, unfolded)
        if row.kind == "result":
            return self.describe_result(row)
        if row.kind == "info_group":
            counts: dict[str, int] = {}
            for item in row.events:
                label = summarize_other(item)
                counts[label] = counts.get(label, 0) + 1
            ranked = sorted(counts.items(), key=lambda pair: -pair[1])[:4]
            summary = ", ".join(
                f"{label} x{count}" if count > 1 else label for label, count in ranked
            )
            title = self.text(f"{len(row.events)} events", f"bold {colors['gray-bright']}")
            title.append(f"  ({summary})", style=colors["gray-dim"])
            lines: list[RenderableType] = []
            if unfolded:
                for item in row.events[:300]:
                    lines.append(self.text(json.dumps(item.data)[:200], gray))
            return Block(self.bullet("gray", GROUP), title, lines)
        if row.kind == "rate_limit":
            return self.describe_rate_limit(row)
        if row.kind == "line" and event.type == "task":
            description = str(event.data.get("description") or event.data.get("summary") or "")
            status = str(event.data.get("status") or "started")
            return Block("", self.text(f"task {status}: {description}", gray))
        if row.kind == "line" and event.type == "tool_result":
            first = event.text.splitlines()[0] if event.text else "(empty)"
            return Block("", self.text(f"result of an earlier call: {first}", gray))
        if row.kind == "line":
            return Block("", self.text(summarize_other(event), gray))
        lines_of_text = event.text.splitlines() or [""]
        title = self.text(lines_of_text[0], gray)
        rest = [self.text(line, gray) for line in lines_of_text[1:]]
        return Block("", title, rest)

    def describe_arx(self, row: Row) -> Block:
        """A supervisor event as a section break: what happened on the left in its state's
        colour, the budget spent at that moment and the time of day on the right."""
        colors = self.palette()
        data = row.event.data
        name = str(data.get("event", ""))
        used_seconds = int(data.get("used_seconds") or 0)
        detail = str(data.get("detail") or "")
        session = f"Session {row.session}"
        glyph, token, words = BULLET, "gray-bright", name.capitalize()
        if name == "start":
            glyph, token = BULLET, "accent-running"
            words = f"{session} started" + (f" ({detail})" if detail else "")
        elif name == "continue":
            glyph, token, words = BULLET, "accent-running", f"{session} continued"
        elif name == "exit" and detail in CUT_OFF_CODES:
            glyph, token, words = HOLLOW, "gray-bright", f"{session} cut off by the budget"
        elif name == "exit":
            failed = detail not in ("", "0")
            glyph, token = HOLLOW, "warning" if failed else "gray-bright"
            words = f"{session} exited" + (f" with code {detail}" if failed else "")
        elif name == "waiting":
            glyph, token = BULLET, "warning"
            words = "Waiting without spending budget" + (f": {detail}" if detail else "")
        elif name == "finish":
            glyph, token = CHECK, "accent-success"
            words = "The agent ran finish" + (f": {detail}" if detail else "")
        elif name == "paused":
            glyph, token, words = HOLLOW, "warning", "Paused"
        elif name == "finished":
            glyph, token, words = CHECK, "accent-success", "Finished"
            budget_spent = self.run is not None and used_seconds >= self.run.budget_seconds
            if budget_spent:
                words = "Finished: the budget is spent"

        label = Text(f"{glyph} ", style=colors[token])
        label.append(words, style=f"bold {colors[token]}")
        highlight_terms(label, self.terms)
        used = format_budget_time(used_seconds)
        budget = format_budget_time(self.run.budget_seconds) if self.run else "-"
        moment = parse_time(str(data.get("at") or ""))
        clock = f", {moment:%H:%M} UTC" if moment else ""
        note = Text(f"{used} of {budget}{clock}", style=colors["gray"])
        body: list[RenderableType] = []
        message = str(data.get("message") or "")
        if message:
            # What the supervisor sent the agent to resume the session (not in its own stream).
            sent = Text(f"{PROMPT} ", style=colors["accent-user"])
            sent.append_text(self.text(message, colors["text-secondary"]))
            body.append(sent)
        rule = SectionBreak(label, note, colors["selection-border"])
        return Block("", rule, body)

    def describe_task_prompt(self, row: Row, unfolded: bool) -> Block:
        """The prompt the run was started with: `Prompt (instruction.md, N lines)` and the
        text as markdown, a long prompt clipped like a long output until it is shown whole."""
        colors = self.palette()
        text = row.event.text
        lines = text.splitlines()
        source = str(row.event.data.get("source") or "")
        details = [f"instruction.md, {len(lines)} lines"]
        if source == "task":
            details.append("from the local task")
        title = self.head("Prompt", None, details)
        shown, hidden = self.fold(lines, unfolded)
        if hidden:
            head = markdown("\n".join(shown[:FOLD_HEAD]), colors, self.terms)
            tail = markdown("\n".join(shown[FOLD_HEAD:]), colors, self.terms)
            marker = Text(f"{ELLIPSIS} +{hidden} lines", style=colors["gray"])
            body = [*head, marker, *tail]
        else:
            body = markdown(text, colors, self.terms)
        return Block(self.bullet("accent-user", PROMPT), title, body, clipped=bool(hidden))

    def describe_rate_limit(self, row: Row) -> Block:
        """A rate limit that held the agent up: one quiet line with the limit and when it
        lifts, marked with a hollow bullet in the warning colour."""
        colors = self.palette()
        info = row.event.data.get("rate_limit_info") or {}
        kind = str(info.get("rateLimitType") or "usage").replace("_", " ")
        resets = info.get("resetsAt")
        until = ""
        if isinstance(resets, int | float):
            until = f" until {datetime.fromtimestamp(resets, UTC):%H:%M} UTC"
        title = Text(f"{HOLLOW} ", style=colors["warning"])
        title.append_text(self.text(f"Rate limited ({kind}){until}", colors["gray"]))
        return Block("", title)

    def describe_result(self, row: Row) -> Block:
        """Claude's end-of-session line: how it ended, its turns, cost and tokens. Its text
        repeats the last message above it, so it is not drawn again."""
        data = row.event.data
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        cost = data.get("total_cost_usd")
        duration = data.get("duration_ms")
        facts = [
            str(data.get("subtype", "")),
            f"{data.get('num_turns', '?')} turns",
            format_ms(duration) if isinstance(duration, (int, float)) else "",
            format_money(cost) if isinstance(cost, (int, float)) else "",
            f"{format_tokens(usage.get('input_tokens'))} in / "
            f"{format_tokens(usage.get('output_tokens'))} out",
        ]
        token = "accent-error" if row.is_error else "accent-success"
        title = self.head("Session result", None, facts)
        return Block(self.bullet(token), title)

    def describe_tool(self, row: Row, unfolded: bool) -> Block:
        """A tool call: its state in the bullet and the header's details, then drawn the way
        its family is (shell, search, edit, file, todos), else its inputs and its output."""
        event = row.event
        colors = self.palette()
        tool = event.tool or "tool"
        lowered = tool.lower()
        raw_inputs = event.data.get("input")
        inputs: dict[str, Any] = raw_inputs if isinstance(raw_inputs, dict) else {}
        failed = row.is_error
        running = self.row_running(row)
        state = "accent-error" if failed else "accent-running" if running else ""
        bullet = self.bullet(state or "gray-bright")
        details: list[str] = []
        if running and row.elapsed_seconds:
            details.append(f"running, {format_duration(row.elapsed_seconds)}")
        elif running:
            details.append("running")
        background = background_state(row)
        if background:
            details.append(background)
        if row.revisions:
            details.append(f"{row.revisions + 1} revisions")

        if event.is_bash:
            return self.describe_shell(row, unfolded, inputs, bullet, state, details)

        path = str(next((inputs[key] for key in PATH_KEYS if inputs.get(key)), ""))
        path_text = self.text(path, colors["path"])
        if lowered in SEARCH_TOOLS or lowered in LIST_TOOLS:
            return self.describe_search(row, unfolded, bullet, details, inputs, path)
        if lowered in EDIT_TOOLS:
            return self.describe_edit(row, bullet, details, inputs, path)
        if lowered in READ_TOOLS or lowered in WRITE_TOOLS:
            return self.describe_file(row, unfolded, bullet, details, inputs, path_text)

        if lowered in TODO_TOOLS:
            return self.describe_todos(row, bullet, details, inputs)

        argument = self.text(tool_argument(tool, inputs), colors["gray"])
        title = self.head(tool, argument, details)
        block = self.generic_body(row, unfolded, bullet, title, state)
        input_lines = json.dumps(inputs, indent=2).splitlines() if inputs else []
        shown, hidden = self.fold(input_lines, unfolded)
        body: list[RenderableType] = [self.text(line, colors["gray-dim"]) for line in shown]
        if hidden:
            marker = Text(f"{ELLIPSIS} +{hidden} lines", style=colors["gray"])
            body.insert(FOLD_HEAD, marker)
        if body and block.body:
            body.append(Text(""))
        block.body = [*body, *block.body]
        block.clipped = block.clipped or bool(hidden)
        return block

    def describe_todos(
        self,
        row: Row,
        bullet: str,
        details: list[str],
        inputs: dict[str, Any],
    ) -> Block:
        """The agent's todo list: how many items and how many are done in the header, then
        each item with a check when done, a live bullet when in progress, a hollow one when
        pending."""
        colors = self.palette()
        todos = [item for item in inputs.get("todos") or [] if isinstance(item, dict)]
        done = sum(1 for item in todos if item.get("status") == "completed")
        summary = self.text(f"{len(todos)} items, {done} done", colors["gray"])
        title = self.head("Todos", summary, details)
        marks = {
            "completed": (CHECK, "accent-success"),
            "in_progress": (BULLET, "accent-running"),
        }
        lines: list[RenderableType] = []
        for item in todos:
            glyph, token = marks.get(str(item.get("status")), (HOLLOW, "gray-dim"))
            line = Text(f"{glyph} ", style=colors[token])
            line.append_text(self.text(str(item.get("content", "")), colors["text-primary"]))
            lines.append(line)
        return Block(bullet, title, lines, rail="accent-tool")

    def describe_shell(
        self,
        row: Row,
        unfolded: bool,
        inputs: dict[str, Any],
        bullet: str,
        state: str,
        details: list[str],
    ) -> Block:
        """`Run <command>`, the command highlighted as shell, or `Run <description>` with the
        command on a `$` line under it; stdout on the panel, stderr in red, a rail in the
        call's state colour (green when it succeeded)."""
        colors = self.palette()
        result = row.result
        command = str(inputs.get("command", "")).rstrip()
        description = str(inputs.get("description", "") or "").strip()
        stdout = str(result.data.get("stdout", "")) if result else ""
        stderr = str(result.data.get("stderr", "")) if result else ""
        output = stdout if result and "stdout" in result.data else (result.text if result else "")
        if result and result.data.get("interrupted"):
            details.append("interrupted")
        if row.is_error:
            details.append("failed")

        # A long script in the command (a heredoc) shows its first lines until the entry is
        # shown whole, like a long output.
        command_lines = command.splitlines()
        hidden_command = 0
        if not unfolded and len(command_lines) > COMMAND_LINES:
            hidden_command = len(command_lines) - COMMAND_LINES
            command = "\n".join(command_lines[:COMMAND_LINES])
        highlighted = highlight(command, "bash", colors)
        shell = highlight_terms(Text("\n").join(highlighted), self.terms)
        if hidden_command:
            shell.append(f"\n{ELLIPSIS} +{hidden_command} lines", style=colors["gray"])
        if description:
            title = self.head("Run", self.text(description, colors["text-primary"]), details)
            title.append("\n")
            title.append("$ ", style=colors["gray-dim"])
            title.append_text(shell)
        else:
            title = self.head("Run", shell, details)

        output_style = colors["accent-error"] if row.is_error else colors["text-primary"]
        rows, folded = ([], False)
        if output.strip():
            output_lines = output.rstrip("\n").splitlines()
            rows, folded = self.panel_rows(output_lines, output_style, unfolded)
        if stderr.strip():
            error_rows, error_folded = self.panel_rows(
                stderr.rstrip("\n").splitlines(),
                colors["accent-error"],
                unfolded,
            )
            rows += error_rows
            folded = folded or error_folded
        body: list[RenderableType] = [output_panel(rows, colors)] if rows else []
        if result is not None and not rows:
            body = [self.text("(no output)", colors["gray"])]
        clipped = folded or bool(hidden_command)
        return Block(bullet, title, body, rail=state or "accent-success", clipped=clipped)

    def describe_edit(
        self,
        row: Row,
        bullet: str,
        details: list[str],
        inputs: dict[str, Any],
        path: str,
    ) -> Block:
        """`Edit <path> +a/-r` and the change as a diff: with the file's own line numbers
        when Claude Code's result carries the patch, without numbers when it does not."""
        colors = self.palette()
        result = row.result
        structured = result.data.get("result") if result is not None else None
        hunks = []
        if isinstance(structured, dict):
            hunks = hunks_from_patch(structured.get("structuredPatch"))
        if not hunks:
            edits = inputs.get("edits") if isinstance(inputs.get("edits"), list) else [inputs]
            for edit in edits:
                if isinstance(edit, dict):
                    old = str(edit.get("old_string", ""))
                    new = str(edit.get("new_string", ""))
                    hunks += hunks_from_strings(old, new)

        removed = sum(1 for hunk in hunks for line in hunk.lines if line.startswith("-"))
        added = sum(1 for hunk in hunks for line in hunk.lines if line.startswith("+"))
        title = self.head("Edit", self.text(path, colors["path"]), details)
        title.append("  ")
        title.append(f"+{added}", style=colors["diff-insert-fg"])
        title.append("/", style=colors["gray-dim"])
        title.append(f"-{removed}", style=colors["diff-delete-fg"])
        new_code = "\n".join(line[1:] for hunk in hunks for line in hunk.lines)
        lexer = guess_lexer(path, new_code)
        body: list[RenderableType] = [diff_band(hunks, lexer, colors)]
        if row.is_error and result is not None:
            body.append(self.text(result.text, colors["accent-error"]))
        return Block(bullet, title, body)

    def describe_file(
        self,
        row: Row,
        unfolded: bool,
        bullet: str,
        details: list[str],
        inputs: dict[str, Any],
        path_text: Text,
    ) -> Block:
        """`Read <path> (a-b of N)` or `Write <path> (N lines)`, the text on the panel with a
        line-number gutter and code colours. A Read takes the file from Claude Code's
        structured result when there is one, else from the result text."""
        colors = self.palette()
        result = row.result
        lowered = row.event.tool.lower()
        is_read = lowered in READ_TOOLS
        content = str(inputs.get("content", ""))
        first_number = 1
        total: int | None = None
        if is_read and result is not None:
            structured = result.data.get("result")
            file = structured.get("file") if isinstance(structured, dict) else None
            if isinstance(file, dict) and isinstance(file.get("content"), str):
                content = file["content"]
                first_number = int(file.get("startLine") or 1)
                total = file.get("totalLines") if isinstance(file.get("totalLines"), int) else None
            else:
                content = result.text

        content_lines = content.splitlines()
        if is_read and first_number == 1:
            content_lines, first_number = strip_line_numbers(content_lines)
        count = len(content_lines)
        span = f"{count} lines"
        if total and count and (first_number > 1 or count < total):
            span = f"{first_number}-{first_number + count - 1} of {total}"
        verb = "Read" if is_read else "Write"
        title = self.head(verb, path_text, [span, *details])
        if row.is_error and result is not None:
            return Block(bullet, title, [self.text(result.text, colors["accent-error"])])
        if not content_lines:
            return Block(bullet, title, [])

        shown, hidden = self.fold(content_lines, unfolded)
        lexer = guess_lexer(str(path_text), "\n".join(shown))
        highlighted = highlight("\n".join(shown), lexer, colors)
        lines = [highlight_terms(line, self.terms) for line in highlighted]
        folds = {FOLD_HEAD: hidden} if hidden else {}
        body = [numbered_panel(lines, first_number, colors, folds)]
        return Block(bullet, title, body, clipped=bool(hidden))

    def describe_search(
        self,
        row: Row,
        unfolded: bool,
        bullet: str,
        details: list[str],
        inputs: dict[str, Any],
        path: str,
    ) -> Block:
        """`Search "pattern" in path` with the pattern green and the path in the path colour,
        or `List path`; the matches under it in `gray`."""
        colors = self.palette()
        if row.event.tool.lower() in LIST_TOOLS:
            title = self.head("List", self.text(path or ".", colors["path"]), details)
        else:
            pattern = str(inputs.get("pattern") or "")
            argument = self.text(f'"{pattern}"', colors["accent-success"])
            if path:
                argument.append(" in ", style=colors["text-primary"])
                argument.append_text(self.text(path, colors["path"]))
            title = self.head("Search", argument, details)
        return self.generic_body(row, unfolded, bullet, title, "", rail=False)

    def generic_body(
        self,
        row: Row,
        unfolded: bool,
        bullet: str,
        title: Text,
        state: str,
        rail: bool = True,
    ) -> Block:
        """A tool's output under its header in `gray`, red when it failed, folded when long."""
        colors = self.palette()
        body: list[RenderableType] = []
        folded = False
        if row.result is not None:
            style = colors["accent-error"] if row.is_error else colors["gray"]
            shown, hidden = self.fold(row.result.text.splitlines(), unfolded)
            texts: list[RenderableType] = [self.text(line, style) for line in shown]
            if hidden:
                marker = Text(f"{ELLIPSIS} +{hidden} lines", style=colors["gray"])
                texts.insert(FOLD_HEAD, marker)
            body = texts
            folded = bool(hidden)

        # Search and list results draw no rail; other tools draw accent-tool, or their state.
        rail_token = (state or "accent-tool") if rail else state
        return Block(bullet, title, body, rail=rail_token, clipped=folded)

    # -- chrome ------------------------------------------------------------------------------

    def render_head(self) -> None:
        """The run's name over its transcript's facts: model, sessions, turns, cost, tokens,
        withheld thinking and the budget spent."""
        run = self.run
        if run is None:
            return
        metrics = self.metrics
        head = f"[b $text-primary]{escape(run.run)}[/]  [$gray]transcript[/]"
        tokens = ""
        if metrics.input_tokens or metrics.output_tokens:
            tokens = (
                f"{format_tokens(metrics.input_tokens)} / {format_tokens(metrics.output_tokens)}"
            )
        withheld = ""
        if metrics.withheld_thinking:
            withheld = f"{metrics.withheld_thinking} withheld"
        used = format_budget_time(self.used_seconds())
        budget = f"{used} of {format_budget_time(run.budget_seconds)}"
        facts = stat_line(
            [
                ("Model", metrics.model or run.agent),
                ("Sessions", str(metrics.sessions) if metrics.sessions else ""),
                ("Turns", str(metrics.turns) if metrics.turns else ""),
                ("Cost", format_money(metrics.cost_usd)),
                ("Tokens", tokens),
                ("Thinking", withheld),
                ("Budget", budget),
            ]
        )
        self.query_one("#tx-head", Static).update(f"{head}\n{facts}")

    def refresh_ages(self) -> None:
        self.render_scores()
        self.render_status()

    def compose_rows(self) -> list[Row]:
        """The document's rows: the prompt first, when it is known, then the transcript's."""
        rows = build_rows(self.reader.events)
        return [self.prompt_row, *rows] if self.prompt_row is not None else rows

    def show_prompt_entry(self, run: str, prompt: RunPrompt) -> None:
        """The run's prompt arrived (or was read again): put it first in the document. With
        rows already on screen this goes through the merge, so folds and the reader's place
        are kept."""
        if self.run is None or run != self.run.run:
            return
        entry = prompt_row(prompt)
        if self.prompt_row is not None and self.prompt_row.event.data == entry.event.data:
            return
        self.prompt_row = entry
        first_rows = not self.rows
        self.rows = self.compose_rows()
        if first_rows:
            self.apply_filters(anchor="end")
        else:
            self.merge_rows()

    def used_seconds(self) -> int | None:
        """The budget spent: from the latest reading of the run's status, which the app takes
        every few seconds, else from the listing."""
        if self.scores is not None and self.scores.value is not None:
            return self.scores.value.used_seconds
        return self.run.used_seconds if self.run is not None else None

    def show_scores(self, run: str, snapshot: Snapshot[RunStatus | None]) -> None:
        """A newer reading of the run's scores and clock, from the app's timer."""
        if self.run is None or run != self.run.run:
            return
        self.scores = snapshot
        self.render_scores()
        self.render_head()

    def update_row(self, row: RunRow) -> None:
        """The run's row from a newer listing: its status and clock, without a reload."""
        if self.run is not None and row.run == self.run.run:
            self.run = row
            self.render_head()

    def render_scores(self) -> None:
        snapshot = self.scores
        status = snapshot.value if snapshot is not None else None
        read_at = snapshot.read_at if snapshot is not None else None
        fresh = snapshot.fresh if snapshot is not None else True
        summary = scores_chip(status, read_at, fresh)
        self.query_one("#tx-scores", Static).update(summary)

    def render_chips(self) -> None:
        counts: dict[str, int] = {}
        for row in self.rows:
            counts[row.family] = counts.get(row.family, 0) + 1
        counts["error"] = sum(1 for row in self.rows if row.is_error)
        chips = [
            chip(f"{name} {counts.get(name, 0)}", self.families[name]) + f" [$faint]{key}[/]"
            for name, key in FAMILY_LABELS
        ]
        if self.terms:
            query = escape(" ".join(self.terms))
            chips.append(f"[$gray]search:[/] [$text-primary]{query}[/]")
        self.query_one("#tx-chips", Static).update("  ".join(chips))

    def render_status(self) -> None:
        """The strip under the document: the focused entry's position, the events read,
        whether it follows, and what went wrong reading."""
        if not self.rows:
            if self.run is not None and self.read_error:
                note = app_of(self).contact_note(self.run)
                self.set_status(note or failure(self.read_error))
            return
        total = len(self.visible_rows)
        position = f"{self.focused + 1} of {total}" if total else "0 rows"
        size = format_size(self.reader.byte_count)
        events = f"[$gray]{len(self.reader.events)} events, {size}[/]"
        follow = ""
        if self.follow:
            pin = "pinned to the end" if self.pinned else "G pins to the end"
            follow = f"[$accent-running]{BULLET} following[/] [$gray-dim]{pin}[/]"
        trouble = ""
        if self.run is not None and self.read_error:
            trouble = app_of(self).contact_note(self.run) or failure(self.read_error)
        parts = [f"[$text-secondary]{position}[/]", events, follow, trouble]
        self.set_status(status_line(parts))

    def set_status(self, markup: str) -> None:
        self.query_one("#tx-status", Static).update(markup)

    # -- focus and movement ------------------------------------------------------------------

    def _turns(self) -> list[Turn]:
        """The mounted turns in order. They are the document's direct children, so reading
        those is much cheaper than a query over the whole subtree."""
        scroll = self.query_one("#events", EventScroll)
        return [child for child in scroll.children if isinstance(child, Turn)]

    def _apply_focus_class(self, scroll_to: bool) -> None:
        """Hand every mounted turn its part of the selection box, and with `scroll_to` bring
        the focused one into view."""
        turns = self._turns()
        last_position = len(self.visible_rows) - 1

        # A focused one-liner is marked by its band, not corners, so nothing goes below it.
        boxed = False
        if 0 <= self.focused < len(self.visible_rows):
            row = self.visible_rows[self.focused]
            boxed = not is_oneline(row, self.mode_of(row, self._focused_override()))
        for turn in turns:
            turn.show_selection(
                focused=turn.position == self.focused,
                below_focused=boxed and turn.position == self.focused + 1,
                last=turn.position == last_position,
            )
        if scroll_to:
            target = next((turn for turn in turns if turn.position == self.focused), None)
            if target is not None:
                self._scroll_into_view(target)
        self.render_status()

    def _scroll_into_view(self, target: Turn, attempts: int = 0) -> None:
        """Scroll the least that brings the turn into view; a turn taller than the view shows
        from its top. A turn mounted this frame has no size yet, so the scroll waits a frame."""
        scroll = self.query_one("#events", EventScroll)
        region = target.virtual_region
        if region.height == 0 and attempts < 5:
            self.call_after_refresh(self._scroll_into_view, target, attempts + 1)
            return
        view_top = scroll.scroll_y
        view_height = max(scroll.scrollable_content_region.height, 1)
        top = region.y
        bottom = region.y + region.height
        if top < view_top or region.height >= view_height:
            scroll.scroll_to(y=top, animate=False)
        elif bottom > view_top + view_height:
            scroll.scroll_to(y=bottom - view_height, animate=False)

    def focus_row(self, position: int) -> None:
        """Focus a visible row, remounting the window around it when it is outside, and
        scroll it into view."""
        if not self.visible_rows:
            return
        self.focused = max(0, min(position, len(self.visible_rows) - 1))
        self.pinned = self.focused == len(self.visible_rows) - 1
        if self.focused < self.window_start or self.focused >= self.window_end:
            self.remount_around(self.focused)

            # Two frames: the first lays the new turns out, the second can scroll to one.
            self.call_after_refresh(self.call_after_refresh, self._apply_focus_class, True)
        else:
            self._apply_focus_class(scroll_to=True)

    def action_move(self, delta: int) -> None:
        self.focus_row(self.focused + delta)

    def action_page(self, direction: int) -> None:
        """d and u: scroll half a page, then focus the turn nearest where the eye lands."""
        scroll = self.query_one("#events", EventScroll)
        scroll.scroll_relative(y=direction * max(scroll.size.height // 2, 1), animate=False)
        turns = self._turns()
        target_y = scroll.scroll_y + (0 if direction < 0 else scroll.size.height // 2)
        nearest = min(
            turns,
            key=lambda turn: abs(turn.region.y + scroll.scroll_y - scroll.region.y - target_y),
            default=None,
        )
        if nearest is not None:
            self.focused = nearest.position
            self._apply_focus_class(scroll_to=False)

    def action_top_tap(self) -> None:
        now = time.monotonic()
        if now - self._last_g < 0.5:
            self.focus_row(0)
        self._last_g = now

    def action_last(self) -> None:
        self.focus_row(len(self.visible_rows) - 1)

    def action_section(self, step: int) -> None:
        """[ and ]: the previous or next supervisor event, where one session gives way to the
        next."""
        positions = range(self.focused + step, -1 if step < 0 else len(self.visible_rows), step)
        target = next(
            (position for position in positions if self.visible_rows[position].kind == "arx"),
            None,
        )
        if target is not None:
            self.focus_row(target)

    def _focused_override(self) -> str | None:
        if not 0 <= self.focused < len(self.visible_rows):
            return None
        return self.folds.get(self.visible_rows[self.focused].row_id)

    def action_unfold(self) -> None:
        """Enter: step the focused row to its next fold mode, keeping its header where it is
        on screen."""
        turns = self._turns()
        turn = next((turn for turn in turns if turn.position == self.focused), None)
        if turn is None or turn.row.kind not in FOLDABLE_KINDS:
            return

        current = self.mode_of(turn.row, turn.mode)
        clipped = turn.block is not None and turn.block.clipped
        chosen = self.next_mode(current, clipped)
        if self.unfold_all:
            # Leaving "everything whole" for one entry keeps every other entry whole.
            self.unfold_all = False
            for row in self.visible_rows:
                if row.kind in FOLDABLE_KINDS:
                    self.folds[row.row_id] = FULL
            for other in turns:
                if other is not turn:
                    other.refresh_text()
        self.folds[turn.row.row_id] = chosen

        gap_before = not turn.has_class("-dense")
        turn.refresh_text()
        following = next((other for other in turns if other.position == self.focused + 1), None)
        if following is not None:
            following.update_dense()
        self._apply_focus_class(scroll_to=False)

        # The only thing above the header that can change is the turn's own gap row, so
        # scrolling by exactly that keeps the header still.
        shift = int(not turn.has_class("-dense")) - int(gap_before)
        if shift:
            scroll = self.query_one("#events", EventScroll)
            target = scroll.scroll_y + shift
            scroll.scroll_to(y=target, animate=False, immediate=True)
            self.call_after_refresh(partial(scroll.scroll_to, y=target, animate=False))

    def action_unfold_all(self) -> None:
        """E: show every entry whole; again, back to the defaults."""
        self.unfold_all = not self.unfold_all
        self.folds.clear()
        for turn in self._turns():
            turn.refresh_text()
        self._apply_focus_class(scroll_to=False)

    def action_leave(self) -> None:
        app_of(self).focus_rail()

    def action_family(self, name: str) -> None:
        self.families[name] = not self.families[name]
        self.apply_filters(anchor="focus")

    def action_search(self) -> None:
        self.query_one("#tx-search-box", PromptBox).display = True
        self.query_one("#tx-search", Input).focus()

    @on(Input.Submitted, "#tx-search")
    def _search_submitted(self, event: Input.Submitted) -> None:
        self.terms = event.value.lower().split()
        self.apply_filters(anchor="focus")
        self.focus_primary()
        if not self.terms:
            self.query_one("#tx-search-box", PromptBox).display = False

    def action_escape(self) -> None:
        """Esc clears an active search first; with no search it goes back like everywhere."""
        field = self.query_one("#tx-search", Input)
        frame = self.query_one("#tx-search-box", PromptBox)
        if field.has_focus or self.terms or frame.display:
            field.value = ""
            frame.display = False
            self.terms = []
            self.apply_filters(anchor="focus")
            self.focus_primary()
            return
        app_of(self).action_go_back()

    def action_next_hit(self) -> None:
        self.focus_row(self.focused + 1)

    def action_previous_hit(self) -> None:
        self.focus_row(self.focused - 1)

    def action_prompt(self) -> None:
        if self.run is not None:
            app_of(self).show_prompt(self.run.run)

    def action_scores(self) -> None:
        if self.run is not None:
            app_of(self).show_scores_overlay(self.run.run)

    def action_follow(self) -> None:
        if self.run is None or not self.run.is_live:
            self.app.notify("the run is not live", timeout=3)
            return
        self.follow = not self.follow
        self._reschedule()
        self.render_status()


def prompt_row(prompt: RunPrompt) -> Row:
    """The prompt as the document's first row, in the message family."""
    data = {"text": prompt.text, "source": prompt.source}
    return Row("task_prompt", Event(PROMPT_ROW_ID, -1, "prompt", data))
