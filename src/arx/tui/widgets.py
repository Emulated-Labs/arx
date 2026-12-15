"""Shared widgets and markup helpers: the nav rail, the vim-aware table, and the chrome.

Navigation is one grammar everywhere: j/k and the arrows move, h or left leaves a pane for the
rail, l, right or Enter goes deeper, Esc goes back. The rail mirrors it: j/k move between
entries, l or Enter opens the entry and hands focus to the page.

Colours are only ever theme tokens (docs/tui-style.md), and glyphs only ever come from
arx.tui.glyphs, so every page draws hints, separators, section heads and state words the same way.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, cast

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import DataTable, Input, Static

from arx.tui.glyphs import (
    BULLET,
    ELLIPSIS,
    FULL_BLOCK,
    HAIRLINE,
    LIGHT_SHADE,
    OPEN,
    PROMPT,
    SEPARATOR,
    SPINNER,
)

if TYPE_CHECKING:
    from arx.tui.app import ArxApp

# The colour of every state word arx, EC2 and the judge use.
STATUS_STYLE = {
    # runs
    "starting": "$accent-running",
    "running": "$accent-running",
    "waiting": "$warning",
    "paused": "$warning",
    "finished": "$accent-success",
    "stopped": "$gray-dim",
    "ended": "$gray-dim",
    "unknown": "$gray-dim",
    "box stopped": "$gray-dim",
    "box stopping": "$warning",
    "box pending": "$warning",
    # boxes
    "pending": "$warning",
    "stopping": "$warning",
    # submissions
    "scored": "$accent-success",
    "grading": "$accent-running",
    "queued": "$gray-dim",
    "cancelled": "$gray-dim",
    "failed": "$accent-error",
    "invalid": "$accent-error",
}

# A box in this state is healthy; the same word in a run's column means the agent is working.
BOX_STYLE = {"running": "$accent-success", "stopped": "$gray-dim"}

DOUBLE_TAP_SECONDS = 0.5
KEY_NAMES = {"esc": "Esc", "ctrl+t": "Ctrl+t"}


def escape(text: str) -> str:
    """Escape text for Textual markup by escaping every `[`.

    Textual's markup grammar is wider than `textual.markup.escape` protects against (a line
    like `[(k=idx) for ...]` raises), and a `\\[` always renders as `[`, so escaping every
    bracket is the safe rule.
    """
    return text.replace("[", "\\[")


def app_of(widget: Widget) -> ArxApp:
    """One typed cast, so every widget reaches the app's services with their real types."""
    return cast("ArxApp", widget.app)


def styled_status(status: str, styles: dict[str, str] | None = None) -> str:
    """A state word as markup in the colour of what it means; `styles` overrides the shared
    table where the same word means something else (BOX_STYLE)."""
    colour = (styles or {}).get(status) or STATUS_STYLE.get(status, "$gray")
    return f"[{colour}]{escape(status or '-')}[/]"


def theme_style(widget: Widget, token: str) -> str:
    """The resolved colour of a theme token such as `accent-success` or `gray`.

    DataTable cells are Rich renderables and cannot resolve `$token` markup, so table code asks
    for the concrete colour of the active theme and styles a Text with it.
    """
    variables = getattr(widget.app, "theme_variables", {})
    return str(variables.get(token, ""))


def status_text(
    widget: Widget,
    status: str,
    prefix: str = "",
    styles: dict[str, str] | None = None,
) -> Text:
    """A state word as a table cell, coloured by what it means. A prefix is a state glyph in
    `accent-running` (a live run)."""
    colour = (styles or {}).get(status) or STATUS_STYLE.get(status, "$gray")
    token = colour.lstrip("$")
    text = Text()
    if prefix:
        text.append(prefix, style=theme_style(widget, "accent-running"))
    text.append(status or "-", style=theme_style(widget, token))
    return text


def muted(widget: Widget, value: str, token: str = "gray") -> Text:
    """A table cell in a grey from the ladder, for values that should read after the rest."""
    return Text(value, style=theme_style(widget, token))


def chip(text: str, active: bool) -> str:
    """A pill: the active one bold `text-primary` on `bg-light`, an inactive one plain `gray`."""
    if active:
        return f"[b $text-primary on $bg-light] {escape(text)} [/]"
    return f"[$gray] {escape(text)} [/]"


def separator(token: str = "faint") -> str:
    """The segment separator: `faint` between header chips, `gray-dim` in status lines."""
    return f" [${token}]{SEPARATOR}[/] "


def status_line(parts: list[str]) -> str:
    """Status-strip segments, the empty ones left out."""
    return separator("gray-dim").join(part for part in parts if part)


def stat_line(pairs: list[tuple[str, str]]) -> str:
    """`Label: value | Label: value`, the label `gray`, the value `text-primary`; pairs with no
    value are left out."""
    parts = [
        f"[$gray]{escape(label)}:[/] [$text-primary]{escape(value)}[/]"
        for label, value in pairs
        if value
    ]
    return status_line(parts)


def loading(what: str) -> str:
    """A loading line: a spinner frame in `accent-running`, the words in `gray`."""
    return f"[$accent-running]{SPINNER}[/] [$gray]{escape(what)}{ELLIPSIS}[/]"


def failure(message: str) -> str:
    """An error line: a red bullet and red text."""
    return f"[$accent-error]{BULLET} {escape(message)}[/]"


def badge(word: str, colour: str) -> str:
    """An inverted chip for an emphatic state: canvas-coloured text on the state's colour."""
    return f"[b $bg-base on {colour}] {escape(word)} [/]"


def budget_bar(used: float, budget: float, width: int = 32) -> str:
    """How much of a run's budget is spent: solid cells for the used part in
    `accent-running`, shaded cells for the rest in `faint`."""
    share = min(max(used / budget, 0.0), 1.0) if budget else 0.0
    filled = round(share * width)
    colour = "$accent-success" if share >= 1.0 else "$accent-running"
    return (
        f"[{colour}]{FULL_BLOCK * filled}[/]"
        f"[$faint]{LIGHT_SHADE * (width - filled)}[/]"
        f" [$text-secondary]{round(share * 100)}%[/]"
    )


def add_columns(table: DataTable[Any], columns: tuple[str, ...], widths: dict[str, int]) -> None:
    """Add columns, fixing the width of those named in `widths`. A column that is empty in the
    first rows it sees (a score that arrives later) otherwise renders at its header's width."""
    for name in columns:
        if name in widths:
            table.add_column(name, width=widths[name])
        else:
            table.add_column(name)


def sync_rows(
    table: DataTable[Any],
    rows: list[tuple[str, tuple[Any, ...]]],
    follow: bool = True,
    cursor_key: str | None = None,
) -> bool:
    """Make the table list `rows` (each a key and its cells, in order) by changing only what
    differs, and say whether anything did. Rows that went are removed, changed cells are
    updated in place, and from the first row out of place on, the rows are taken out and added
    back in order. The table is never cleared (clearing scrolls it to the top and puts the
    cursor on the first row), so a refresh keeps the reader's scroll and the cursor on the same
    row, and a refresh that brings nothing new does nothing at all.

    `follow` false keeps the cursor at its place in the table instead of on its row, for a
    reorder the reader asked for. `cursor_key` names the row to keep the cursor on when the
    table was just rebuilt and no longer knows. A key that repeats (two EC2 boxes can carry the
    same name) is told apart as `key#2`, `key#3`, since a table refuses a key it already has."""
    previous = cursor_key or highlighted_row_key(table)
    rows = unique_keys(rows)
    wanted = {key for key, _ in rows}
    changed = False
    for row in list(table.ordered_rows):
        if row.key.value not in wanted:
            table.remove_row(row.key)
            changed = True

    # The rows already in order stay; the rest go and come back in order.
    current = [row.key.value for row in table.ordered_rows]
    order = [key for key, _ in rows]
    kept = 0
    while kept < min(len(current), len(order)) and current[kept] == order[kept]:
        kept += 1
    for key in current[kept:]:
        table.remove_row(key)
        changed = True

    columns = list(table.columns)
    for index, (key, cells) in enumerate(rows):
        if index >= kept:
            table.add_row(*cells, key=key)
            changed = True
            continue
        for column, old, new in zip(columns, table.get_row(key), cells, strict=True):
            if old != new:
                table.update_cell(key, column, new, update_width=True)
                changed = True

    if follow and previous is not None and previous in wanted:
        index = table.get_row_index(previous)
        if index != table.cursor_row:
            table.move_cursor(row=index)
    return changed


def unique_keys(rows: list[tuple[str, tuple[Any, ...]]]) -> list[tuple[str, tuple[Any, ...]]]:
    seen: dict[str, int] = {}
    result = []
    for key, cells in rows:
        seen[key] = seen.get(key, 0) + 1
        unique = key if seen[key] == 1 else f"{key}#{seen[key]}"
        result.append((unique, cells))
    return result


def highlighted_row_key(table: DataTable[Any]) -> str | None:
    """The key of the row under the cursor, or None when the table is empty."""
    if not table.row_count or table.cursor_row is None:
        return None
    row = table.ordered_rows[min(table.cursor_row, table.row_count - 1)]
    return row.key.value


def key_hint(pairs: list[tuple[str, str]]) -> str:
    """Footer hints, `KEY:label`: the key bold `text-secondary`, the colon and label `gray`,
    the hints joined by a dim `gray` bar."""
    hints = [
        f"[b $text-secondary]{escape(KEY_NAMES.get(key, key))}[/][$gray]:{escape(label)}[/]"
        for key, label in pairs
    ]
    return f"[$gray dim]  {SEPARATOR}  [/]".join(hints)


def modal_hint(pairs: list[tuple[str, str]]) -> str:
    """A modal's footer: `Key label` pairs, the key bold `text-secondary`, the label `gray`,
    joined by an ASCII pipe in `gray-dim`."""
    hints = [
        f"[b $text-secondary]{escape(KEY_NAMES.get(key, key))}[/] [$gray]{escape(label)}[/]"
        for key, label in pairs
    ]
    return "[$gray-dim]  |  [/]".join(hints)


def section_head(label: str, count: str = "", width: int = 240) -> str:
    """A section header, an open triangle and the label in bold `gray`, the count in
    `gray-dim`, then a hairline in `selection-border` that the widget clips at its edge."""
    tail = f" [$gray-dim]{escape(count)}[/]" if count else ""
    rule = HAIRLINE * width
    return f"[b $gray]{OPEN} {escape(label)}[/]{tail} [$selection-border]{rule}[/]"


class PromptBox(Horizontal):
    """An input in a rounded frame that brightens on focus, with a prompt arrow that lights up
    with it. The input inside keeps its id and all its behaviour."""

    def __init__(self, field: Input, **kwargs: Any) -> None:
        super().__init__(classes="prompt-box", **kwargs)
        self.field = field

    def compose(self) -> ComposeResult:
        yield Static(f"{PROMPT} ", classes="prompt-arrow")
        yield self.field


class RailItem(Horizontal, can_focus=True):
    """One entry in the nav rail: j/k or arrows move, l, right or Enter open, h or Esc go back.
    Its key sits right-aligned; the current entry carries a bar on its left and a band."""

    BINDINGS = [
        Binding("up,k", "nav(-1)", "up", show=False),
        Binding("down,j", "nav(1)", "down", show=False),
        Binding("enter,right,l,space", "activate", "open", show=False),
        Binding("escape,left,h", "leave", "content", show=False),
    ]

    def __init__(self, mode: str, label: str, key: str = "") -> None:
        super().__init__(classes="rail-item", id=f"rail-{mode}")
        self.mode = mode
        self.label = label
        self.key = key

    def compose(self) -> ComposeResult:
        yield Static(escape(self.label), classes="rail-label")
        yield Static(escape(self.key), classes="rail-key")

    def action_nav(self, delta: int) -> None:
        items = list(self.screen.query(RailItem))
        if self not in items:
            return
        position = max(0, min(len(items) - 1, items.index(self) + delta))
        items[position].focus()

    def action_activate(self) -> None:
        app_of(self).rail_activate(self.mode)

    def action_leave(self) -> None:
        app_of(self).focus_content()

    def on_click(self) -> None:
        self.focus()
        app_of(self).rail_activate(self.mode)


class NavRail(Vertical):
    """The left rail: the pages on top, the key help and the theme pinned to the bottom."""

    BROWSE = (("runs", "Runs", "1"), ("transcript", "Transcript", "2"), ("tail", "Tail", "3"))

    def compose(self) -> ComposeResult:
        yield Static(section_head("Browse"), classes="section-head")
        for mode, label, key in self.BROWSE:
            yield RailItem(mode, label, key)
        with Vertical(classes="rail-pinned"):
            yield RailItem("help", "Keys", "?")
            yield RailItem("theme", "Night / day", "Ctrl+t")

    def set_active(self, mode: str) -> None:
        for item in self.query(RailItem):
            item.set_class(item.mode == mode, "-active")


class VimTable(DataTable[Any]):
    """A row table with the vim grammar: j/k move, gg and G jump, ctrl+d/u page, h leaves for
    the rail, l or Enter selects the row (posting RowSelected, as a click does)."""

    BINDINGS = [
        Binding("j", "cursor_down", "down", show=False),
        Binding("k", "cursor_up", "up", show=False),
        Binding("h,left", "leave", "rail", show=False),
        Binding("l,right", "select_cursor", "open", show=False),
        Binding("g", "top_tap", "top", show=False),
        Binding("G", "bottom", "bottom", show=False),
        Binding("ctrl+d", "page_down", "page down", show=False),
        Binding("ctrl+u", "page_up", "page up", show=False),
    ]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(cursor_type="row", **kwargs)
        self._last_g = 0.0

    def action_leave(self) -> None:
        app_of(self).focus_rail()

    def action_top_tap(self) -> None:
        now = time.monotonic()
        if now - self._last_g < DOUBLE_TAP_SECONDS and self.row_count:
            self.move_cursor(row=0)
        self._last_g = now

    def action_bottom(self) -> None:
        if self.row_count:
            self.move_cursor(row=self.row_count - 1)
