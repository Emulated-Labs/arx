"""The transcript's renderables: markdown, output panels, diffs, code and section breaks.

A transcript body mixes text with bands that must run the full width of the content column
(the output panel, the code band, diff rows, the rule of a section break), and only a Rich
renderable learns that width at render time, so bodies are built here as Rich objects from
resolved theme colours (`Colors`). The transcript rebuilds its turns when the theme changes.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from pygments.lexers import get_lexer_by_name
from pygments.lexers.shell import BashLexer
from pygments.token import Keyword, Name, _TokenType
from pygments.token import Text as TextToken
from pygments.util import ClassNotFound
from rich.console import Console, ConsoleOptions, RenderableType, RenderResult
from rich.style import Style
from rich.syntax import PygmentsSyntaxTheme, Syntax
from rich.text import Span, Text

from arx.tui.glyphs import (
    BOTTOM_LEFT,
    BOTTOM_RIGHT,
    CROSSING,
    ELLIPSIS,
    HAIRLINE,
    LIST_BULLET,
    SEPARATOR,
    TEE_DOWN,
    TEE_LEFT,
    TEE_RIGHT,
    TEE_UP,
    TOP_LEFT,
    TOP_RIGHT,
)
from arx.tui.syntax import code_style
from arx.tui.theme import blend_over

TAB_WIDTH = 4
DIFF_CONTEXT = 3

# The text colours a faded (thinking) body steps toward the canvas; backgrounds stay put.
FADED_TOKENS = (
    "md-text",
    "md-code",
    "md-muted",
    "md-heading-h1",
    "md-heading-h2",
    "md-heading-h3",
    "md-heading-h4",
    "link-fg",
    "text-primary",
    "text-secondary",
    "gray",
    "gray-dim",
    "gray-bright",
    "accent-success",
)


class Colors:
    """Resolved theme colours by token name (`md-text`, `bg-dark`), for one theme."""

    def __init__(self, variables: Mapping[str, str], dark: bool) -> None:
        self.variables = dict(variables)
        self.dark = dark

    def __getitem__(self, token: str) -> str:
        return self.variables.get(token, "")

    def faded(self, opacity: float) -> Colors:
        """The same colours with the text roles blended toward the canvas: thinking reads as
        a quieter voice than the answer it leads to, without italics."""
        base = self["bg-base"]
        variables = dict(self.variables)
        for token in FADED_TOKENS:
            if variables.get(token, "").startswith("#") and base.startswith("#"):
                variables[token] = blend_over(variables[token], opacity, base)
        return Colors(variables, self.dark)


@dataclass
class BandRow:
    """One logical row of a band: a gutter, the content, and the content's background."""

    gutter: Text
    content: Text
    background: str = ""


@dataclass
class Band:
    """Rows painted across the full width of the content column.

    The gutter is drawn as given; the content wraps to the width left beside it, its
    continuation rows hang under the content rather than the gutter, and its background runs
    to the right edge. Output panels, code blocks and diffs are all bands.
    """

    rows: list[BandRow] = field(default_factory=list)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        width = options.max_width
        for row in self.rows:
            gutter_width = row.gutter.cell_len
            available = max(width - gutter_width, 1)
            band = f"on {row.background}" if row.background else ""
            content = row.content.copy()
            content.expand_tabs(TAB_WIDTH)
            lines = content.wrap(console, available, overflow="fold") if content.plain else None
            for index, line in enumerate(lines or [Text("")]):
                prefix = (
                    row.gutter if index == 0 else Text(" " * gutter_width, style=row.gutter.style)
                )
                if band:
                    line.stylize(band)
                    line.append(" " * max(available - line.cell_len, 0), style=band)

                # A fresh Text, so neither part's base style leaks over the other.
                painted = Text(no_wrap=True, overflow="crop")
                painted.append_text(prefix)
                painted.append_text(line)
                yield painted


class SectionBreak:
    """A labelled rule across the whole column: the label, a hairline, then a right-hand note.
    The supervisor's events draw as these, so a transcript reads as sessions between breaks."""

    def __init__(self, label: Text, note: Text, rule_colour: str) -> None:
        self.label = label
        self.note = note
        self.rule_colour = rule_colour

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        rule_width = options.max_width - self.label.cell_len - self.note.cell_len - 2
        line = Text(no_wrap=True, overflow="crop")
        line.append_text(self.label)
        line.append(" " + HAIRLINE * max(rule_width, 1) + " ", style=self.rule_colour)
        line.append_text(self.note)
        yield line


def highlight_terms(text: Text, terms: Iterable[str]) -> Text:
    """Search terms reversed and bold, the way a list pane marks its matches."""
    for term in terms:
        if term:
            text.highlight_words([term], style="bold reverse", case_sensitive=False)
    return text


# -- code ------------------------------------------------------------------------------------


def guess_lexer(path: str, code: str) -> str:
    """A Pygments lexer name for a file, or empty when plain text is the honest choice."""
    try:
        name = Syntax.guess_lexer(path or "file.txt", code=code)
    except Exception:  # noqa: BLE001  guessing is best effort
        return ""
    return "" if name in ("default", "text") else name


# Where a new simple command starts in a shell line, so the next word is a command name.
_COMMAND_BREAKS = ("|", "||", "&&", ";", "(", "$(", "`", "{", "\n")
_SHELL_KEYWORDS = frozenset({"if", "then", "else", "elif", "do", "while", "until", "time", "!"})


class ShellLexer(BashLexer):
    """Pygments' bash lexer with two more tags: the command word of each simple command as a
    function name and each `-x`/`--flag` as an argument, so a command line reads as the
    command (blue) and its options (amber) instead of all grey."""

    name = "ArxShell"

    def get_tokens_unprocessed(self, text: str) -> Iterator[tuple[int, _TokenType, str]]:  # type: ignore[override]
        expect_command = True
        assigning = False  # inside a `NAME=value` prefix, which keeps the command position open
        for index, token, value in super().get_tokens_unprocessed(text):
            stripped = value.strip()
            if not stripped:
                assigning = False
                if "\n" in value:
                    expect_command = True
                yield index, token, value
                continue
            if assigning:
                yield index, token, value
                continue
            if stripped in _COMMAND_BREAKS or (token in Keyword and stripped in _SHELL_KEYWORDS):
                expect_command = True
                yield index, token, value
                continue
            if expect_command and token in Name.Variable:
                assigning = True
                yield index, token, value
                continue
            if expect_command and (token in TextToken or token in Name.Builtin or token is Name):
                expect_command = False
                yield index, Name.Function, value
                continue
            expect_command = False
            if token in TextToken and stripped.startswith("-") and len(stripped) > 1:
                yield index, Name.Variable.Magic, value
                continue
            yield index, token, value


def without_background(style: Style) -> Style:
    """A token style with its colour and weight but no background."""
    return Style(
        color=style.color,
        bold=style.bold,
        italic=style.italic,
        underline=style.underline,
    )


def highlight(code: str, lexer: str, colors: Colors) -> list[Text]:
    """Code as one Text per line in the theme's code colours and no background of its own, so
    only the document's bands show. Without a lexer, plain `md-text`."""
    if not lexer:
        return [Text(line, style=colors["md-text"]) for line in code.split("\n")]
    theme = PygmentsSyntaxTheme(code_style(colors.dark))
    grammar: str | BashLexer = ShellLexer() if lexer in ("bash", "sh", "shell") else lexer
    syntax = Syntax(code, grammar, theme=theme, background_color="default")
    text = syntax.highlight(code)
    text.style = without_background(Style.parse(str(text.style)))
    text.spans = [
        Span(span.start, span.end, without_background(Style.parse(str(span.style))))
        for span in text.spans
    ]
    text.rstrip()
    return list(text.split("\n", allow_blank=True))


def code_band(code: str, lexer: str, colors: Colors) -> Band:
    """A fenced code block: highlighted lines on an `md-code-bg` band across the whole column,
    empty lines included, with no side padding and no language label."""
    lines = highlight(code.rstrip("\n"), lexer, colors)
    return Band([BandRow(Text(""), line, colors["md-code-bg"]) for line in lines])


def numbered_panel(
    lines: list[Text],
    first_number: int,
    colors: Colors,
    folds: dict[int, int] | None = None,
) -> Band:
    """A file's lines on the `bg-dark` panel behind a right-aligned line-number gutter in
    `gray-dim`. `folds` maps a row position to how many lines are hidden there."""
    folds = folds or {}
    last = first_number + len(lines) + sum(folds.values())
    width = len(str(last))
    panel = colors["bg-dark"]
    rows: list[BandRow] = []
    number = first_number
    for position, line in enumerate(lines):
        if position in folds:
            rows.append(fold_row(folds[position], colors, panel))
            number += folds[position]
        gutter = Text(f"{number:>{width}}  ", style=f"{colors['gray-dim']} on {panel}")
        rows.append(BandRow(gutter, line, panel))
        number += 1
    return Band(rows)


def fold_row(hidden: int, colors: Colors, background: str = "") -> BandRow:
    """The marker where a long output folds: `+N lines` after an ellipsis, in `gray`."""
    marker = Text(f"{ELLIPSIS} +{hidden} lines", style=colors["gray"])
    return BandRow(Text(""), marker, background)


def output_panel(rows: list[BandRow], colors: Colors) -> Band:
    """Tool output on the `bg-dark` panel across the full content width."""
    for row in rows:
        row.background = row.background or colors["bg-dark"]
    return Band(rows)


# -- diffs -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class DiffHunk:
    """A hunk with real file line numbers (from a structured patch) or without any."""

    old_start: int | None
    new_start: int | None
    lines: tuple[str, ...]  # each starts with " ", "-" or "+"


def hunks_from_patch(patch: Any) -> list[DiffHunk]:
    """Claude Code's `structuredPatch`: hunks with the file's own line numbers."""
    hunks: list[DiffHunk] = []
    if not isinstance(patch, list):
        return hunks
    for item in patch:
        if not isinstance(item, dict) or not isinstance(item.get("lines"), list):
            continue
        lines = tuple(str(line) for line in item["lines"] if isinstance(line, str))
        old_start = item.get("oldStart")
        new_start = item.get("newStart")
        hunk = DiffHunk(
            old_start if isinstance(old_start, int) else None,
            new_start if isinstance(new_start, int) else None,
            lines,
        )
        hunks.append(hunk)
    return hunks


def hunks_from_strings(old: str, new: str) -> list[DiffHunk]:
    """A diff of an edit's own old and new strings with three lines of context and no line
    numbers, since the strings alone do not say where in the file they sit."""
    old_lines = old.split("\n")
    new_lines = new.split("\n")
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    hunks: list[DiffHunk] = []
    for group in matcher.get_grouped_opcodes(DIFF_CONTEXT):
        lines: list[str] = []
        for tag, old_from, old_to, new_from, new_to in group:
            if tag == "equal":
                lines += [" " + line for line in old_lines[old_from:old_to]]
            if tag in ("replace", "delete"):
                lines += ["-" + line for line in old_lines[old_from:old_to]]
            if tag in ("replace", "insert"):
                lines += ["+" + line for line in new_lines[new_from:new_to]]
        hunks.append(DiffHunk(None, None, tuple(lines)))
    return hunks


def diff_band(hunks: list[DiffHunk], lexer: str, colors: Colors) -> Band:
    """A diff with no +/- markers: a deleted row shows its old line number in
    `diff-delete-fg` over a `diff-delete-bg` band, an inserted row its new number in
    `diff-insert-fg` over `diff-insert-bg`, the band starting at the code; context rows have
    no band. Hunks are parted by an ellipsis and how many lines they skip."""
    numbered = any(hunk.old_start is not None for hunk in hunks)
    width = 0
    if numbered:
        ends = [max(hunk.old_start or 0, hunk.new_start or 0) + len(hunk.lines) for hunk in hunks]
        width = len(str(max(ends, default=1)))

    rows: list[BandRow] = []
    previous_end: int | None = None
    for position, hunk in enumerate(hunks):
        if position:
            gap = None
            if hunk.old_start is not None and previous_end is not None:
                gap = hunk.old_start - previous_end
            label = ELLIPSIS
            if gap == 1:
                label = f"{ELLIPSIS} 1 unchanged line"
            elif gap and gap > 1:
                label = f"{ELLIPSIS} {gap} unchanged lines"
            rows.append(BandRow(Text("  "), Text(label, style=colors["gray"])))

        code = "\n".join(line[1:] for line in hunk.lines)
        highlighted = highlight(code, lexer, colors) if hunk.lines else []
        old_number = hunk.old_start or 0
        new_number = hunk.new_start or 0
        for raw, text in zip(hunk.lines, highlighted, strict=False):
            mark = raw[:1]
            if mark == "-":
                number, colour, band = (
                    old_number,
                    colors["diff-delete-fg"],
                    colors["diff-delete-bg"],
                )
                old_number += 1
            elif mark == "+":
                number, colour, band = (
                    new_number,
                    colors["diff-insert-fg"],
                    colors["diff-insert-bg"],
                )
                new_number += 1
            else:
                number, colour, band = new_number, colors["diff-gutter-fg"], ""
                old_number += 1
                new_number += 1
                if not lexer:
                    text.stylize(colors["diff-equal-fg"])
            gutter = Text(f"  {number:>{width}}  " if numbered else "  ", style=colour)
            rows.append(BandRow(gutter, text, band))
        previous_end = old_number if hunk.old_start is not None else None
    return Band(rows)


# -- markdown --------------------------------------------------------------------------------

_FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})\s*([\w+#.-]*)")
_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_RULE = re.compile(r"^\s{0,3}([-*_])(?:\s*\1){2,}\s*$")
_LIST = re.compile(r"^(\s*)([-*]|\d{1,9}[.)])(\s+)(.*)$")
_QUOTE = re.compile(r"^(\s*)(>[>\s]*)(.*)$")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
_TASK = re.compile(r"^\[( |x|X)\]\s")
_INLINE = re.compile(
    r"(?P<code>`+)(?P<code_body>.+?)(?P=code)"
    r"|\*\*(?P<bold>.+?)\*\*"
    r"|__(?P<bold2>.+?)__"
    r"|~~(?P<strike>.+?)~~"
    r"|(?<![\w*])\*(?!\s)(?P<italic>.+?)(?<!\s)\*(?![\w*])"
    r"|(?<![\w_])_(?!\s)(?P<italic2>.+?)(?<!\s)_(?![\w_])"
    r"|!?\[(?P<link_text>[^\]]+)\]\((?P<link_url>[^)\s]+)\)"
)
_HEADING_TOKENS = ("md-heading-h1", "md-heading-h2", "md-heading-h3", "md-heading-h4")


def inline(source: str, colors: Colors, base: str = "") -> Text:
    """Inline markdown with its syntax characters removed rather than shown: code in bold
    `md-code`, strong bold, emphasis italic, links as `text (url)` with the text underlined."""
    base = base or colors["md-text"]
    text = Text(style=base)
    position = 0
    for match in _INLINE.finditer(source):
        if match.start() > position:
            text.append(source[position : match.start()])
        groups = match.groupdict()
        if groups["code"]:
            text.append(groups["code_body"], style=f"bold {colors['md-code']}")
        elif groups["bold"] or groups["bold2"]:
            text.append_text(inline(groups["bold"] or groups["bold2"], colors, f"bold {base}"))
        elif groups["strike"]:
            text.append_text(inline(groups["strike"], colors, f"strike {base}"))
        elif groups["italic"] or groups["italic2"]:
            body = groups["italic"] or groups["italic2"]
            text.append_text(inline(body, colors, f"italic {base}"))
        elif groups["link_text"]:
            text.append(groups["link_text"], style=f"underline {colors['link-fg']}")
            text.append(f" ({groups['link_url']})", style=colors["md-muted"])
        position = match.end()
    if position < len(source):
        text.append(source[position:])
    return text


def _heading(level: int, body: str, colors: Colors) -> Text:
    """A heading in its level's colour, bold down to level 5, with no marker or rule."""
    token = _HEADING_TOKENS[min(level, len(_HEADING_TOKENS)) - 1]
    colour = colors[token] if level <= 4 else colors["gray"] if level == 5 else colors["gray-dim"]
    weight = "" if level == 6 else "bold "
    return inline(body, colors, f"{weight}{colour}")


def _list_item(match: re.Match[str], colors: Colors) -> Text:
    """`-` and `*` become a bullet, numbers stay as written, the marker `md-muted`; task boxes
    stay literal, a checked one green."""
    indent, marker, space, body = match.groups()
    glyph = LIST_BULLET if marker in "-*" else marker
    text = Text(indent)
    text.append(glyph + space, style=colors["md-muted"])
    task = _TASK.match(body)
    if task:
        checked = task.group(1) != " "
        style = colors["accent-success"] if checked else f"dim {colors['md-text']}"
        text.append(body[:3], style=style)
        body = body[3:]
    text.append_text(inline(body, colors))
    return text


def _table(lines: list[str], colors: Colors) -> list[Text]:
    """A markdown table in a light box: borders dim `md-muted`, the header bold, one space of
    padding, and a divider between body rows."""

    def cells(line: str) -> list[str]:
        stripped = line.strip().strip("|")
        return [cell.strip() for cell in stripped.split("|")]

    def alignment(cell: str) -> str:
        if cell.startswith(":") and cell.endswith(":"):
            return "center"
        return "right" if cell.endswith(":") else "left"

    header = cells(lines[0])
    alignments = [alignment(cell) for cell in cells(lines[1])]
    body = [cells(line) for line in lines[2:]]
    columns = len(header)
    rendered = [
        [inline(cell, colors, f"bold {colors['md-text']}") for cell in header],
        *[[inline(cell, colors) for cell in row[:columns]] for row in body],
    ]
    for row in rendered:
        row += [Text("")] * (columns - len(row))
    widths = [max(row[column].cell_len for row in rendered) for column in range(columns)]
    border = f"dim {colors['md-muted']}"

    def rule(left: str, middle: str, right: str) -> Text:
        segments = middle.join(HAIRLINE * (width + 2) for width in widths)
        return Text(left + segments + right, style=border)

    def table_line(row: list[Text]) -> Text:
        line = Text(SEPARATOR, style=border)
        padded_alignments = alignments + ["left"] * columns
        for cell, width, align in zip(row, widths, padded_alignments, strict=False):
            pad = width - cell.cell_len
            left = pad // 2 if align == "center" else pad if align == "right" else 0
            line.append(" " + " " * left)
            line.append_text(cell)
            line.append(" " * (pad - left) + " ")
            line.append(SEPARATOR, style=border)
        return line

    result = [rule(TOP_LEFT, TEE_DOWN, TOP_RIGHT), table_line(rendered[0])]
    result.append(rule(TEE_RIGHT, CROSSING, TEE_LEFT))
    for index, row in enumerate(rendered[1:]):
        if index:
            result.append(rule(TEE_RIGHT, CROSSING, TEE_LEFT))
        result.append(table_line(row))
    result.append(rule(BOTTOM_LEFT, TEE_UP, BOTTOM_RIGHT))
    return result


def _block_start(line: str) -> bool:
    """Whether a line opens a block of its own, so the next line does not join its paragraph."""
    return bool(
        not line.strip()
        or _FENCE.match(line)
        or _HEADING.match(line)
        or _RULE.match(line)
        or _LIST.match(line)
        or _QUOTE.match(line)
        or line.lstrip().startswith("|")
    )


def _known_lexer(name: str) -> bool:
    try:
        get_lexer_by_name(name)
    except ClassNotFound:
        return False
    return True


def markdown(source: str, colors: Colors, terms: Iterable[str] = ()) -> list[RenderableType]:
    """Markdown drawn for a terminal: the syntax characters removed, blank lines kept one for
    one, a paragraph's soft line breaks joined into spaces, and one blank line added before a
    fenced block that follows text. Plain lines gather into one Text; code blocks and quotes
    become bands so they fill the column or hang correctly."""
    terms = [term for term in terms if term]
    parts: list[RenderableType] = []
    buffer: list[Text] = []
    paragraph_open = False

    def flush() -> None:
        if buffer:
            joined = Text("\n").join(buffer)
            parts.append(highlight_terms(joined, terms))
            buffer.clear()

    lines = source.replace("\r\n", "\n").split("\n")
    index = 0
    while index < len(lines):
        line = lines[index]
        fence = _FENCE.match(line)
        if fence:
            marker, language = fence.group(2), fence.group(3)
            body: list[str] = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith(marker):
                body.append(lines[index][len(fence.group(1)) :])
                index += 1
            index += 1
            if buffer and buffer[-1].plain.strip():
                buffer.append(Text(""))
            flush()
            lexer = language if language and _known_lexer(language) else ""
            parts.append(code_band("\n".join(body), lexer, colors))
            paragraph_open = False
            continue

        starts_table = (
            line.lstrip().startswith("|")
            and index + 1 < len(lines)
            and _TABLE_SEPARATOR.match(lines[index + 1])
        )
        if starts_table:
            table = [line, lines[index + 1]]
            index += 2
            while index < len(lines) and lines[index].lstrip().startswith("|"):
                table.append(lines[index])
                index += 1
            buffer.extend(_table(table, colors))
            paragraph_open = False
            continue

        heading = _HEADING.match(line)
        quote = _QUOTE.match(line)
        item = _LIST.match(line)
        if not line.strip():
            buffer.append(Text(""))
            paragraph_open = False
        elif heading:
            buffer.append(_heading(len(heading.group(1)), heading.group(2), colors))
            paragraph_open = False
        elif _RULE.match(line):
            buffer.append(Text(HAIRLINE * 3, style=colors["md-muted"]))
            paragraph_open = False
        elif quote:
            flush()
            prefix = quote.group(1) + quote.group(2).replace(">", SEPARATOR)
            gutter = Text(prefix, style=f"dim {colors['md-muted']}")
            quoted = highlight_terms(inline(quote.group(3), colors), terms)
            parts.append(Band([BandRow(gutter, quoted)]))
            paragraph_open = False
        elif item:
            buffer.append(_list_item(item, colors))
            paragraph_open = False
        elif (
            paragraph_open
            and buffer
            and not line[:1].isspace()
            and not buffer[-1].plain.endswith("  ")
        ):
            buffer[-1].append(" ")
            buffer[-1].append_text(inline(line.strip(), colors))
        else:
            buffer.append(inline(line, colors))
            paragraph_open = not _block_start(line)
        index += 1

    while buffer and not buffer[-1].plain.strip():
        buffer.pop()
    flush()
    return parts
