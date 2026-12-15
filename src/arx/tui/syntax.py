"""Code colours for both themes, as Pygments styles that Rich's Syntax can use.

Each theme has one table of colours by role (comment, keyword, string, function, ...), and
`_styles` lays a table onto Pygments' token classes the same way for both. The styles'
backgrounds are never painted: code sits on the band the document gives it.
"""

from __future__ import annotations

from pygments.style import Style
from pygments.token import (
    Comment,
    Error,
    Generic,
    Keyword,
    Name,
    Number,
    Operator,
    Punctuation,
    String,
    Text,
    Token,
    _TokenType,
)


def _styles(colours: dict[str, str]) -> dict[_TokenType, str]:
    """One colour table on Pygments tokens."""
    return {
        Token: colours["foreground"],
        Text: colours["foreground"],
        Comment: f"italic {colours['comment']}",
        Comment.Preproc: colours["preprocessor"],
        Keyword: colours["keyword"],
        Keyword.Constant: colours["number"],
        Keyword.Declaration: colours["storage"],
        Keyword.Namespace: colours["import"],
        Keyword.Type: colours["class"],
        Operator: colours["operator"],
        Operator.Word: colours["keyword"],
        Punctuation: colours["punctuation"],
        Name: colours["variable"],
        Name.Builtin: colours["class"],
        Name.Builtin.Pseudo: colours["language"],
        Name.Class: colours["variable"],
        Name.Constant: colours["number"],
        Name.Decorator: colours["function"],
        Name.Exception: colours["class"],
        Name.Function: colours["function"],
        Name.Function.Magic: colours["function"],
        Name.Tag: colours["tag"],
        Name.Attribute: colours["attribute"],
        Name.Variable: colours["variable"],
        # Shell options (`-n`, `--force`), tagged by the document's shell lexer.
        Name.Variable.Magic: colours["argument"],
        Name.Namespace: colours["variable"],
        String: colours["string"],
        String.Escape: colours["operator"],
        String.Regex: colours["regex"],
        String.Interpol: colours["import"],
        Number: colours["number"],
        Generic.Inserted: colours["inserted"],
        Generic.Deleted: colours["deleted"],
        Generic.Heading: f"bold {colours['function']}",
        Generic.Subheading: f"bold {colours['function']}",
        Generic.Emph: "italic",
        Generic.Strong: "bold",
        Error: colours["invalid"],
    }


_NIGHT = {
    "foreground": "#b2b2b2",
    "comment": "#51597d",
    "preprocessor": "#73daca",
    "keyword": "#bb9af7",
    "storage": "#9d7cd8",
    "import": "#7dcfff",
    "class": "#0db9d7",
    "operator": "#89ddff",
    "punctuation": "#9abdf5",
    "variable": "#c8c8c8",
    "language": "#f7768e",
    "number": "#ff9e64",
    "function": "#7aa2f7",
    "tag": "#f7768e",
    "attribute": "#bb9af7",
    "string": "#9ece6a",
    "regex": "#b4f9f8",
    "argument": "#e0af68",
    "inserted": "#449dab",
    "deleted": "#914c54",
    "invalid": "#ff5370",
}

_DAY = {
    "foreground": "#444444",
    "comment": "#909090",
    "preprocessor": "#0c947c",
    "keyword": "#7d4bc6",
    "storage": "#6c3eb2",
    "import": "#0082aa",
    "class": "#0f87a2",
    "operator": "#5580a8",
    "punctuation": "#4a72b0",
    "variable": "#444444",
    "language": "#cd3048",
    "number": "#c3691e",
    "function": "#2f64d2",
    "tag": "#cd3048",
    "attribute": "#7d4bc6",
    "string": "#378e23",
    "regex": "#0c947c",
    "argument": "#a27612",
    "inserted": "#0a8e70",
    "deleted": "#af2323",
    "invalid": "#cd3048",
}


class NightCodeStyle(Style):
    background_color = "#1c1c1c"
    styles = _styles(_NIGHT)


class DayCodeStyle(Style):
    background_color = "#e4e4e4"
    styles = _styles(_DAY)


def code_style(dark: bool) -> type[Style]:
    return NightCodeStyle if dark else DayCodeStyle
