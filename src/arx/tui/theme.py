"""Colour themes: `night` (dark) and `day` (light), one token per role.

A token names what a colour is for (`gray-dim` for the dimmest meta text, `bg-visual` for the
selection band, `accent-running` for anything live), never what it looks like, and every colour
the TUI paints is one of them. Each token is a Textual theme variable spelled with dashes, so
the stylesheet and markup say `$gray-dim` and ctrl+t repaints everything at once.

Terminals cannot alpha-blend, so where the look wants a colour between two others (the faint
separator grey, the thinking fade) this module mixes a solid colour once per theme.
docs/tui-style.md says what each token paints.
"""

from __future__ import annotations

from dataclasses import dataclass

from textual.theme import Theme


def blend_over(foreground: str, alpha: float, background: str) -> str:
    """`foreground` laid over `background` at `alpha`, as an opaque hex colour."""

    def channels(hex_string: str) -> tuple[int, int, int]:
        value = hex_string.lstrip("#")
        return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)

    front = channels(foreground)
    back = channels(background)
    mixed = tuple(
        round(top * alpha + bottom * (1 - alpha)) for top, bottom in zip(front, back, strict=True)
    )
    return "#{:02x}{:02x}{:02x}".format(*mixed)


@dataclass(frozen=True)
class Palette:
    """Every colour role the TUI paints, for one theme."""

    bg_base: str
    bg_light: str
    bg_dark: str
    bg_highlight: str
    bg_hover: str
    bg_visual: str
    text_primary: str
    text_secondary: str
    gray_dim: str
    gray: str
    gray_bright: str
    accent_user: str
    accent_assistant: str
    accent_tool: str
    accent_system: str
    accent_error: str
    accent_success: str
    accent_running: str
    accent_model: str
    command: str
    path: str
    warning: str
    selection_border: str
    hover_border: str
    prompt_border: str
    prompt_border_active: str
    scrollbar_bg: str
    scrollbar_fg: str
    diff_delete_bg: str
    diff_delete_fg: str
    diff_insert_bg: str
    diff_insert_fg: str
    diff_equal_fg: str
    diff_gutter_fg: str
    md_heading_h1: str
    md_heading_h2: str
    md_heading_h3: str
    md_heading_h4: str
    md_code: str
    md_muted: str
    md_code_bg: str
    md_text: str
    link_fg: str


# A near-black canvas with a neutral grey ladder, and cool pastel accents for state.
NIGHT_PALETTE = Palette(
    bg_base="#141414",
    bg_light="#242424",
    bg_dark="#1c1c1c",
    bg_highlight="#242424",
    bg_hover="#2c2c2c",
    bg_visual="#363636",
    text_primary="#e1e1e1",
    text_secondary="#c8c8c8",
    gray_dim="#585858",
    gray="#6c6c6c",
    gray_bright="#787878",
    accent_user="#c8c8c8",
    accent_assistant="#bb9af7",
    accent_tool="#787878",
    accent_system="#7aa2f7",
    accent_error="#f7768e",
    accent_success="#9ece6a",
    accent_running="#bb9af7",
    accent_model="#1abc9c",
    command="#e0af68",
    path="#ff9e64",
    warning="#e0af68",
    selection_border="#3c3c41",
    hover_border="#1e1e22",
    prompt_border="#323237",
    prompt_border_active="#505058",
    scrollbar_bg="#111111",
    scrollbar_fg="#242424",
    diff_delete_bg="#420e14",
    diff_delete_fg="#f7768e",
    diff_insert_bg="#063806",
    diff_insert_fg="#9ece6a",
    diff_equal_fg="#6c6c6c",
    diff_gutter_fg="#6c6c6c",
    md_heading_h1="#1abc9c",
    md_heading_h2="#7aa2f7",
    md_heading_h3="#9d7cd8",
    md_heading_h4="#787878",
    md_code="#3a95ab",
    md_muted="#6c6c6c",
    md_code_bg="#1c1c1c",
    md_text="#c8c8c8",
    link_fg="#7aa6da",
)

# The same roles on a light canvas, the accents deepened so they hold their contrast.
DAY_PALETTE = Palette(
    bg_base="#eeeeee",
    bg_light="#dedede",
    bg_dark="#e4e4e4",
    bg_highlight="#dedede",
    bg_hover="#d0d0d0",
    bg_visual="#c6c6c6",
    text_primary="#262626",
    text_secondary="#444444",
    gray_dim="#a5a5a5",
    gray="#767676",
    gray_bright="#626262",
    accent_user="#444444",
    accent_assistant="#7d4bc6",
    accent_tool="#626262",
    accent_system="#2f64d2",
    accent_error="#cd3048",
    accent_success="#378e23",
    accent_running="#7d4bc6",
    accent_model="#0a8e70",
    command="#a27612",
    path="#c3691e",
    warning="#a27612",
    selection_border="#b9b9be",
    hover_border="#d4d4d8",
    prompt_border="#c8c8cd",
    prompt_border_active="#a5a5af",
    scrollbar_bg="#eaeaea",
    scrollbar_fg="#dedede",
    diff_delete_bg="#f5dade",
    diff_delete_fg="#cd3048",
    diff_insert_bg="#daf2dc",
    diff_insert_fg="#378e23",
    diff_equal_fg="#767676",
    diff_gutter_fg="#767676",
    md_heading_h1="#0a8e70",
    md_heading_h2="#2f64d2",
    md_heading_h3="#6c3eb2",
    md_heading_h4="#626262",
    md_code="#0f87a2",
    md_muted="#767676",
    md_code_bg="#e4e4e4",
    md_text="#444444",
    link_fg="#2f64d2",
)


def _theme(name: str, palette: Palette, dark: bool) -> Theme:
    """A Textual theme whose variables are the palette's tokens, plus the few Textual reads."""
    tokens = {role.replace("_", "-"): value for role, value in vars(palette).items()}

    # `faint` sits one step below gray-dim: separators and chords that must be there but read
    # last. `row-hover` is halfway between the canvas and the panel colour.
    faint = blend_over(palette.gray_dim, 0.66, palette.bg_base)
    row_hover = blend_over(palette.bg_dark, 0.5, palette.bg_base)

    return Theme(
        name=name,
        primary=palette.accent_system,
        secondary=palette.accent_assistant,
        accent=palette.accent_model,
        foreground=palette.text_primary,
        background=palette.bg_base,
        surface=palette.bg_base,
        panel=palette.bg_highlight,
        success=palette.accent_success,
        warning=palette.warning,
        error=palette.accent_error,
        dark=dark,
        variables={
            **tokens,
            "faint": faint,
            "row-hover": row_hover,
            # Textual's own variable names, pointed at the roles that play the same part.
            "text-muted": palette.gray,
            "text-faint": palette.gray_dim,
            "border-blurred": palette.selection_border,
            "block-cursor-background": palette.bg_visual,
            "block-cursor-foreground": palette.text_primary,
            "block-cursor-text-style": "bold",
            "block-cursor-blurred-background": row_hover,
            "block-cursor-blurred-foreground": palette.text_primary,
            "block-cursor-blurred-text-style": "none",
            "block-hover-background": palette.bg_hover,
            "footer-background": palette.bg_base,
            "footer-key-foreground": palette.text_secondary,
            "footer-description-foreground": palette.gray,
            "scrollbar": palette.scrollbar_fg,
            "scrollbar-hover": palette.gray_dim,
            "scrollbar-active": palette.gray,
            "scrollbar-background": palette.scrollbar_bg,
            "scrollbar-background-hover": palette.scrollbar_bg,
            "scrollbar-background-active": palette.scrollbar_bg,
            "scrollbar-corner-color": palette.scrollbar_bg,
            "link-color": palette.link_fg,
            "link-color-hover": palette.link_fg,
            "link-style": "underline",
            "input-cursor-background": palette.text_primary,
            "input-cursor-foreground": palette.bg_base,
            "input-selection-background": palette.bg_visual,
        },
    )


NIGHT = _theme("night", NIGHT_PALETTE, dark=True)
DAY = _theme("day", DAY_PALETTE, dark=False)

THEMES = {NIGHT.name: NIGHT, DAY.name: DAY}
