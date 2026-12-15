"""Draw the README's figure of arx's loop: you start a run from your machine, the agent works in a
box of yours, and every `submit` is graded on Modal in a fresh container, with the score coming back
to the agent while it keeps working.

    uv run python scripts/loop_figure.py      # writes docs/arx-loop.svg

The figure follows the TUI's look (docs/tui-style.md): its two palettes, its grey ladder, colour
only where it says something (purple for what is live, green for a score), and its monospace font.
Both palettes go into one SVG (scripts/theme_svg.py) that follows the page's colour scheme.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from theme_svg import merge

WIDTH = 960
DOCS = Path(__file__).resolve().parent.parent / "docs"
HEIGHT = 330
FONT = "'Fira Code', 'SF Mono', Menlo, Consolas, monospace"


@dataclass(frozen=True)
class Palette:
    """The TUI theme's tokens the figure uses (src/arx/tui/theme.py)."""

    canvas: str
    panel: str
    border: str
    text: str
    secondary: str
    label: str
    running: str
    success: str
    command: str


NIGHT = Palette(
    canvas="#141414",
    panel="#1c1c1c",
    border="#585858",
    text="#e1e1e1",
    secondary="#c8c8c8",
    label="#6c6c6c",
    running="#bb9af7",
    success="#9ece6a",
    command="#e0af68",
)
DAY = Palette(
    canvas="#eeeeee",
    panel="#e4e4e4",
    border="#a5a5a5",
    text="#262626",
    secondary="#444444",
    label="#767676",
    running="#7d4bc6",
    success="#378e23",
    command="#a27612",
)


def frame(x: float, y: float, width: float, height: float, title: str, palette: Palette) -> str:
    """A rounded panel with its title on the top border, as the TUI draws a section."""
    title_width = len(title) * 8.4 + 14
    return (
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="6" fill="{palette.panel}" '
        f'stroke="{palette.border}" stroke-width="1.2"/>'
        f'<rect x="{x + 12}" y="{y - 9}" width="{title_width}" height="18" '
        f'fill="{palette.canvas}"/>'
        f'<text x="{x + 19}" y="{y + 4.5}" fill="{palette.secondary}" font-size="14" '
        f'font-weight="700">{title}</text>'
    )


def line(x: float, y: float, words: str, color: str, size: float = 13.5) -> str:
    return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}">{words}</text>'


def arrow(
    points: list[tuple[float, float]],
    color: str,
    label: str,
    label_at: tuple[float, float],
    dashed: bool = False,
) -> str:
    """A polyline with an arrowhead at its last point and a label beside it."""
    path = " ".join(f"{x},{y}" for x, y in points)
    (x0, y0), (x1, y1) = points[-2], points[-1]
    length = math.hypot(x1 - x0, y1 - y0)
    along_x, along_y = (x1 - x0) / length, (y1 - y0) / length
    back_x, back_y = x1 - 9 * along_x, y1 - 9 * along_y
    left = (back_x - 4.5 * along_y, back_y + 4.5 * along_x)
    right = (back_x + 4.5 * along_y, back_y - 4.5 * along_x)
    tip = f"{x1},{y1} {left[0]:.1f},{left[1]:.1f} {right[0]:.1f},{right[1]:.1f}"
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    label_x, label_y = label_at
    return (
        f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="1.6"{dash}/>'
        f'<polygon points="{tip}" fill="{color}"/>'
        f'<text x="{label_x}" y="{label_y}" fill="{color}" font-size="12.5">{label}</text>'
    )


def figure(palette: Palette) -> str:
    """The whole figure in one palette. Every arrow is a straight horizontal run."""
    parts = [
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{palette.canvas}"/>',
    ]

    # You: arx is run from the outside.
    parts.append(frame(20, 142, 130, 58, "You", palette))
    parts.append(line(36, 178, "$ arx run", palette.command))

    # The box: the task's environment, with the agent as its own panel inside it.
    parts.append(frame(200, 58, 300, 226, "Box", palette))
    parts.append(frame(218, 92, 264, 172, "Environment", palette))
    parts.append(frame(236, 122, 228, 66, "Agent", palette))
    parts.append(line(252, 152, "Claude Code, Codex", palette.text))
    parts.append(line(252, 175, "Runs until time is up", palette.label, 12.5))
    parts.append(line(236, 220, "$ submit", palette.running))
    parts.append(line(236, 249, "Score 0.81", palette.success))

    # Modal, taller than the box: one judge, and a fresh grading container for every submission.
    parts.append(frame(580, 22, 362, 290, "Modal", palette))
    parts.append(frame(598, 56, 142, 236, "Judge", palette))
    parts.append(line(614, 88, "One per run", palette.secondary, 12.5))
    parts.append(line(614, 108, "Queues submits", palette.label, 12.5))
    for index in range(3):
        top = 56 + index * 87
        parts.append(frame(766, top, 158, 62, f"Grade {index + 1}", palette))
        parts.append(line(782, top + 30, "Fresh container", palette.secondary, 12.5))
        parts.append(line(782, top + 50, "GPU, no network", palette.label, 12.5))
        middle = top + 31
        parts.append(arrow([(740, middle), (766, middle)], palette.running, "", (0, 0)))

    # The loop: start and watch from outside; a snapshot out to the judge, the score back in.
    parts.append(arrow([(150, 163), (200, 163)], palette.secondary, "Start", (156, 154)))
    parts.append(arrow([(200, 184), (150, 184)], palette.label, "Logs", (158, 202), dashed=True))
    parts.append(arrow([(316, 215), (598, 215)], palette.running, "Snapshot", (508, 206)))
    parts.append(arrow([(598, 244), (330, 244)], palette.success, "Score", (508, 262)))

    body = "".join(parts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="100%" '
        f'font-family="{FONT}">{body}</svg>\n'
    )


def main() -> None:
    themed = merge(figure(DAY), figure(NIGHT))

    path = DOCS / "arx-loop.svg"
    path.write_text(themed)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
