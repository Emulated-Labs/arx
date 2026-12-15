"""Merge a figure's day and night SVGs into one SVG that follows the page's colour scheme.

    uv run python scripts/theme_svg.py DAY.svg NIGHT.svg OUT.svg

A README cannot pick an image by GitHub's theme reliably: a <picture> media query follows the
reader's operating system, so a reader on a light GitHub page with a dark OS gets the night image.
An SVG shown as an image, though, evaluates its own `prefers-color-scheme` against the page's colour
scheme, which GitHub sets from its theme. So the two versions are merged into one file: the day
colours are the default and a dark media query swaps in the night ones.

The two inputs must be drawn from the same code with only their colours different (the same
elements, in the same order, with the same attributes). Every fill or stroke whose colour differs
between them becomes a class, and the classes get the day colour, then the night one under the
media query.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TAG = re.compile(r"<[^>]+>")
PAINT = re.compile(r'\s(fill|stroke)="(#[0-9a-fA-F]{3,8})"')


def skeleton(tag: str) -> str:
    """A tag with its fill and stroke colours blanked, to check both versions draw one thing."""
    return PAINT.sub(lambda match: f' {match[1]}="#"', tag)


def merge(day: str, night: str) -> str:
    """One SVG with the day colours by default and the night colours under a dark media query."""
    day_tags = TAG.findall(day)
    night_tags = TAG.findall(night)
    if [skeleton(tag) for tag in day_tags] != [skeleton(tag) for tag in night_tags]:
        raise ValueError("the day and night SVGs draw different elements, not only colours")

    classes: dict[tuple[str, str, str], str] = {}

    def themed(day_tag: str, night_tag: str) -> str:
        """The day tag with each colour that differs at night moved into a class."""
        day_paints = PAINT.findall(day_tag)
        night_paints = PAINT.findall(night_tag)
        names = []
        for (prop, day_color), (_, night_color) in zip(day_paints, night_paints, strict=True):
            if day_color.lower() == night_color.lower():
                continue
            key = (prop, day_color.lower(), night_color.lower())
            classes.setdefault(key, f"{prop[0]}{len(classes)}")
            names.append(classes[key])
        if not names:
            return day_tag

        def keep_or_drop(match: re.Match[str]) -> str:
            same = night_by_prop[match[1]].lower() == match[2].lower()
            return match[0] if same else ""

        night_by_prop = dict(night_paints)
        stripped = PAINT.sub(keep_or_drop, day_tag)
        end = -2 if stripped.endswith("/>") else -1
        return f'{stripped[:end]} class="{" ".join(names)}"{stripped[end:]}'

    pieces = TAG.split(day)
    merged = [pieces[0]]
    for day_tag, night_tag, after in zip(day_tags, night_tags, pieces[1:], strict=True):
        merged.append(themed(day_tag, night_tag))
        merged.append(after)
    body = "".join(merged)

    light_rules = [
        f".{name}{{{prop}:{day_color}}}" for (prop, day_color, _), name in classes.items()
    ]
    dark_rules = [
        f".{name}{{{prop}:{night_color}}}" for (prop, _, night_color), name in classes.items()
    ]
    style = (
        f"<style>{''.join(light_rules)}"
        f"@media (prefers-color-scheme: dark){{{''.join(dark_rules)}}}</style>"
    )

    svg_open = re.search(r"<svg[^>]*>", body)
    return body[: svg_open.end()] + style + body[svg_open.end() :]


def main() -> None:
    day_path, night_path, out_path = (Path(name) for name in sys.argv[1:4])
    merged = merge(day_path.read_text(), night_path.read_text())

    out_path.write_text(merged)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
