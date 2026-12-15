"""Every non-ASCII character the TUI draws, named once.

These are output, not decoration: the bullets, rails, chevrons and box corners are how the
interface marks state and structure, and every page takes them from here so the set stays
consistent. Nothing else in the code base spells a non-ASCII character.
"""

BULLET = "\u25c6"  # filled diamond: tool and thinking headers, live and done states
HOLLOW = "\u25c7"  # hollow diamond: idle, stopped, nothing there
GROUP = "\u25c8"  # dotted diamond: a group of rows folded into one
RAIL = "\u2503"  # heavy vertical bar: the accent rail beside an open block
PROMPT = "\u276f"  # heavy right angle: the prompt arrow in an input box
CHEVRON = "\u203a"  # single right angle quote: breadcrumbs and the fold indicator
CHECK = "\u2713"
CROSS = "\u2717"
SPINNER = "\u2839"  # one braille spinner frame; loading lines are static
ELLIPSIS = "\u2026"
OPEN = "\u25be"  # small down triangle: an open section head
HAIRLINE = "\u2500"  # light horizontal: section rules and the thin end of a budget bar
SEPARATOR = "\u2502"  # light vertical: between header chips and status segments
LIST_BULLET = "\u2022"  # markdown list items
ARROW_UP = "\u2191"
ARROW_DOWN = "\u2193"
ARROW_LEFT = "\u2190"
ARROW_RIGHT = "\u2192"
FULL_BLOCK = "\u2588"  # the used part of a budget bar
LIGHT_SHADE = "\u2591"  # the unused part of a budget bar
TOP_LEFT = "\u250c"
TOP_RIGHT = "\u2510"
BOTTOM_LEFT = "\u2514"
BOTTOM_RIGHT = "\u2518"
TEE_DOWN = "\u252c"
TEE_UP = "\u2534"
TEE_RIGHT = "\u251c"
TEE_LEFT = "\u2524"
CROSSING = "\u253c"
