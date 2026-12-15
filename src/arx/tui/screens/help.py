"""The key help: the keys of the page you are on, then the keys that work everywhere.

A square modal with a section head per group and one row per key: a bullet in `gray-dim`,
what the key does in `text-primary`, and the key right-aligned in `gray`.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Static

from arx.tui.glyphs import ARROW_DOWN, ARROW_LEFT, ARROW_RIGHT, ARROW_UP, BULLET
from arx.tui.widgets import escape, modal_hint, section_head

GLOBAL_KEYS = [
    (f"j / k, {ARROW_UP} / {ARROW_DOWN}", "move"),
    (f"h / {ARROW_LEFT}", "over to the rail; in the rail, back to the page"),
    (f"l / {ARROW_RIGHT} / Enter", "open, or into the page from the rail"),
    ("g g / G", "first and last"),
    ("1 2 3", "runs, transcript, tail"),
    ("Esc", "back one level"),
    ("r", "refresh now"),
    ("mouse drag, then Ctrl+c or Cmd+c", "copy the highlighted text"),
    ("z", "zoom: hide the rail, full width"),
    ("Ctrl+t", "light or dark"),
    ("?", "this help"),
    ("q", "quit"),
]

RUN_ACTIONS = [
    ("p", "pause the run, or resume it when paused"),
    ("X", "stop the run for good (its files stay)"),
    ("a", "attach: a shell in the agent's container"),
]

MODE_KEYS = {
    "runs": [
        ("/", "filter by run, task, agent or box; Enter applies"),
        ("s", "all runs or only the active ones"),
        ("Tab", "runs, boxes, judges"),
        ("v", "the best column ranks runs on the next metric (any listed task's)"),
        ("Enter / l", "open the run; Esc climbs back"),
        ("t", "the run's raw logs"),
        *RUN_ACTIONS,
        ("B / S", "on a box: start it, stop it"),
    ],
    "run": [
        ("Enter / l", "open the view; on a submission, everything the judge recorded"),
        ("Tab", "views, submissions"),
        ("v", "next metric: public, private, then the task's (time, memory, ...)"),
        ("o", "submissions in time order, or ranked by the metric, best first"),
        ("w", "chart: hours since the start, or wall clock"),
        ("2 / 3 / t", "the transcript, the raw logs"),
        *RUN_ACTIONS,
    ],
    "transcript": [
        ("j / k", "next and previous entry"),
        ("d / u", "half a page down and up"),
        ("[ / ]", "previous and next session break"),
        ("Enter", "show a clipped entry whole, fold it, open it again"),
        ("E", "show everything whole; again for the defaults"),
        ("/", "search; n and N step; Esc clears"),
        ("t m o b x i", "thinking, messages, tools, bash, errors, info"),
        ("f", "follow a live run"),
        ("s", "the scores: chart and every submission, kept current; v, o, w as on the run page"),
        ("p", "the prompt the agent was given; p again closes it"),
    ],
    "tail": [
        ("Tab", "stderr, oracle, proxy, agent"),
        ("j / k / d / u / G", "scroll"),
        ("f", "pause or resume following"),
        ("c", "clear the pane"),
    ],
}


class HelpScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape,question_mark,q", "dismiss", "close", show=False)]

    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode

    def compose(self) -> ComposeResult:
        modal = Vertical(classes="modal", id="help-modal")
        modal.border_title = "Keys"
        sections = [(self.mode.capitalize(), MODE_KEYS.get(self.mode, []))]
        sections.append(("Everywhere", GLOBAL_KEYS))
        with modal:
            with VerticalScroll(id="help-scroll"):
                for number, (label, keys) in enumerate(sections):
                    if not keys:
                        continue
                    head = Static(section_head(label), classes="section-head")
                    head.set_class(number == 0, "-first")
                    yield head
                    for key, text in keys:
                        with Horizontal(classes="help-row"):
                            label_markup = f"[$gray-dim]{BULLET}[/] {escape(text)}"
                            yield Static(label_markup, classes="help-label")
                            yield Static(escape(key), classes="help-key")
            yield Static(modal_hint([("Esc", "close")]), classes="modal-footer")
