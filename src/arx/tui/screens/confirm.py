"""The confirmation every action goes through: what is about to happen, and y or Esc.

A square modal like the key help: the action as its title on the border, what it acts on in
the body, one line on what it does, and a centred footer with the two answers.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Static

from arx.tui.widgets import escape, modal_hint


class ConfirmScreen(ModalScreen[bool]):
    BINDINGS = [
        Binding("escape,n,q", "answer(False)", "cancel", show=False),
        Binding("y", "answer(True)", "confirm", show=False),
    ]

    def __init__(self, title: str, lines: list[str], note: str) -> None:
        super().__init__()
        self.title_text = title
        self.lines = lines
        self.note = note

    def compose(self) -> ComposeResult:
        modal = Vertical(classes="modal -narrow", id="confirm-modal")
        modal.border_title = escape(self.title_text)
        with modal:
            yield Static("\n".join(self.lines), classes="modal-help")
            yield Static(escape(self.note), classes="modal-note")
            hint = modal_hint([("y", self.title_text.lower()), ("Esc", "cancel")])
            yield Static(hint, classes="modal-footer")

    def action_answer(self, yes: bool) -> None:
        self.dismiss(yes)
