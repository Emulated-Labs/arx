"""The prompt a run's agent was given, as a modal: the task's instruction.md rendered as markdown.

It opens from the run page's Views list and from `p` on the transcript page, where `p` also
closes it. The line under the title says where the text came from: the copy the run was started
with (read from its box), that copy as cached here, or, when neither can be had, the task's
instruction.md on this machine, which may have changed since the run began.
"""

from __future__ import annotations

from rich.console import Group
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Static

from arx.tui.document import markdown
from arx.tui.scores import colors_of
from arx.tui.source import RunPrompt
from arx.tui.widgets import escape, loading, modal_hint


class PromptScreen(ModalScreen[None]):
    BINDINGS = [
        Binding("escape,q,p", "dismiss", "close", show=False),
        Binding("j,down", "scroll(1)", "down", show=False),
        Binding("k,up", "scroll(-1)", "up", show=False),
        Binding("d,ctrl+d", "page(1)", "half page down", show=False),
        Binding("u,ctrl+u", "page(-1)", "half page up", show=False),
    ]

    def __init__(self, run: str, prompt: RunPrompt | None) -> None:
        super().__init__()
        self.run = run
        self.prompt = prompt

    def compose(self) -> ComposeResult:
        modal = Vertical(classes="modal -wide", id="prompt-modal")
        modal.border_title = f"Prompt {escape(self.run)}"
        with modal:
            yield Static("", classes="modal-note", id="prompt-source")
            with VerticalScroll(id="prompt-scroll"):
                yield Static("", id="prompt-text")
            hints = [("j/k", "scroll"), ("d/u", "page"), ("p", "close"), ("Esc", "close")]
            yield Static(modal_hint(hints), classes="modal-footer")

    def on_mount(self) -> None:
        self.render_prompt()

    def show(self, prompt: RunPrompt | None) -> None:
        """The prompt, read (or read again) while the modal is open."""
        self.prompt = prompt
        self.render_prompt()

    def render_prompt(self) -> None:
        prompt = self.prompt
        text = self.query_one("#prompt-text", Static)
        source = self.query_one("#prompt-source", Static)
        if prompt is None:
            text.update(loading("reading the prompt"))
            source.update("")
            return
        lines = len(prompt.text.splitlines())
        warning = "$warning" if prompt.source == "task" else "$gray"
        source.update(f"[{warning}]instruction.md, {lines} lines: {escape(prompt.where)}[/]")
        blocks = markdown(prompt.text, colors_of(self))
        text.update(Group(*blocks))

    def action_scroll(self, delta: int) -> None:
        self.query_one("#prompt-scroll", VerticalScroll).scroll_relative(y=delta, animate=False)

    def action_page(self, direction: int) -> None:
        scroll = self.query_one("#prompt-scroll", VerticalScroll)
        scroll.scroll_relative(y=direction * max(scroll.size.height // 2, 1), animate=False)
