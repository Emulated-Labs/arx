"""The tail page: one of a run's raw logs as written, followed while the run is live.

The logs are the agent's stderr, the oracle's output, the proxy's record of every host tried,
and the transcript itself unrendered. Tab steps through them. Each read asks the source only
for the bytes after the ones already shown, so following costs little.
"""

from __future__ import annotations

from datetime import UTC, datetime

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.timer import Timer
from textual.widgets import RichLog, Static

from arx.tui.format import format_size, time_since
from arx.tui.glyphs import BULLET, CHEVRON, HOLLOW
from arx.tui.messages import Failed, Loaded
from arx.tui.source import LOG_KINDS, RunRow
from arx.tui.widgets import (
    app_of,
    chip,
    escape,
    failure,
    key_hint,
    loading,
    stat_line,
    status_line,
    styled_status,
)

LOG_TITLES = {
    "stderr": "agent stderr",
    "oracle": "oracle log",
    "proxy": "proxy log",
    "agent": "agent.jsonl, raw",
}

# The most lines the page keeps: a log followed for hours would otherwise grow without end, in
# memory and in what each repaint walks. The whole log stays in the cache on disk.
MAX_LINES = 20_000


class TailView(Vertical):
    BINDINGS = [
        Binding("tab", "next_kind(1)", "next log", show=False),
        Binding("shift+tab", "next_kind(-1)", "previous log", show=False),
        Binding("f", "toggle_follow", "follow", show=False),
        Binding("c", "clear", "clear", show=False),
        Binding("j", "scroll(3)", "down", show=False),
        Binding("k", "scroll(-3)", "up", show=False),
        Binding("ctrl+d,d", "page(1)", "page down", show=False),
        Binding("ctrl+u,u", "page(-1)", "page up", show=False),
        Binding("G", "end", "end", show=False),
        Binding("h,left", "leave", "rail", show=False),
    ]

    def __init__(self, id: str) -> None:  # noqa: A002  Textual's own parameter name
        super().__init__(id=id)
        self.run: RunRow | None = None
        self.kind = "stderr"
        self.byte_offset = 0
        self.following = False
        self.read_at: datetime | None = None
        self.read_error = ""
        self._pending = b""
        self._timer: Timer | None = None
        self._busy = False

    @property
    def crumbs(self) -> str:
        if self.run is None:
            return f"runs {CHEVRON} run {CHEVRON} tail"
        return f"runs {CHEVRON} {escape(self.run.run)} {CHEVRON} {self.kind}"

    @property
    def footer_hints(self) -> str:
        return key_hint(
            [
                ("Tab", "log"),
                ("f", "pause/follow"),
                ("c", "clear"),
                ("r", "read now"),
                ("2", "transcript"),
                ("Esc", "back"),
            ]
        )

    def compose(self) -> ComposeResult:
        yield Static("", classes="facts", id="tail-facts")
        yield Static("", classes="chip-row", id="tail-chips")
        yield RichLog(
            id="tail-log",
            max_lines=MAX_LINES,
            markup=False,
            highlight=False,
            wrap=True,
            auto_scroll=True,
        )
        yield Static("open a run from the runs page", classes="status-strip", id="tail-status")

    def focus_primary(self) -> None:
        self.query_one("#tail-log", RichLog).focus()

    # -- loading -----------------------------------------------------------------------------

    def show(self, run: RunRow, kind: str = "") -> None:
        """Open a run's log; the same run and log again keeps what is on screen."""
        if not kind:
            # An oracle run has no Claude on stderr; what it prints is in the oracle log.
            first_look = self.run is None or self.run.run != run.run
            default = "oracle" if run.agent == "oracle" else "stderr"
            kind = default if first_look else self.kind
        same = self.run is not None and self.run.run == run.run and kind == self.kind
        self.run = run
        self.kind = kind
        if not same:
            self.reset()

            # What is cached of this log shows at once; the read asks only for what follows.
            cached = app_of(self).store.cached_log(run.run, kind)
            if cached:
                self.byte_offset = len(cached)
                self.write_lines(cached, hold_partial=True)
        self.following = run.is_live
        app_of(self).refresh_chrome()
        self.render_facts()
        self.read()
        self._reschedule()

    def reset(self) -> None:
        self.byte_offset = 0
        self._pending = b""
        log = self.query_one("#tail-log", RichLog)
        log.clear()
        log.border_title = LOG_TITLES[self.kind]

    def _reschedule(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        if self.following:
            self._timer = self.set_interval(app_of(self).prefs.follow_seconds, self._tick)

    def _tick(self) -> None:
        if self.following and not self._busy and app_of(self).mode == "tail":
            self.read(quiet=True)

    def refresh_now(self) -> None:
        self.read()

    def read(self, quiet: bool = False) -> None:
        run = self.run
        if run is None:
            return
        app = app_of(self)
        self._busy = True
        if not quiet:
            self.set_status(loading(f"reading the {LOG_TITLES[self.kind]}"))
        key = (run.run, self.kind, self.byte_offset)
        app.spawn(self, "tail", key, app.store.read_log, run.run, self.kind, self.byte_offset)

    def on_loaded(self, message: Loaded) -> None:
        """New bytes of the log: written and the offset moved on. An answer for another run,
        log or offset (the page moved on while it was read) is dropped."""
        if message.topic != "tail" or self.run is None:
            return
        if message.key != (self.run.run, self.kind, self.byte_offset):
            return
        data: bytes = message.payload
        self._busy = False
        self.read_at = datetime.now(UTC)
        self.read_error = ""
        self.byte_offset += len(data)
        self.write_lines(data, hold_partial=self.following)
        self.render_status(len(data))

    def write_lines(self, data: bytes, hold_partial: bool) -> None:
        """Write the whole lines in `data` (after any line held back before). A line still
        being written waits for its end when `hold_partial`, as while following; otherwise it
        is shown as it is."""
        complete, _, self._pending = (self._pending + data).rpartition(b"\n")
        if not hold_partial and self._pending:
            complete = b"\n".join(part for part in (complete, self._pending) if part)
            self._pending = b""
        if complete:
            text = complete.decode("utf-8", errors="replace")
            self.query_one("#tail-log", RichLog).write(text, scroll_end=True)

    def on_failed(self, message: Failed) -> None:
        if message.topic == "tail":
            message.stop()
            self._busy = False
            self.read_error = message.error
            self.render_failure()

    def render_failure(self) -> None:
        note = app_of(self).contact_note(self.run) if self.run is not None else ""
        self.set_status(status_line([failure(self.read_error), note]))

    def refresh_ages(self) -> None:
        """While a read has failed, the failure line says for how long, so it is redrawn."""
        if self.read_error:
            self.render_failure()

    # -- rendering ---------------------------------------------------------------------------

    def render_facts(self) -> None:
        run = self.run
        if run is None:
            return
        state = f"[$gray]Status:[/] {styled_status(run.status)}"
        facts = stat_line([("Box", run.box), ("Agent", run.agent)])
        self.query_one("#tail-facts", Static).update(status_line([state, facts]))
        chips = [chip(LOG_TITLES[kind], kind == self.kind) for kind in LOG_KINDS]
        self.query_one("#tail-chips", Static).update("  ".join(chips))

    def render_status(self, new_bytes: int) -> None:
        if self.following:
            follow = f"[$accent-running]{BULLET} following[/]"
        else:
            follow = f"[$gray-dim]{HOLLOW} paused[/]"
        size = f"+{format_size(new_bytes)} at offset {self.byte_offset}"
        read = f"read {time_since(self.read_at)} ago" if self.read_at else ""
        self.set_status(status_line([follow, size, read]))

    def set_status(self, markup: str) -> None:
        self.query_one("#tail-status", Static).update(markup)

    # -- actions -----------------------------------------------------------------------------

    def action_next_kind(self, step: int) -> None:
        if self.run is None:
            return
        position = LOG_KINDS.index(self.kind)
        next_kind = LOG_KINDS[(position + step) % len(LOG_KINDS)]
        self.show(self.run, next_kind)

    def action_scroll(self, delta: int) -> None:
        self.query_one("#tail-log", RichLog).scroll_relative(y=delta, animate=False)

    def action_page(self, direction: int) -> None:
        log = self.query_one("#tail-log", RichLog)
        log.scroll_relative(y=direction * max(log.size.height // 2, 1), animate=False)

    def action_end(self) -> None:
        self.query_one("#tail-log", RichLog).scroll_end(animate=False)

    def action_leave(self) -> None:
        app_of(self).focus_rail()

    def action_toggle_follow(self) -> None:
        self.following = not self.following
        self._reschedule()
        self.render_status(0)

    def action_clear(self) -> None:
        self.query_one("#tail-log", RichLog).clear()
