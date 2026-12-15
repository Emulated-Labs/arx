"""Worker to UI messages.

A thread worker never touches widgets. It posts one of these (thread safe) and the page handles
it on the UI thread. `Loaded` carries a result keyed by what was asked for, so a slow reply to
an older request can be recognised and dropped; `Failed` carries the error text.
"""

from __future__ import annotations

from typing import Any

from textual.message import Message


class Loaded(Message):
    """A worker finished: `topic` names the job, `key` what it was for, `payload` the result."""

    def __init__(self, topic: str, key: Any, payload: Any) -> None:
        super().__init__()
        self.topic = topic
        self.key = key
        self.payload = payload


class Failed(Message):
    """A worker raised; `error` is the message to show."""

    def __init__(self, topic: str, key: Any, error: str) -> None:
        super().__init__()
        self.topic = topic
        self.key = key
        self.error = error
