"""An offline stand-in for arx, answering from the fixtures, for the tests and the screenshots.

Every action is recorded rather than done, so a test can check what the TUI asked for.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arx.tui.source import Listing, RunStatus, Unreachable

FIXTURES = Path(__file__).parent / "fixtures"
TRANSCRIPT = (FIXTURES / "agent.jsonl").read_bytes()

# A real Claude Code run (claude-opus-5-5), trimmed and with ids and signatures removed.
REAL_TRANSCRIPT = (FIXTURES / "real-agent.jsonl").read_bytes()

# The task's instruction.md, which the runs' agents were given.
PROMPT = (FIXTURES / "instruction.md").read_text()

# How a live run's transcript ends once its budget is spent: the last call answered, the
# session cut off, the run finished.
FINISH = (
    b'{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"t12",'
    b'"content":"mean 0.941s"}]},"tool_use_result":{"stdout":"mean 0.941s","stderr":""}}\n'
    b'{"type":"arx","event":"exit","at":"2026-09-26T19:00:04Z","used_seconds":36000,'
    b'"detail":"124"}\n'
    b'{"type":"arx","event":"finished","at":"2026-09-26T19:00:04Z","used_seconds":36000,'
    b'"detail":""}\n'
)

LOGS = {
    "stderr": b"claude: API Error: 529 overloaded\nclaude: retrying in 30s\n",
    "oracle": b"s0001 sent (0.0 MB), queued\ns0001  close  scored  public=0.95\n",
    "proxy": b"allowed CONNECT api.anthropic.com:443\ndenied  CONNECT pypi.org:443\n",
}


def load_listing() -> Listing:
    return Listing.from_gather(raw_listing())


def load_status() -> RunStatus:
    return RunStatus.from_status(raw_status(), True)


def raw_listing() -> dict[str, Any]:
    return json.loads((FIXTURES / "listing.json").read_text())


def raw_status() -> dict[str, Any]:
    return json.loads((FIXTURES / "status.json").read_text())


@dataclass
class FakeSource:
    """Answers in arx's own shapes, from the fixtures. `box_down`, `judge_down` and `aws_down`
    make the matching reads fail the way `ArxSource`'s do, to show the TUI out of reach."""

    region: str = "us-west-2"
    listing_result: dict[str, Any] = field(default_factory=raw_listing)
    transcript: bytes = TRANSCRIPT
    calls: list[tuple[str, str]] = field(default_factory=list)
    box_down: bool = False
    judge_down: bool = False
    aws_down: bool = False

    def listing(self) -> dict[str, Any]:
        if self.aws_down:
            raise Unreachable("cloud", self.region, "Could not connect to the endpoint URL")
        listing = copy.deepcopy(self.listing_result)
        if self.box_down:
            for box in listing["boxes"]:
                if box["state"] == "running":
                    box["reachable"] = False
                    box["error"] = "ssh: connect to host port 22: Operation timed out"
        return listing

    def row(self, run: str) -> dict[str, Any]:
        return next(item for item in self.listing_result["runs"] if item["run"] == run)

    def status(self, run: str) -> dict[str, Any]:
        row = self.row(run)
        if self.box_down:
            raise Unreachable(
                "box", row["box"], "ssh: connect to host port 22: Operation timed out"
            )
        if self.judge_down:
            raise Unreachable("judge", row["judge_app"] or "", "timed out")
        status = raw_status()
        status["record"] = dict(status["record"], run=run, task=row["task"], box=row["box"])
        status["status"] = row["status"]
        status["used_seconds"] = row["used_seconds"] or 0
        if row["task"] != "fast-tokenizer":
            # Only the tokenizer task declares metrics; the others rank on the two scores.
            status["metrics"] = status["metrics"][:2]
        return status

    def read_log(self, run: str, kind: str, offset: int) -> bytes:
        row = self.row(run)
        if self.box_down:
            raise Unreachable(
                "box", row["box"], "ssh: connect to host port 22: Operation timed out"
            )
        if kind == "agent":
            data = self.transcript + FINISH if row["status"] == "finished" else self.transcript
            return data[offset:]
        return LOGS.get(kind, b"")[offset:]

    def prompt(self, run: str) -> dict[str, str]:
        self.row(run)
        if self.box_down:
            # arx falls back to the local task when the box cannot be read.
            return {"text": PROMPT, "source": "task"}
        return {"text": PROMPT, "source": "box"}

    def pause(self, run: str) -> None:
        self.calls.append(("pause", run))

    def resume(self, run: str) -> None:
        self.calls.append(("resume", run))

    def stop(self, run: str) -> None:
        self.calls.append(("stop", run))

    def attach_command(self, run: str) -> list[str]:
        self.calls.append(("attach", run))
        return ["true"]

    def start_box(self, name: str) -> None:
        self.calls.append(("start_box", name))

    def stop_box(self, name: str) -> None:
        self.calls.append(("stop_box", name))
