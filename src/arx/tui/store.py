"""Between the pages and the source: the local cache, the fallback to it, and who is reachable.

Every successful read is written through to arx's cache (arx/cache.py), so a page can show the
last known state at once when it opens, and keeps showing it when a read fails. A read that
fails does not raise to the page: it returns the cached value with the error beside it, and the
`Health` table records which part (a box, a judge, AWS) could not be reached and since when.
The next read that succeeds clears it again, so the interface recovers by itself when the
network comes back.

Logs are cached byte for byte: the transcript and the tail start from what is cached and ask
the source only for the bytes after it.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from arx import cache
from arx.instances import place_title
from arx.tui.source import (
    Listing,
    RunPrompt,
    RunStatus,
    Source,
    Unreachable,
    last_line,
)


@dataclass(frozen=True)
class Snapshot[Value]:
    """A value and where it came from: `read_at` is when it was read from its source (for a
    cached value, when it was cached); `fresh` says it was read just now; `error` says why a
    fresh read failed, when it did."""

    value: Value
    read_at: datetime | None
    fresh: bool
    error: str = ""


@dataclass
class Contact:
    """The last time a part answered and, while it is not answering, since when and why."""

    ok_at: datetime | None = None
    failing_since: datetime | None = None
    error: str = ""

    @property
    def failing(self) -> bool:
        return self.failing_since is not None


class Health:
    """Reachability of every part the TUI reads from, by (part, name): ("box", "box-4c45"),
    ("judge", app), ("cloud", place), a place being an EC2 region or Compute Engine. Written from
    worker threads, read on the UI thread."""

    def __init__(self) -> None:
        self._contacts: dict[tuple[str, str], Contact] = {}
        self._lock = threading.Lock()

    def succeeded(self, part: str, name: str) -> None:
        with self._lock:
            contact = self._contacts.setdefault((part, name), Contact())
            contact.ok_at = datetime.now(UTC)
            contact.failing_since = None
            contact.error = ""

    def failed(self, part: str, name: str, error: str) -> None:
        with self._lock:
            contact = self._contacts.setdefault((part, name), Contact())
            contact.failing_since = contact.failing_since or datetime.now(UTC)
            contact.error = error

    def contact(self, part: str, name: str) -> Contact | None:
        with self._lock:
            found = self._contacts.get((part, name))
            return Contact(found.ok_at, found.failing_since, found.error) if found else None

    def problems(self) -> list[tuple[str, str, Contact]]:
        """Every part that is not answering, the clouds first, then boxes, then judges."""
        order = {"cloud": 0, "box": 1, "judge": 2}
        with self._lock:
            failing = [
                (part, name, Contact(contact.ok_at, contact.failing_since, contact.error))
                for (part, name), contact in self._contacts.items()
                if contact.failing
            ]
        return sorted(failing, key=lambda item: (order.get(item[0], 3), item[1]))


class Store:
    """The pages' way to arx: reads through the source, writes through the cache."""

    def __init__(self, source: Source) -> None:
        self.source = source
        self.health = Health()

        # Which box each run is on, from the latest listing, to credit a log read to its box.
        self._box_of: dict[str, str] = {}

    @property
    def region(self) -> str:
        return self.source.region

    # -- listing -------------------------------------------------------------------------------

    def cached_listing(self) -> Snapshot[Listing] | None:
        cached = cache.load_listing()
        if cached is None:
            return None
        listing = Listing.from_gather(cached.value)
        self._remember_boxes(listing)
        return Snapshot(listing, cached.saved_at, fresh=False)

    def listing(self) -> Snapshot[Listing]:
        """Boxes, runs and judges; the cached ones, with the reason, when the boxes' clouds are
        out of reach."""
        try:
            raw = self.source.listing()
        except Exception as error:  # noqa: BLE001  shown on the page, never raised to it
            self._record_failure(error, "cloud", self.region)
            return self._fallback(self.cached_listing(), Listing(), error)

        now = read_time()
        listing = Listing.from_gather(raw)
        for place in listing.regions or (self.region,):
            if place in listing.region_errors:
                self.health.failed("cloud", place, listing.region_errors[place])
            else:
                self.health.succeeded("cloud", place)
        for box in listing.boxes:
            if box.reachable is True:
                self.health.succeeded("box", box.name)
            elif box.reachable is False:
                self.health.failed("box", box.name, box.error)
        if listing.judge_error:
            self.health.failed("judge", "Modal", listing.judge_error)
        else:
            self.health.succeeded("judge", "Modal")
        self._remember_boxes(listing)

        cache.save_listing(raw)
        for row in raw.get("runs", []):
            cache.save_run(row["run"], "row", row)
        return Snapshot(listing, now, fresh=True)

    def _remember_boxes(self, listing: Listing) -> None:
        self._box_of.update({run.run: run.box for run in listing.runs})

    # -- a run's status and scores -------------------------------------------------------------

    def cached_status(self, run: str) -> Snapshot[RunStatus] | None:
        status = cache.load_run(run, "status")
        records = cache.load_run(run, "records")
        if status is None:
            return None
        raw = dict(status.value, records=records.value if records else [])
        return Snapshot(to_status(raw), status.saved_at, fresh=False)

    def status(self, run: str, watch_health: bool = True) -> Snapshot[RunStatus | None]:
        """The run's clock, container and every submission; the cached ones when the box or
        the judge is out of reach. `watch_health` false leaves the health table alone, for
        background sweeps over every run: a finished run whose judge app has been stopped is
        not something the header should warn about."""
        try:
            raw = self.source.status(run)
        except Exception as error:  # noqa: BLE001
            if watch_health:
                self._record_failure(error, "box", self._box_of.get(run, ""))
            return self._fallback(self.cached_status(run), None, error)

        box = raw["record"]["box"]
        self.health.succeeded("box", box)
        judge = raw["record"]["judge"]
        if judge.get("location") != "box":
            self.health.succeeded("judge", judge.get("app") or "")
        without_records = {key: value for key, value in raw.items() if key != "records"}
        cache.save_run(run, "status", without_records)
        cache.save_run(run, "records", raw["records"])
        return Snapshot(to_status(raw), read_time(), fresh=True)

    def statuses(self, runs: list[str]) -> dict[str, RunStatus | None]:
        """Every run's status, read side by side, for the runs page to rank runs on any metric;
        a run that cannot be read keeps its cached status, or none."""

        def status(run: str) -> RunStatus | None:
            return self.status(run, watch_health=False).value

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(status, runs))
        return dict(zip(runs, results, strict=True))

    # -- the prompt ----------------------------------------------------------------------------

    def cached_prompt(self, run: str) -> RunPrompt | None:
        """The run's prompt as last read here; a local file read, safe on the UI thread."""
        cached = cache.load_run(run, "prompt")
        if cached is None or not isinstance(cached.value, str):
            return None
        return RunPrompt(cached.value, "cache")

    def prompt(self, run: str) -> Snapshot[RunPrompt | None]:
        """The run's prompt. arx reads it from the box and caches it, and falls back to the
        cache or the local task by itself; this only says why when there is none at all."""
        try:
            raw = self.source.prompt(run)
        except Exception as error:  # noqa: BLE001
            return self._fallback(None, self.cached_prompt(run), error)
        return Snapshot(RunPrompt(raw["text"], raw["source"]), read_time(), fresh=True)

    # -- logs ----------------------------------------------------------------------------------

    def cached_log(self, run: str, kind: str) -> bytes:
        """Everything of the log that is cached. A local file read: safe on the UI thread."""
        return cache.read_log(run, kind)

    def read_log(self, run: str, kind: str, offset: int) -> bytes:
        """The log from byte `offset`, read from the box and appended to the cache. Raises
        with a short message when the box is out of reach; the caller already shows what the
        cache holds."""
        try:
            data = self.source.read_log(run, kind, offset)
        except Exception as error:
            self._record_failure(error, "box", self._box_of.get(run, ""))
            raise RuntimeError(describe_failure(error)) from error
        box = self._box_of.get(run)
        if box:
            self.health.succeeded("box", box)
        cache.append_log(run, kind, offset, data)
        return data

    # -- failures ------------------------------------------------------------------------------

    def _record_failure(self, error: Exception, part: str, name: str) -> None:
        """Credit a failure to the part that `Unreachable` names, else to `part` and `name`. A
        run that was never on this machine is not a reachability problem."""
        if isinstance(error, LookupError):
            return
        if isinstance(error, Unreachable):
            self.health.failed(error.part, error.name, str(error))
        elif name:
            self.health.failed(part, name, last_line(error))

    def _fallback(
        self,
        cached: Snapshot[Any] | None,
        empty: Any,
        error: Exception,
    ) -> Snapshot[Any]:
        """What a page gets when a fresh read failed: the cached snapshot, or `empty` when
        nothing is cached, either way with the reason beside it."""
        message = describe_failure(error)
        if cached is None:
            return Snapshot(empty, None, fresh=False, error=message)
        return Snapshot(cached.value, cached.read_at, fresh=False, error=message)


def read_time() -> datetime:
    """Now, to the second: the precision the cache keeps, so a fresh reading and the same
    reading from the cache carry the same time."""
    return datetime.now(UTC).replace(microsecond=0)


def to_status(raw: dict[str, Any]) -> RunStatus:
    return RunStatus.from_status(raw, bool(raw.get("higher_is_better", True)))


def part_title(part: str, name: str) -> str:
    """A part the TUI reads from, as the pages name it: a box by its name, "judge <app>", and a
    place boxes are listed in as "AWS us-west-2" or "Compute Engine"."""
    if part == "cloud":
        return place_title(name)
    return f"judge {name}" if part == "judge" else name


def describe_failure(error: Exception) -> str:
    """A failure as one short line naming what could not be reached."""
    if isinstance(error, Unreachable):
        what = part_title(error.part, error.name)
        return f"{what} unreachable: {error}"[:300]
    return last_line(error)
