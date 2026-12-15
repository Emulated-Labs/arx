"""Everything that is up, gathered in one place for `arx ls` and the dashboard.

Boxes come from their clouds' marks in every place arx looks (`clouds.places`: EC2's regions, and
Compute Engine when it is configured), runs from the boxes themselves (one ssh call per running
box, in parallel), and judges from Modal, joined with the
local records that hold their tokens. A Modal run is read from its sandbox while it runs; once its
sandbox has ended, its last state is read once (from its exit snapshot) and kept in its local
record, so listing it again asks Modal nothing. A running box that cannot be read still lists, with
`reachable` false and the error, and its runs come from the local records; so does a place that
cannot be listed, its recorded runs marked unreachable.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from arx import clouds
from arx.box import LOCAL_BOX, Box, LocalBox, read_runs, ssh_box
from arx.instances import BoxInfo, record_place
from arx.judges import deployed_apps
from arx.runs import OVER
from arx.settings import Settings, load_record, load_records, record_lock, save_record


def gather(settings: Settings, timeout: float | None = None) -> dict:
    """Boxes, runs and judges. `timeout` bounds each box's read, for callers that must not wait
    long on a box that has gone quiet."""
    places = clouds.places(settings)
    boxes, place_errors = clouds.list_all_boxes(settings, timeout=timeout)
    if len(place_errors) == len(places):
        raise RuntimeError(next(iter(place_errors.values())))

    running = [info for info in boxes if info.state == "running" and info.public_ip]
    for info in running:
        clouds.allow_this_machine(settings, info)
    reachable: list[Box] = [ssh_box(info) for info in running]
    if Path(LocalBox().root, "runs").is_dir():
        reachable.append(LocalBox())

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda box: _runs_or_error(box, timeout), reachable))
    live = {box.name: runs for box, (runs, _) in zip(reachable, results, strict=True)}
    errors = {box.name: error for box, (_, error) in zip(reachable, results, strict=True)}

    runs = []
    seen = set()
    for box_runs in live.values():
        for item in box_runs:
            record = item["record"]
            seen.add(record["run"])
            row = _run_row(record, item["status"], item["used_seconds"], item["container_up"])
            runs.append(row)
    modal_records = [record for record in load_records("runs") if record.get("backend") == "modal"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        runs += list(pool.map(lambda record: _modal_row(record, settings, timeout), modal_records))
    seen.update(record["run"] for record in modal_records)

    for record in load_records("runs"):
        if record["run"] in seen:
            continue
        box_state = next((info.state for info in boxes if info.name == record["box"]), None)
        if box_state is None and record_place(record) in place_errors:
            box_state = "unreachable"
        if record["box"] == LOCAL_BOX or box_state is None:
            continue
        runs.append(_run_row(record, f"box {box_state}", None, False))

    return {
        "boxes": _box_rows(boxes, runs, errors),
        "runs": runs,
        "judges": _judge_rows(settings, runs),
        # Places, under the names these keys had when every place was an EC2 region.
        "regions": places,
        "region_errors": place_errors,
    }


def _runs_or_error(box: Box, timeout: float | None) -> tuple[list[dict], str | None]:
    """The box's runs, or no runs and why: an unreachable box must not stop the listing."""
    try:
        return read_runs(box, timeout=timeout), None
    except Exception as error:  # noqa: BLE001
        lines = str(error).strip().splitlines()
        return [], (lines[-1] if lines else type(error).__name__)[:300]


def _modal_row(record: dict, settings: Settings, timeout: float | None) -> dict:
    """A Modal run's row: its settled state when its sandbox has ended and was read once, else
    read now (settling it when its sandbox turns out to have ended)."""
    settled = record.get("settled")
    if settled:
        return _run_row(record, settled["status"], settled["used_seconds"], False)

    from arx.modal_runs import run_box, settled_status

    try:
        box = run_box(record, settings)
        box_runs = read_runs(box, timeout=timeout)
    except Exception as error:  # noqa: BLE001  an unreachable sandbox must not stop the listing
        lines = str(error).strip().splitlines()
        return _run_row(record, f"unreachable: {(lines[-1] if lines else '')[:80]}", None, False)

    state = next((item for item in box_runs if item["record"]["run"] == record["run"]), None)
    if state is None:
        return _run_row(record, "unknown", None, False)
    status = settled_status(state["status"], box)
    if not box.live:
        from arx.modal_runs import release

        with record_lock("runs", record["run"]):
            local = load_record("runs", record["run"]) or record
            local["settled"] = {"status": status, "used_seconds": state["used_seconds"]}
            save_record("runs", record["run"], local)
        release(box)
    return _run_row(record, status, state["used_seconds"], state["container_up"])


def _run_row(record: dict, status: str, used_seconds: int | None, container_up: bool) -> dict:
    if status not in OVER and used_seconds is not None and not container_up:
        status = "paused"
    return {
        "run": record["run"],
        "task": record["task"],
        "agent": record.get("model") or record["agent_kind"],
        "agent_kind": record["agent_kind"],
        "box": record["box"],
        "status": status,
        "used_seconds": used_seconds,
        "budget_seconds": record["budget_seconds"],
        "judge_app": record["judge"].get("app"),
        "created_at": record["created_at"],
    }


def _box_rows(
    boxes: list[BoxInfo],
    runs: list[dict],
    errors: dict[str, str | None],
) -> list[dict]:
    rows = []
    for info in boxes:
        active = [run for run in runs if run["box"] == info.name and run["status"] not in OVER]
        up_hours = (datetime.now(UTC) - info.launched_at).total_seconds() / 3600
        rows.append(
            {
                "box": info.name,
                "cloud": info.cloud,
                "place": info.place,
                "region": info.region,
                "type": info.instance_type,
                "market": info.market,
                "state": info.state,
                "active_runs": len(active),
                "up": f"{up_hours:.1f}h" if info.state == "running" else "-",
                "address": info.public_ip or "-",
                "reachable": errors[info.name] is None if info.name in errors else None,
                "error": errors.get(info.name),
            }
        )
    return rows


def _judge_rows(settings: Settings, runs: list[dict]) -> list[dict]:
    try:
        apps = deployed_apps(settings)
    except Exception as error:  # noqa: BLE001
        return [{"app": f"(could not list Modal apps: {error})"}]

    known = {record["app"]: record for record in load_records("judges")}
    rows = []
    for app in apps:
        name = app["description"]
        active = [run for run in runs if run["judge_app"] == name and run["status"] not in OVER]
        rows.append(
            {
                "app": name,
                "task": known.get(name, {}).get("task", "(no local record)"),
                "active_runs": len(active),
                "created": app.get("created_at", ""),
            }
        )
    return rows


def format_table(rows: list[dict], columns: list[str]) -> str:
    if not rows:
        return "  (none)"
    cells = [[_cell(row.get(column)) for column in columns] for row in rows]
    widths = [
        max(len(column), *(len(line[index]) for line in cells))
        for index, column in enumerate(columns)
    ]
    header = "  ".join(column.ljust(width) for column, width in zip(columns, widths, strict=True))
    lines = [
        "  ".join(value.ljust(width) for value, width in zip(line, widths, strict=True))
        for line in cells
    ]
    return "\n".join(["  " + header, *("  " + line for line in lines)])


def _cell(value: object) -> str:
    if value is None:
        return "-"
    return str(value)


def format_duration(seconds: int | None) -> str:
    if seconds is None:
        return "-"
    minutes = int(seconds) // 60
    return f"{minutes // 60}h{minutes % 60:02d}m"
