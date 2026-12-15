"""The clouds a box can be in, behind one set of functions: EC2, and Compute Engine for TPUs.

A box is a machine arx launched and marked as its own: an EC2 instance tagged `arx:box=<name>`
(ec2.py) or a Compute Engine VM labelled `arx-box=<name>` (gce.py). The marks are the source of
truth in both, so any machine with the same accounts sees the same boxes, and a box is found by
its name whichever cloud it is in.

The rest of arx asks here, with the BoxInfo a listing gave it, and never a cloud's own module:
each function below is one branch per cloud. A third cloud is a module like those two and a branch
in each.

Boxes are listed by place (BoxInfo.place): an EC2 region, or Compute Engine as a whole, whose one
call lists the project in every zone. Compute Engine is only asked when config.toml names a
project ([gce] project), so without one arx never runs gcloud.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

from arx import ec2, gce
from arx.instances import GCE, BoxInfo, cloud_of, place_title
from arx.settings import Settings

if TYPE_CHECKING:
    from arx.box import Box


def places(settings: Settings) -> list[str]:
    """Every place to look in for boxes: the EC2 regions arx knows of (ec2.box_regions), and
    Compute Engine when a project is configured."""
    regions = ec2.box_regions(settings)
    return [*regions, GCE] if settings.gce.project else regions


def list_all_boxes(
    settings: Settings,
    timeout: float | None = None,
) -> tuple[list[BoxInfo], dict[str, str]]:
    """The boxes in every place, listed in parallel, oldest first, and why each place that could
    not be listed failed: one place out of reach must not hide the boxes in the others."""

    def listed(place: str) -> tuple[list[BoxInfo], str | None]:
        try:
            if place == GCE:
                return gce.list_boxes(settings.gce, timeout), None
            return ec2.list_boxes(place, timeout), None
        except Exception as error:  # noqa: BLE001
            lines = str(error).strip().splitlines()
            return [], (lines[-1] if lines else type(error).__name__)[:300]

    looked_in = places(settings)
    with ThreadPoolExecutor(max_workers=max(len(looked_in), 1)) as pool:
        results = list(pool.map(listed, looked_in))

    boxes = [box for found, _ in results for box in found]
    errors = {
        place: error
        for place, (_, error) in zip(looked_in, results, strict=True)
        if error is not None
    }
    return sorted(boxes, key=lambda box: box.launched_at), errors


def find_box(settings: Settings, name: str) -> BoxInfo:
    """The box called `name`, wherever it is. LookupError when no place has it; RuntimeError when
    it is in none of the places that answered and some did not."""
    boxes, errors = list_all_boxes(settings)
    for box in boxes:
        if box.name == name:
            return box
    if errors:
        # Every place that did not answer: the box may be in any of them.
        unlisted = "; ".join(
            f"{place_title(place)} could not be listed: {error}" for place, error in errors.items()
        )
        raise RuntimeError(f"no box named {name!r} found; {unlisted}")
    looked_in = ", ".join(place_title(place) for place in places(settings))
    raise LookupError(f"no box named {name!r} in {looked_in}")


def launch_box(
    settings: Settings,
    name: str,
    machine_type: str,
    disk_gb: int,
    spot: bool = False,
) -> BoxInfo | None:
    """Launch a box of this machine type in the cloud that has it (instances.cloud_of), and
    return once it is running (with its BoxInfo when the cloud's create response includes it):
    in EC2's configured region, or Compute Engine's configured zone. `spot` asks for a spot box;
    without it an EC2 box is on demand, and a Compute Engine one is asked for as the [gce] table
    says (gce.launch_box)."""
    if cloud_of(machine_type) == GCE:
        return gce.launch_box(settings.gce, name, machine_type, disk_gb, spot=spot)
    instance_id = ec2.launch_box(settings.region, name, machine_type, disk_gb, spot=spot)
    ec2.wait_for_state(settings.region, instance_id, "running")
    return None


def launch_place(settings: Settings, machine_type: str) -> str:
    """Where `launch_box` puts a machine of this type, as a launch announces it."""
    if cloud_of(machine_type) == GCE:
        return f"{gce.require_zone(settings.gce)} of {gce.require_project(settings.gce)}"
    return settings.region


def wait_until_set_up(box: Box) -> None:
    """Wait until a box that was just launched, and answers on ssh, is ready for runs. An EC2
    box is, from its image; a Compute Engine box sets itself up on its first boot."""
    if box.cloud == GCE:
        gce.wait_until_set_up(box)


def allow_this_machine(settings: Settings, info: BoxInfo) -> None:
    """Let this machine's current public address reach the box's ssh port. Asked of the cloud
    once per process and place: a laptop whose address changed (new network, Wi-Fi reconnect)
    can reach its boxes again on its next command."""
    if info.cloud == GCE:
        gce.allow_this_machine(gce.require_project(settings.gce), settings.gce.network)
    else:
        ec2.allow_this_machine(info.region)


def forget_this_machine() -> None:
    """Have the next `allow_this_machine` ask the cloud again: this machine's address may have
    changed."""
    ec2.allow_this_machine.cache_clear()
    gce.allow_this_machine.cache_clear()


def key_path(info: BoxInfo) -> Path:
    """The private key the box was launched with, in ~/.config/arx/ssh."""
    return gce.key_path() if info.cloud == GCE else ec2.key_path(info.region)


def start_box(settings: Settings, info: BoxInfo) -> None:
    """Ask for a stopped box to be started; `wait_until_running` waits for it. A cloud that has
    no machine to start it on says so here (a TPU machine's zone, often)."""
    if info.cloud == GCE:
        gce.start_box(gce.require_project(settings.gce), info.region, info.instance_id)
    else:
        ec2.start_box(info.region, info.instance_id)


def wait_until_running(settings: Settings, info: BoxInfo) -> None:
    if info.cloud == GCE:
        gce.wait_until_running(gce.require_project(settings.gce), info.region, info.instance_id)
    else:
        ec2.wait_for_state(info.region, info.instance_id, "running")


def stop_box(settings: Settings, info: BoxInfo) -> None:
    """Stop a box, keeping its disk and every run on it."""
    if info.cloud == GCE:
        gce.stop_box(gce.require_project(settings.gce), info.region, info.instance_id)
    else:
        ec2.stop_box(info.region, info.instance_id)


def terminate_box(settings: Settings, info: BoxInfo) -> None:
    """Terminate a box for good, its disk with it."""
    if info.cloud == GCE:
        gce.terminate_box(gce.require_project(settings.gce), info.region, info.instance_id)
    else:
        ec2.terminate_box(info.region, info.instance_id)
