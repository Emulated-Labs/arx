"""Where arx keeps its local files, and the few settings a user may change.

Everything local lives under ~/.config/arx (override with ARX_HOME):

    config.toml        region (where new boxes launch), regions (where to look for boxes),
                       disk size, modal profile, a [modal] table for runs in Modal sandboxes
                       and a [gce] table for boxes on Compute Engine (all optional)
    ssh/               the boxes' keys and known hosts
    runs/<run>.json    what this machine launched: task, box, judge
    judges/<app>.json  judges this machine deployed, with their tokens (and <app>.lock, held
                       while one is deployed)
    cache/             what was last read about each run (see cache.py)
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REGION = "us-west-2"
DEFAULT_DISK_GB = 200

# Where a Modal run's task image comes from ([modal] image_source).
IMAGE_SOURCES = ("build", "registry")

# How a Compute Engine TPU machine is asked for ([gce] provisioning), and Google's limit on how
# long a flex-start machine may run.
GCE_PROVISIONING = ("on-demand", "spot", "flex-start", "reservation")
GCE_MAX_RUN_HOURS = 168


def home() -> Path:
    path = Path(os.environ.get("ARX_HOME", Path.home() / ".config" / "arx"))
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class ModalSettings:
    """Runs in Modal sandboxes (`arx run --box modal`, modal_runs.py), from config.toml's [modal]
    table."""

    # The Modal app the run sandboxes belong to, and the region they are pinned to, so the model
    # API's latency is the same for every run.
    app: str = "arx-runs"
    region: str = "us-east"

    # Where a run's task image comes from: "build", Modal builds it from the task's Dockerfile
    # (modal_images.py), so a Modal run needs no AWS account; or "registry", it is built with
    # Docker on a box and pushed to the private registry below (registry.py), so it is the same
    # bytes an EC2 run of the task gets.
    image_source: str = "build"

    # The private registry task images are pushed to with image_source "registry" (registry.py),
    # and the Modal secret that lets Modal pull from it (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY,
    # AWS_REGION).
    ecr_region: str = "us-east-1"
    ecr_repository: str = "arx-task-images"
    registry_secret: str = "arx-ecr-pull"

    # The volume the agents' CLIs are installed in, mounted read-only at /arx/tools, and the one
    # each run's logs, state and transcripts are copied to while it runs (a folder per run).
    tools_volume: str = "arx-agent-tools"
    mirror_volume: str = "arx-run-mirror"

    # How many sandboxes the host gate may try before the run is not started.
    gate_tries: int = 20

    # With image_source "registry", the box images are built on when `arx run` has to build one
    # (--build-box).
    build_box: str | None = None

    # The Modal secret `arx archive` writes to S3 with (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY,
    # AWS_REGION, for a key that may write the destination bucket).
    archive_secret: str = "arx-archive-s3"


@dataclass(frozen=True)
class GceSettings:
    """Boxes on Compute Engine, which is where the TPUs are (gce.py), from config.toml's [gce]
    table."""

    # The project boxes are launched and looked for in. Without one arx leaves Compute Engine
    # alone: it lists no boxes there and never runs gcloud.
    project: str | None = None

    # The zone new boxes launch in. Boxes are found in every zone of the project.
    zone: str | None = None

    # The VPC network boxes join, which needs a subnet wherever a box may launch (an auto-mode
    # network, as `default` is, has one in every region). arx keeps one firewall rule on it, for
    # ssh from this machine.
    network: str = "default"

    # How a new box is asked for, one of GCE_PROVISIONING (gce.PROVISIONING says what each
    # means). `arx run --spot` asks for a spot machine whatever this says.
    provisioning: str = "on-demand"

    # Flex-start: how long the zone is given to deliver the machine, and how long the machine
    # may run before Google deletes it with every run on it.
    flex_wait_seconds: int = 210
    max_run_hours: int = GCE_MAX_RUN_HOURS

    # Reservation: the name of the reservation whose machines new boxes are.
    reservation: str | None = None


@dataclass(frozen=True)
class Settings:
    # Where new EC2 boxes launch. Boxes are found in every region arx knows of (ec2.box_regions).
    region: str = DEFAULT_REGION

    # Regions to look in for boxes, besides `region`; empty means discover them.
    regions: tuple[str, ...] = ()
    disk_gb: int = DEFAULT_DISK_GB
    modal_profile: str | None = None
    modal: ModalSettings = ModalSettings()
    gce: GceSettings = GceSettings()


def load_settings() -> Settings:
    path = home() / "config.toml"
    values = tomllib.loads(path.read_text()) if path.is_file() else {}
    return Settings(
        region=os.environ.get("ARX_REGION") or values.get("region", DEFAULT_REGION),
        regions=tuple(values.get("regions", ())),
        disk_gb=int(values.get("disk_gb", DEFAULT_DISK_GB)),
        modal_profile=os.environ.get("MODAL_PROFILE") or values.get("modal_profile"),
        modal=modal_settings(values.get("modal", {})),
        gce=gce_settings(values.get("gce", {})),
    )


def modal_settings(table: dict) -> ModalSettings:
    """The [modal] table, each key optional; a key arx does not know is refused, so a misspelt
    one is not silently ignored."""
    known = ModalSettings.__dataclass_fields__
    unknown = sorted(set(table) - set(known))
    if unknown:
        raise ValueError(f"config.toml [modal] has unknown keys: {', '.join(unknown)}")
    if table.get("image_source", "build") not in IMAGE_SOURCES:
        raise ValueError(f"config.toml [modal] image_source must be one of {IMAGE_SOURCES}")
    return ModalSettings(**table)


def gce_settings(table: dict) -> GceSettings:
    """The [gce] table, each key optional; a key arx does not know is refused, as in [modal]."""
    known = GceSettings.__dataclass_fields__
    unknown = sorted(set(table) - set(known))
    if unknown:
        raise ValueError(f"config.toml [gce] has unknown keys: {', '.join(unknown)}")
    settings = GceSettings(**table)
    if settings.provisioning not in GCE_PROVISIONING:
        raise ValueError(f"config.toml [gce] provisioning must be one of {GCE_PROVISIONING}")
    if (settings.provisioning == "reservation") != bool(settings.reservation):
        raise ValueError(
            'config.toml [gce] provisioning = "reservation" and `reservation`, the name of the '
            "one to use, go together"
        )
    if (
        isinstance(settings.flex_wait_seconds, bool)
        or not isinstance(settings.flex_wait_seconds, int)
        or settings.flex_wait_seconds < 1
    ):
        raise ValueError("config.toml [gce] flex_wait_seconds must be a positive integer")
    if (
        isinstance(settings.max_run_hours, bool)
        or not isinstance(settings.max_run_hours, int)
        or not 1 <= settings.max_run_hours <= GCE_MAX_RUN_HOURS
    ):
        raise ValueError(
            f"config.toml [gce] max_run_hours must be from 1 to {GCE_MAX_RUN_HOURS}, the longest "
            "Google lets a flex-start machine run"
        )
    return settings


def apply_modal_profile(settings: Settings) -> None:
    """Point this process's Modal client, and every modal command it starts, at the configured
    profile. Modal reads MODAL_PROFILE when it is first imported, so a client already imported
    is pointed at it too."""
    if not settings.modal_profile:
        return
    os.environ["MODAL_PROFILE"] = settings.modal_profile
    config = sys.modules.get("modal.config")
    if config is not None:
        config._set_profile(settings.modal_profile)


def modal_env(settings: Settings, extra: dict[str, str] | None = None) -> dict[str, str]:
    """This process's environment for a `modal` command, on the configured profile."""
    env = dict(os.environ, **(extra or {}))
    if settings.modal_profile:
        env["MODAL_PROFILE"] = settings.modal_profile
    return env


def ssh_dir() -> Path:
    path = home() / "ssh"
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def _records_dir(kind: str) -> Path:
    path = home() / kind
    path.mkdir(exist_ok=True)
    return path


def save_record(kind: str, name: str, record: dict) -> None:
    path = _records_dir(kind) / f"{name}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    if kind == "judges":
        path.chmod(0o600)


def load_record(kind: str, name: str) -> dict | None:
    path = _records_dir(kind) / f"{name}.json"
    return json.loads(path.read_text()) if path.is_file() else None


@contextmanager
def record_lock(kind: str, name: str) -> Iterator[None]:
    """This machine's lock on one record, for a step that reads it, acts on what it found and
    saves it. Two arx commands started together wait for each other here, so the second sees
    what the first saved."""
    path = _records_dir(kind) / f"{name}.lock"
    with path.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def load_records(kind: str) -> list[dict]:
    paths = sorted(_records_dir(kind).glob("*.json"))
    return [json.loads(path.read_text()) for path in paths]
