"""The `arx-models` Modal app: fills the shared `arx-models` volume with the model repositories
tasks declare, for Modal judges and run sandboxes to mount read-only (see models.py). It runs the
fetch script a box runs, in a small CPU container with network, and commits the volume after each
repository so an interrupted fetch keeps what landed.

It also fills the volume of a task that declares several repositories (models.modal_task_volume)
with copies of their folders, since a sandbox cannot mount several folders of one volume. The copy
reads `arx-models` read-only, and writes the ready file last, so an interrupted copy starts over.

    python -m modal run -m arx.modal_models::main --spec '<fetch_spec JSON>'
    python -m modal run -m arx.modal_models::copy_to_task_volume --volume <name> --folders '<JSON>'
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import modal

from arx.models import (
    CONTAINER_HOME,
    FETCH_SCRIPT,
    HUB_REQUIREMENT,
    MODAL_MOUNT,
    MODAL_VOLUME,
    TASK_VOLUME_READY,
)

FETCH_TIMEOUT_SEC = 6 * 3600

# Where the copy mounts the task's volume.
TASK_VOLUME_MOUNT = "/task-models"

app = modal.App("arx-models")
models_volume = modal.Volume.from_name(MODAL_VOLUME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(HUB_REQUIREMENT)
    .env({"HF_HOME": CONTAINER_HOME})
    .add_local_file(FETCH_SCRIPT, "/root/fetch_models.py")
    .add_local_python_source("arx")
)

# A token for gated repositories, read from the launching shell; containers never see the shell.
token = os.environ.get("HF_TOKEN")
secrets = [modal.Secret.from_dict({"HF_TOKEN": token})] if token else []


@app.function(
    image=image,
    volumes={MODAL_MOUNT: models_volume},
    secrets=secrets,
    cpu=4,
    memory=8192,
    timeout=FETCH_TIMEOUT_SEC,
)
def fetch(spec: str) -> None:
    """Fetch each repository of the spec in turn, committing the volume after each."""
    fetch_spec = json.loads(spec)
    for model in fetch_spec["models"]:
        model_spec = json.dumps({"markers": fetch_spec["markers"], "models": [model]})
        subprocess.run(["python", "-u", "/root/fetch_models.py", model_spec], check=True)
        models_volume.commit()


@app.function(
    image=image,
    volumes={MODAL_MOUNT: models_volume.read_only()},
    cpu=4,
    memory=8192,
    timeout=FETCH_TIMEOUT_SEC,
)
def copy_folders(volume: str, folders: list[str]) -> None:
    """Copy each folder of `arx-models` to its path in the task volume `volume`, links kept as
    they are (a snapshot's files link to ../../blobs in the same folder), then write the ready
    file and commit. The caller mounts the task volume (with_options)."""
    target = Path(TASK_VOLUME_MOUNT)
    (target / TASK_VOLUME_READY).unlink(missing_ok=True)
    for folder in folders:
        destination = target / folder
        shutil.rmtree(destination, ignore_errors=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        print(f"copying {folder}", flush=True)
        subprocess.run(["cp", "-a", f"{MODAL_MOUNT}/{folder}", str(destination)], check=True)
    (target / TASK_VOLUME_READY).write_text(json.dumps(folders) + "\n")
    modal.Volume.from_name(volume).commit()


@app.local_entrypoint()
def main(spec: str) -> None:
    fetch.remote(spec)


@app.local_entrypoint()
def copy_to_task_volume(volume: str, folders: str) -> None:
    task_volume = modal.Volume.from_name(volume, create_if_missing=True)
    mounts = {MODAL_MOUNT: models_volume.read_only(), TASK_VOLUME_MOUNT: task_volume}
    copy_folders.with_options(volumes=mounts).remote(volume, json.loads(folders))
