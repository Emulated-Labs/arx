"""Model repositories a task declares in [[models]]: fetched once into a shared cache, then mounted
read-only wherever the task runs, so neither the agent nor the grader needs the network for them.

    box    <root>/models/hf         a standard Hugging Face cache (HF_HOME), shared by every run
           <root>/models/fetched/   one marker per fetched repository, revision and file selection
    Modal  the volume `arx-models`, laid out the same way (hf/, fetched/), shared by every judge

Fetching runs box_files/fetch_models.py with network: on a box in a throwaway container, for Modal
in a function of the `arx-models` app (modal_models.py). This machine's Hugging Face token
(hf_token) reaches gated or private repositories, and the image builds that ask for it
(build_token). A token the hub refuses is left out of a fetch (fetch_token), which then still
reaches public repositories.

The cache is shared, but a container is given only the repositories its own task declares: each
one's folder (hub/models--org--name, which holds its blobs, snapshots and refs, and is all a loader
reads of it) is mounted read-only at its place under /arx/models/hf, in a run's containers and in
the grading containers, with HF_HOME and HF_HUB_CACHE pointing there and HF_HUB_OFFLINE=1. A model
another task fetched into the same cache is not there to read, and neither are the markers or the
fetch's own files (hub/.locks, xet/). Modal mounts a volume at one place in a sandbox or function,
so a task that declares several repositories cannot have each folder of `arx-models` mounted
alone. A run's sandbox of such a task mounts a volume of the task's own instead, `arx-models-<hash
of its markers>`, which holds copies of just those folders (hf/hub/models--*, copied from
`arx-models` once by modal_models.py) and is mounted read-only at /arx/models/hf/hub: the agent
sees the same paths, and nothing more, as on a box. A Modal grade of such a task still mounts the
whole of `arx-models` (judge/modal_app.py).

The commit fetched is also recorded as the repository's `main`, so a loader that asks for the
default branch offline gets the pinned files. Two tasks that pin different revisions of one
repository share its folder: each finds its commit under snapshots/, with the other's beside it,
and `main` is the one fetched last, so they should load by revision.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import math
import os
import shlex
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

from arx.task import ModelRepo, Task, hash_text

if TYPE_CHECKING:
    from arx.box import Box
    from arx.settings import Settings

CONTAINER_HOME = "/arx/models/hf"
MODAL_VOLUME = "arx-models"
MODAL_MOUNT = "/arx/models"

# A task volume says it is complete with this file at its top, written after the copy.
TASK_VOLUME_READY = "ready.json"
FETCH_SCRIPT = Path(__file__).parent / "box_files" / "fetch_models.py"
FETCH_IMAGE = "python:3.12-slim"
HUB_REQUIREMENT = "huggingface_hub[hf_xet]==0.36.2"
HUB_API = "https://huggingface.co/api/models"
HUB_WHOAMI = "https://huggingface.co/api/whoami-v2"

# The BuildKit secret a Dockerfile asks for to download from private Hugging Face repositories
# (`RUN --mount=type=secret,id=hf_token`), and the Modal secret that carries it to a judge build.
BUILD_SECRET = "hf_token"
MODAL_BUILD_SECRET = "arx-hf-token"

# A new box is launched with room for the models, the task's images (a CUDA stack runs about
# 20 GB per image) and headroom for runs and Docker's build cache.
IMAGES_GB = 60
MARGIN_GB = 40


@dataclass(frozen=True)
class RepoFile:
    path: str
    size: int


def hf_token() -> str | None:
    """This machine's Hugging Face token: HF_TOKEN, else the one `hf auth login` saved, found where
    huggingface_hub.get_token() looks (HF_TOKEN_PATH, else HF_HOME/token, else
    ~/.cache/huggingface/token). None when there is neither."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    hub_home = os.environ.get("HF_HOME") or Path(cache) / "huggingface"
    path = Path(os.environ.get("HF_TOKEN_PATH") or Path(hub_home) / "token").expanduser()
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


@functools.cache
def hub_refuses(token: str) -> bool:
    """Whether Hugging Face refuses `token` (it has expired or was revoked), asked once. A token the
    hub could not be asked about is taken as good."""
    request = urllib.request.Request(HUB_WHOAMI, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(request, timeout=30):
            return False
    except urllib.error.HTTPError as error:
        return error.code == 401
    except OSError:
        return False


def fetch_token() -> str | None:
    """The token a fetch of models is sent with: this machine's (hf_token), unless the hub refuses
    it. A refused token fails every request it is sent with, a public repository's included, so the
    fetch then goes without one and still reaches what is public."""
    token = hf_token()
    if token and hub_refuses(token):
        print(
            "Hugging Face refuses this machine's token (expired or revoked), so models are fetched "
            "without one: public repositories still work, and `hf auth login` renews it"
        )
        return None
    return token


def build_token(dockerfile: Path) -> str | None:
    """The token for building `dockerfile`: only when it asks for the build secret hf_token, so a
    build that does not ask never sees it. None, with a note, when it asks and there is none."""
    if not dockerfile.is_file() or f"id={BUILD_SECRET}" not in dockerfile.read_text():
        return None
    token = hf_token()
    if token is None:
        print(
            f"{dockerfile} asks for the build secret {BUILD_SECRET}, and this machine has no "
            "Hugging Face token (HF_TOKEN, or `hf auth login`)"
        )
    return token


def container_env() -> dict[str, str]:
    """The environment a container reading the mounted cache gets."""
    return {
        "HF_HOME": CONTAINER_HOME,
        "HF_HUB_CACHE": f"{CONTAINER_HOME}/hub",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }


def repo_folder(repo: str) -> str:
    """A repository's folder in the cache's hub/, as huggingface_hub names it."""
    return f"models--{repo.replace('/', '--')}"


def cache_folders(models: tuple[ModelRepo, ...] | list[ModelRepo]) -> list[str]:
    """The folders of the declared repositories, as paths in the cache, each once: the only part of
    the shared cache a container of the task is given. Entries that name one repository (another
    revision, other files) share its folder."""
    folders = [f"hub/{repo_folder(model.repo)}" for model in models]
    return list(dict.fromkeys(folders))


def container_mounts(home: str, models: tuple[ModelRepo, ...] | list[ModelRepo]) -> list[str]:
    """Docker's mounts for a container that reads the declared repositories from the cache at
    `home` on the box: each folder read-only at its place under CONTAINER_HOME, so the paths are
    the whole cache's and no other task's model is in reach."""
    return [f"{home}/{folder}:{CONTAINER_HOME}/{folder}:ro" for folder in cache_folders(models)]


def modal_folders(models: tuple[ModelRepo, ...] | list[ModelRepo]) -> list[str]:
    """The same folders as paths in the Modal volume, which keeps the cache in hf/. Mounted at that
    path under MODAL_MOUNT, a folder is at its place under CONTAINER_HOME, which is how the
    grading function of a task with one repository gets it (judge/modal_app.py)."""
    cache = Path(CONTAINER_HOME).relative_to(MODAL_MOUNT).as_posix()
    return [f"{cache}/{folder}" for folder in cache_folders(models)]


def modal_task_volume(models: tuple[ModelRepo, ...] | list[ModelRepo]) -> str | None:
    """The volume of the task's own that holds its repositories for a run's sandbox when it
    declares several (see the module's docstring), named by their markers, so tasks that declare
    the same repositories, revisions and files share one. None for one repository or none."""
    if len(cache_folders(models)) < 2:
        return None
    markers = sorted({marker_name(model) for model in models})
    return f"{MODAL_VOLUME}-{hash_text(json.dumps(markers))}"


def modal_mounts(models: tuple[ModelRepo, ...] | list[ModelRepo]) -> dict[str, tuple[str, str]]:
    """Where a run's sandbox mounts the declared repositories, read-only: path in the sandbox to
    (volume, folder of it). One repository is its folder of `arx-models`, alone; several are the
    hub/ of the task's volume (modal_task_volume), which holds them and nothing else. Either way
    each folder is at its place under CONTAINER_HOME, as on a box."""
    task_volume = modal_task_volume(models)
    if task_volume is not None:
        hub = f"{CONTAINER_HOME}/hub"
        return {hub: (task_volume, Path(hub).relative_to(MODAL_MOUNT).as_posix())}
    return {f"{MODAL_MOUNT}/{folder}": (MODAL_VOLUME, folder) for folder in modal_folders(models)}


def marker_name(model: ModelRepo) -> str:
    """The marker of one repository, revision and file selection, so two tasks that want different
    files of one repository each get theirs."""
    selection = hash_text(json.dumps(sorted(model.include)))[:8]
    return f"{model.repo.replace('/', '--')}@{model.revision or 'main'}-{selection}"


def matches(path: str, include: tuple[str, ...]) -> bool:
    """huggingface_hub's allow_patterns rule (the fetch script applies the same one)."""
    return _fetch_script_module().matches(path, list(include))


def repo_files(model: ModelRepo, timeout: float = 30) -> list[RepoFile]:
    """The files of a repository at its revision that the task wants, with their sizes, from the
    Hugging Face API. This machine's token (fetch_token) reaches gated or private repositories."""
    revision = urllib.parse.quote(model.revision or "main", safe="")
    request = urllib.request.Request(f"{HUB_API}/{model.repo}/revision/{revision}?blobs=true")
    token = fetch_token()
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        info = json.loads(response.read())

    siblings = info.get("siblings") or []
    return [
        RepoFile(sibling["rfilename"], int(sibling.get("size") or 0))
        for sibling in siblings
        if matches(sibling["rfilename"], model.include)
    ]


def models_bytes(models: tuple[ModelRepo, ...] | list[ModelRepo]) -> int:
    return sum(file.size for model in models for file in repo_files(model))


def disk_needed_gb(task: Task) -> int:
    """The root volume a new box needs for this task: its models, its images, and the storage the
    task asks for ([environment] storage_mb) or else a margin. 0 when the task has neither models
    nor a storage ask (the configured disk size then applies)."""
    storage_gb = math.ceil((task.environment.storage_mb or 0) / 1000)
    models_gb = 0
    if task.models:
        try:
            models_gb = math.ceil(models_bytes(task.models) / 1e9)
        except (OSError, ValueError, KeyError) as error:
            print(f"note: could not size the task's models ({error})")
    if not models_gb and not storage_gb:
        return 0
    return models_gb + IMAGES_GB + max(MARGIN_GB, storage_gb)


def box_models_root(box: Box) -> str:
    return f"{box.root}/models"


def box_home(box: Box) -> str:
    """The cache on the box. A run's containers get the task's folders of it (container_mounts)."""
    return f"{box_models_root(box)}/hf"


def missing_on_box(box: Box, task: Task) -> list[ModelRepo]:
    """The task's repositories the box has not fetched yet: one listing, no network."""
    if not task.models:
        return []
    markers = shlex.quote(f"{box_models_root(box)}/fetched")
    listing = box.run(f"ls {markers} 2>/dev/null", check=False).stdout.split()
    fetched = {name.removesuffix(".json") for name in listing}
    return [model for model in task.models if marker_name(model) not in fetched]


def bytes_to_fetch(box: Box, models: list[ModelRepo]) -> int:
    """What the missing repositories still need on the box's disk: their size less what an earlier,
    interrupted fetch already left in the cache."""
    total = 0
    for model in models:
        wanted = sum(file.size for file in repo_files(model))
        blobs = shlex.quote(f"{box_home(box)}/hub/{repo_folder(model.repo)}/blobs")
        present = box.run(f"du -sk {blobs} 2>/dev/null | cut -f1", check=False).stdout.strip()
        total += max(0, wanted - int(present or 0) * 1024)
    return total


def fetch_spec(models: list[ModelRepo], markers_dir: str) -> str:
    """The fetch script's argument."""
    entries = [
        {
            "repo": model.repo,
            "revision": model.revision,
            "include": list(model.include),
            "marker": marker_name(model),
        }
        for model in models
    ]
    return json.dumps({"markers": markers_dir, "models": entries})


def fetch_on_box(box: Box, models: list[ModelRepo]) -> None:
    """Fetch the given repositories into the box's cache in a throwaway container with network,
    printing a line per file as it lands. Safe to repeat, and an interrupted fetch resumes."""
    if not models:
        return
    tools = f"{box.root}/tools"
    script = f"{tools}/fetch_models.py"
    box.write_file(script, FETCH_SCRIPT.read_text())

    # A token for gated repositories goes in a root-readable file, never on a command line.
    token = fetch_token()
    token_file = f"{tools}/hf-token.env"
    token_flag = f"--env-file {shlex.quote(token_file)} " if token else ""
    if token:
        box.write_file(token_file, f"HF_TOKEN={token}\n", mode="600")

    spec = fetch_spec(models, "/arx/models/fetched")
    inner = (
        f"pip install -q --root-user-action=ignore {shlex.quote(HUB_REQUIREMENT)} "
        f"&& python -u /arx/fetch_models.py {shlex.quote(spec)}"
    )
    command = (
        f"docker run --rm {token_flag}"
        f"-e HF_HOME=/arx/models/hf -e PIP_DISABLE_PIP_VERSION_CHECK=1 "
        f"-v {shlex.quote(box_models_root(box))}:/arx/models "
        f"-v {shlex.quote(script)}:/arx/fetch_models.py:ro "
        f"{FETCH_IMAGE} bash -c {shlex.quote(inner)}"
    )
    names = ", ".join(model.repo for model in models)
    print(f"fetching {names} into {box_home(box)} on {box.name} (once per box)")
    argv = box.command_argv(command)
    try:
        subprocess.run(argv, check=True)
    finally:
        if token:
            box.run(f"rm -f {shlex.quote(token_file)}", check=False)


def ensure_box_models(box: Box, task: Task) -> None:
    """Every repository the task declares, in the box's cache. The caller checks disk space first
    (prepare_box), with `bytes_to_fetch` of `missing_on_box`."""
    missing = missing_on_box(box, task)
    fetch_on_box(box, missing)


def fetched_on_modal(settings: Settings) -> set[str]:
    """Markers in the Modal volume; empty when the volume does not exist yet."""
    from arx.settings import modal_env

    result = subprocess.run(
        [sys.executable, "-m", "modal", "volume", "ls", MODAL_VOLUME, "fetched", "--json"],
        capture_output=True,
        text=True,
        env=modal_env(settings),
    )
    if result.returncode != 0:
        return set()
    entries = json.loads(result.stdout or "[]")
    names = [entry.get("Filename") or entry.get("filename") or "" for entry in entries]
    return {Path(name).name.removesuffix(".json") for name in names if name}


def ensure_modal_models(task: Task, settings: Settings) -> None:
    """Every repository the task declares, in the shared Modal volume, fetched by a Modal function
    with network (its output streams here). A no-op when they are all there."""
    if not task.models:
        return
    from arx.settings import modal_env

    fetched = fetched_on_modal(settings)
    missing = [model for model in task.models if marker_name(model) not in fetched]
    if missing:
        names = ", ".join(model.repo for model in missing)
        print(f"fetching {names} into the Modal volume {MODAL_VOLUME} (once)")
        spec = fetch_spec(missing, f"{MODAL_MOUNT}/fetched")

        # modal_models.py reads the token from its environment, as a deploy reads its settings.
        token = fetch_token()
        token_env = {"HF_TOKEN": token} if token else None
        subprocess.run(
            [sys.executable, "-m", "modal", "run", "-m", "arx.modal_models::main", "--spec", spec],
            check=True,
            env=modal_env(settings, token_env),
        )

    ensure_modal_task_volume(task, settings)


def task_volume_ready(volume: str, settings: Settings) -> bool:
    """Whether the task volume has its ready file, written after its copy; False when the volume
    does not exist yet."""
    from arx.settings import modal_env

    result = subprocess.run(
        [sys.executable, "-m", "modal", "volume", "ls", volume, "/", "--json"],
        capture_output=True,
        text=True,
        env=modal_env(settings),
    )
    if result.returncode != 0:
        return False
    entries = json.loads(result.stdout or "[]")
    names = [entry.get("Filename") or entry.get("filename") or "" for entry in entries]
    return TASK_VOLUME_READY in {Path(name).name for name in names}


def ensure_modal_task_volume(task: Task, settings: Settings) -> None:
    """The task's own volume, for a task with several repositories: their folders copied from
    `arx-models` by a Modal function (modal_models.py), once. A no-op for one repository or when
    the volume is complete."""
    volume = modal_task_volume(task.models)
    if volume is None or task_volume_ready(volume, settings):
        return
    from arx.settings import modal_env

    folders = modal_folders(task.models)
    print(f"copying {', '.join(folders)} into the Modal volume {volume} (once)")
    command = [
        sys.executable,
        "-m",
        "modal",
        "run",
        "-m",
        "arx.modal_models::copy_to_task_volume",
        "--volume",
        volume,
        "--folders",
        json.dumps(folders),
    ]
    subprocess.run(command, check=True, env=modal_env(settings))


@functools.cache
def _fetch_script_module() -> ModuleType:
    """The fetch script as a module, so the laptop selects files exactly as the fetch does."""
    spec = importlib.util.spec_from_file_location("arx_fetch_models", FETCH_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
