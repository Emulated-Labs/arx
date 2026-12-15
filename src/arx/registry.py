"""Task images in a private registry (ECR), for a backend that starts a run from an image by its
digest (Modal sandboxes, modal_runs.py), with `[modal] image_source = "registry"`. The default,
"build", has Modal build the image instead (modal_images.py), with no registry.

The image is built as it is for an EC2 run, with the same code (images.py: BuildKit, the build
secret, the content-hash tag) on an EC2 build box, then pushed to an ECR repository whose tags are
immutable. Its tag is the task's name and environment hash, so an unchanged task is neither built
nor pushed again, and a pushed tag always names the same bytes. A run records the digest it
started from (`<repository>@sha256:...`), never the tag.

Once per image, `content_manifest` lists every file of the build box's container of the image
(content_manifest.py) so the same list can be read in a sandbox started from the digest
(modal_runs.verify_image): equal lists mean the agent gets the bytes the build made.
"""

from __future__ import annotations

import base64
import hashlib
import json
import shlex
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import boto3
from botocore.client import BaseClient

from arx.box import Box
from arx.images import build_task_images, sync_task
from arx.settings import ModalSettings, home, load_record, save_record
from arx.task import Task

if TYPE_CHECKING:
    from arx.modal_images import BuiltImage

MANIFEST_SCRIPT = Path(__file__).parent / "box_files" / "content_manifest.py"

# Where the manifest script runs from, in a container or a sandbox: /tmp, which it leaves out.
MANIFEST_IN_CONTAINER = "/tmp/content_manifest.py"

# ECR's limit on a tag's length.
MAX_TAG_LENGTH = 128

# The manifests a pushed image can have: an index (BuildKit's, with its attestation) or one image.
INDEX_TYPES = (
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
)
MANIFEST_TYPES = (
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
)


@dataclass(frozen=True)
class RegistryImage:
    """A task's environment image in the registry: the repository, the tag it was pushed under
    and the digest that tag names."""

    repository: str
    tag: str
    digest: str

    @property
    def reference(self) -> str:
        """The image by digest, which is what a run is started from and records."""
        return f"{self.repository}@{self.digest}"


def _ecr(region: str) -> BaseClient:
    return boto3.client("ecr", region_name=region)


def image_tag(task: Task) -> str:
    """The registry tag of a task's environment image: its name and its environment's content
    hash, as the image is tagged on a box (images.build_task_images)."""
    suffix = f"-{task.environment_hash}"
    return f"{task.name[: MAX_TAG_LENGTH - len(suffix)]}{suffix}"


def repository_uri(modal: ModalSettings) -> str:
    repositories = _ecr(modal.ecr_region).describe_repositories(
        repositoryNames=[modal.ecr_repository],
    )
    return repositories["repositories"][0]["repositoryUri"]


def pushed_digest(modal: ModalSettings, tag: str) -> str | None:
    """The digest the tag names in the repository, or None when it was never pushed."""
    client = _ecr(modal.ecr_region)
    try:
        found = client.describe_images(
            repositoryName=modal.ecr_repository,
            imageIds=[{"imageTag": tag}],
        )
    except client.exceptions.ImageNotFoundException:
        return None
    return found["imageDetails"][0]["imageDigest"]


def registry_image(task: Task, modal: ModalSettings) -> RegistryImage | None:
    """The task's image as already pushed, or None when it is not in the registry yet."""
    tag = image_tag(task)
    digest = pushed_digest(modal, tag)
    if digest is None:
        return None
    return RegistryImage(repository_uri(modal), tag, digest)


def manifest(modal: ModalSettings, digest: str) -> dict:
    """The manifest (an index, or one image's) the digest names in the repository."""
    found = _ecr(modal.ecr_region).batch_get_image(
        repositoryName=modal.ecr_repository,
        imageIds=[{"imageDigest": digest}],
        acceptedMediaTypes=[*INDEX_TYPES, *MANIFEST_TYPES],
    )
    if not found["images"]:
        raise LookupError(f"{modal.ecr_repository}@{digest} is not in the registry")
    return json.loads(found["images"][0]["imageManifest"])


def platform_manifest(index: dict) -> str:
    """The linux/amd64 image of an index, by digest (an index also lists attestations)."""
    for entry in index.get("manifests", []):
        platform = entry.get("platform", {})
        if (platform.get("os"), platform.get("architecture")) == ("linux", "amd64"):
            return entry["digest"]
    raise LookupError("the image index has no linux/amd64 image")


def image_config(modal: ModalSettings, digest: str) -> dict:
    """The image's own settings (Env, User, WorkingDir, Entrypoint, Cmd), read from the registry:
    a sandbox started from the image gets the same environment the image's containers get on a
    box (modal_runs.sandbox_environment), and Modal's own additions to it are left out."""
    found = manifest(modal, digest)
    if found.get("mediaType") in INDEX_TYPES or "manifests" in found:
        found = manifest(modal, platform_manifest(found))
    layer = _ecr(modal.ecr_region).get_download_url_for_layer(
        repositoryName=modal.ecr_repository,
        layerDigest=found["config"]["digest"],
    )
    with urllib.request.urlopen(layer["downloadUrl"], timeout=60) as response:
        return json.loads(response.read()).get("config", {})


def docker_login(box: Box, modal: ModalSettings, registry: str) -> None:
    """Sign the box's Docker in to the registry with a token good for 12 hours. The token goes in
    on stdin, never on a command line or in output."""
    authorization = _ecr(modal.ecr_region).get_authorization_token()["authorizationData"][0]
    password = base64.b64decode(authorization["authorizationToken"]).decode().partition(":")[2]
    box.run(
        f"docker login --username AWS --password-stdin {shlex.quote(registry)} > /dev/null",
        input_text=password,
    )


def push_task_image(box: Box, task: Task, modal: ModalSettings) -> RegistryImage:
    """The task's environment image in the registry: built on `box` with arx's build code and
    pushed, unless the registry already has its tag (tags are immutable, so it is the same
    bytes). The box is signed out of the registry again however the push ends."""
    pushed = registry_image(task, modal)
    if pushed is not None:
        print(f"{task.name}: {pushed.tag} is in the registry already ({pushed.digest})")
        return pushed

    remote_task_dir = sync_task(box, task)
    local_image, _ = build_task_images(box, task, remote_task_dir)
    repository = repository_uri(modal)
    tag = image_tag(task)
    target = f"{repository}:{tag}"
    registry = repository.split("/", 1)[0]

    box.run(f"docker tag {shlex.quote(local_image)} {shlex.quote(target)}")
    docker_login(box, modal, registry)
    try:
        print(f"pushing {target}")
        subprocess.run(box.command_argv(f"docker push {shlex.quote(target)}"), check=True)
    finally:
        box.run(f"docker logout {shlex.quote(registry)}", check=False)

    digest = pushed_digest(modal, tag)
    if digest is None:
        raise RuntimeError(f"{target} was pushed, and the registry does not list it")
    return RegistryImage(repository, tag, digest)


def content_manifest(box: Box, image: str) -> str:
    """content_manifest.py's listing of `image` in a container on the box, run as root with the
    image's python3 and no network. The script is mounted under /tmp, which the listing leaves
    out, as it is put there in a sandbox."""
    script = f"{box.root}/tools/content_manifest.py"
    box.write_file(script, MANIFEST_SCRIPT.read_text())
    command = (
        f"docker run --rm --network none --user root --entrypoint python3 "
        f"-v {shlex.quote(script)}:{MANIFEST_IN_CONTAINER}:ro {shlex.quote(image)} "
        f"-I {MANIFEST_IN_CONTAINER}"
    )
    return box.run(command).stdout


def manifest_entries(manifest: str) -> dict[str, tuple[str, ...]]:
    """A manifest's lines by path: type, mode, owner, size and sha256 (or a link's target)."""
    entries = {}
    for line in manifest.splitlines():
        if line:
            path, *fields = line.split("\t")
            entries[path] = tuple(fields)
    return entries


def special_modes(manifest: str) -> list[tuple[str, str]]:
    """The paths whose mode has a setuid, setgid or sticky bit, with that mode (octal), as the
    build made them: a GPU sandbox clears those bits, so each run sets them again."""
    return [
        (path, fields[1])
        for path, fields in manifest_entries(manifest).items()
        if fields[0] != "link" and int(fields[1], 8) > 0o777
    ]


def image_differences(
    expected: str,
    found: str,
    runtime_modified: tuple[str, ...],
) -> tuple[list[str], list[str]]:
    """How a sandbox's manifest differs from the build's: every file of the build that is not
    there as the build made it (a problem, unless the runtime rewrites that path), and the paths
    the sandbox has that the build does not (what the runtime adds: its init, the GPU driver)."""
    built = manifest_entries(expected)
    present = manifest_entries(found)
    problems = []
    for path, fields in built.items():
        if path in runtime_modified:
            continue
        if path not in present:
            problems.append(f"missing {path}")
        elif present[path] != fields:
            problems.append(f"{path}: {' '.join(fields)} became {' '.join(present[path])}")
    added = sorted(set(present) - set(built))
    return problems, added


def manifest_digest(manifest: str) -> str:
    """One sha256 for a content manifest, to record and compare."""
    return hashlib.sha256(manifest.encode()).hexdigest()


def manifest_differences(expected: str, actual: str, shown: int = 20) -> list[str]:
    """The lines in one manifest and not the other, `-` for the build's and `+` for the
    sandbox's, the first `shown` of them."""
    expected_lines = set(expected.splitlines())
    actual_lines = set(actual.splitlines())
    removed = [f"- {line}" for line in sorted(expected_lines - actual_lines)]
    added = [f"+ {line}" for line in sorted(actual_lines - expected_lines)]
    return (removed + added)[:shown]


def manifest_path(tag: str) -> Path:
    """Where this machine keeps the build box's content manifest of a pushed image."""
    folder = home() / "images"
    folder.mkdir(exist_ok=True)
    return folder / f"{tag}.manifest"


def save_image(image: RegistryImage | BuiltImage, manifest_text: str) -> None:
    """This machine's record of a pushed or built image (~/.config/arx/images/<tag>.json) and the
    manifest of its build beside it, for the first run of it to check the sandbox's copy against."""
    manifest_path(image.tag).write_text(manifest_text)
    save_record(
        "images",
        image.tag,
        {
            "tag": image.tag,
            "reference": image.reference,
            "manifest_sha256": manifest_digest(manifest_text),
            "verified_in": None,
        },
    )


def load_image(tag: str) -> dict | None:
    return load_record("images", tag)


def mark_verified(tag: str, sandbox_id: str) -> None:
    """Record that a sandbox of the image had the build's files: later runs skip the check."""
    record = load_record("images", tag)
    if record is not None:
        record["verified_in"] = sandbox_id
        save_record("images", tag, record)
