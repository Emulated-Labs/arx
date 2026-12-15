"""Task images Modal builds itself, for runs in Modal sandboxes with `[modal] image_source =
"build"` (the default), so a Modal run needs no AWS account, registry or build box.

    build      modal.Image.from_dockerfile with the task's environment/ as the context, as
               `docker build <environment>` builds it on a box, with the build secret hf_token
               only when the Dockerfile asks for it (as the Modal judge builds a grading image),
               and the image's own entrypoint cleared (IMAGE_SETUP). Modal keeps the image by its
               content, so a task whose environment has not changed is not built again
    identity   a run starts from the built image by its id (im-...), which names one set of bytes
               as a digest does, and records it
    settings   the image's own Env, User and WorkingDir, which Modal does not show for an image it
               builds, computed from the Dockerfile as Docker sets them (dockerfile_config.py)
    files      the image's content manifest (content_manifest.py), listed once per image id in a
               CPU sandbox of the image, which keeps every file as built (the build box's role
               for a registry image): each run's sandbox restores the setuid, setgid and sticky
               bits from it and is checked against it once, as for a registry image

The image's record and manifest live with a registry image's (~/.config/arx/images/<tag>.json
and .manifest, registry.save_image), under the tag `<task>-<environment hash>-modal`. A record
whose image id differs from the one Modal now gives (Modal built the image again) is replaced, and
the new image's files are listed again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from arx.judges import store_build_secret
from arx.models import MODAL_BUILD_SECRET, build_token
from arx.registry import MANIFEST_SCRIPT, image_tag, load_image, save_image
from arx.settings import Settings
from arx.task import Task

if TYPE_CHECKING:
    import modal

# Dockerfile lines added to the task's image: no ENTRYPOINT, so a run's command is the sandbox's
# first process, as compose's entrypoint is the main container's on EC2. An image's own entrypoint
# (a service it starts, say) runs on neither; a task starts what it needs itself.
IMAGE_SETUP = ("ENTRYPOINT []",)

# How long the manifest sandbox may take: listing and hashing every file of a large image.
MANIFEST_SECONDS = 3600


@dataclass(frozen=True)
class BuiltImage:
    """A task image Modal built: its record's tag and its Modal image id."""

    tag: str
    image_id: str

    @property
    def reference(self) -> str:
        """What a run is started from and records: the image id."""
        return self.image_id


def built_tag(task: Task) -> str:
    """The record's tag: the registry tag (task name and environment hash) marked as Modal's."""
    return f"{image_tag(task)}-modal"


def image_definition(task: Task, settings: Settings) -> modal.Image:
    """The task's image as Modal builds it (the module's docstring)."""
    import modal

    dockerfile = task.environment_dir / "Dockerfile"
    secrets = []
    token = build_token(dockerfile)
    if token:
        store_build_secret(settings, token)
        secrets.append(modal.Secret.from_name(MODAL_BUILD_SECRET))
    image = modal.Image.from_dockerfile(
        dockerfile,
        context_dir=task.environment_dir,
        secrets=secrets,
    )
    return image.dockerfile_commands(list(IMAGE_SETUP))


def listed_manifest(image_id: str, app: modal.App) -> str:
    """content_manifest.py's listing of the image, in a CPU sandbox of it with no network, run as
    root with the image's python3. The script is put under /tmp, which the listing leaves out."""
    import modal

    sandbox = modal.Sandbox.create(
        "python3",
        "-I",
        "-c",
        MANIFEST_SCRIPT.read_text(),
        app=app,
        image=modal.Image.from_id(image_id),
        block_network=True,
        timeout=MANIFEST_SECONDS,
        cpu=2,
        memory=4096,
    )
    sandbox.wait()
    if sandbox.returncode != 0:
        raise RuntimeError(
            f"listing the files of {image_id} failed ({sandbox.returncode}): "
            f"{sandbox.stderr.read()[-1000:]}"
        )
    return sandbox.stdout.read()


def ensure_built_image(task: Task, settings: Settings) -> BuiltImage:
    """The task's image built on Modal (or found built), with its manifest on this machine."""
    import modal

    app = modal.App.lookup(settings.modal.app, create_if_missing=True)
    print(f"{task.name}: building its image on Modal (once per environment; Modal keeps it)")
    image = image_definition(task, settings)
    image.build(app)
    built = BuiltImage(built_tag(task), image.object_id)

    record = load_image(built.tag)
    if record is not None and record["reference"] == built.image_id:
        return built
    if record is not None:
        print(
            f"{built.tag}: Modal built the image again ({record['reference']} is now "
            f"{built.image_id}), so its files are listed again"
        )
    print(f"{built.tag}: listing the image's files (once per image)")
    save_image(built, listed_manifest(built.image_id, app))
    return built
