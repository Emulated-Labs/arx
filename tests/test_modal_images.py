"""Task images Modal builds (modal_images.py): the image as Modal is asked to build it, and its
record kept by image id, so a rebuilt image is listed again and an unchanged one is not."""

from pathlib import Path

import pytest

from arx import modal_images
from arx.registry import load_image, manifest_path
from arx.settings import ModalSettings, Settings
from arx.task import load_task
from tests.test_task_and_compose import FIXTURE

SETTINGS = Settings(
    region="us-west-2", regions=(), disk_gb=200, modal_profile=None, modal=ModalSettings()
)


class FakeImage:
    """What image_definition asks of Modal, and an id that build() gives."""

    built_id = "im-1"

    def __init__(self, calls: dict) -> None:
        self.calls = calls

    def dockerfile_commands(self, commands: list[str]) -> "FakeImage":
        self.calls["commands"] = commands
        return self

    def build(self, app: object) -> None:
        self.object_id = FakeImage.built_id


@pytest.fixture
def fake_modal(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:
    import modal

    monkeypatch.setenv("ARX_HOME", str(tmp_path / "arx-home"))
    calls: dict = {"listed": 0}

    def from_dockerfile(path: Path, **options: object) -> FakeImage:
        calls["dockerfile"] = path
        calls["options"] = options
        return FakeImage(calls)

    def listed(image_id: str, app: object) -> str:
        calls["listed"] += 1
        return f"/app\tdir\t1777\t0:0\t0\t-\n/bin/su\tfile\t4755\t0:0\t1\t{image_id}\n"

    monkeypatch.setattr(modal.App, "lookup", lambda name, **options: "app")
    monkeypatch.setattr(modal.Image, "from_dockerfile", from_dockerfile)
    monkeypatch.setattr(modal_images, "listed_manifest", listed)
    monkeypatch.setattr(modal_images, "build_token", lambda dockerfile: None)
    return calls


def test_the_image_is_built_from_the_environment_with_its_entrypoint_cleared(
    fake_modal: dict,
) -> None:
    task = load_task(FIXTURE)
    built = modal_images.ensure_built_image(task, SETTINGS)

    assert fake_modal["dockerfile"] == task.environment_dir / "Dockerfile"
    assert fake_modal["options"] == {"context_dir": task.environment_dir, "secrets": []}
    assert fake_modal["commands"] == ["ENTRYPOINT []"]
    assert built.reference == "im-1" and built.tag.endswith("-modal")


def test_an_unchanged_image_is_listed_once_and_a_rebuilt_one_again(fake_modal: dict) -> None:
    task = load_task(FIXTURE)
    first = modal_images.ensure_built_image(task, SETTINGS)
    again = modal_images.ensure_built_image(task, SETTINGS)
    assert first == again and fake_modal["listed"] == 1

    FakeImage.built_id = "im-2"
    try:
        rebuilt = modal_images.ensure_built_image(task, SETTINGS)
    finally:
        FakeImage.built_id = "im-1"
    assert rebuilt.reference == "im-2" and fake_modal["listed"] == 2
    assert load_image(rebuilt.tag)["reference"] == "im-2"
    assert "im-2" in manifest_path(rebuilt.tag).read_text()


def test_the_build_secret_is_given_only_when_the_dockerfile_asks(
    fake_modal: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    import modal

    stored = []
    monkeypatch.setattr(modal_images, "build_token", lambda dockerfile: "hf_x")
    monkeypatch.setattr(modal_images, "store_build_secret", lambda s, token: stored.append(token))
    monkeypatch.setattr(modal.Secret, "from_name", lambda name: f"secret:{name}")

    modal_images.ensure_built_image(load_task(FIXTURE), SETTINGS)
    assert stored == ["hf_x"]
    assert fake_modal["options"]["secrets"] == ["secret:arx-hf-token"]
