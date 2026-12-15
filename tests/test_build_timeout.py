import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from arx import images
from arx.box import LocalBox
from arx.task import load_task
from tests.test_task_and_compose import FIXTURE


def task_with(tmp_path: Path, line: str) -> Path:
    """The fixture task with one more line in its [environment] table."""
    directory = tmp_path / "task"
    shutil.copytree(FIXTURE, directory)
    config = directory / "task.toml"
    config.write_text(config.read_text().replace("[environment]\n", f"[environment]\n{line}\n", 1))
    return directory


class Build:
    """Stands in for `docker build` on the box: keeps the command, and ends as `returncode`."""

    def __init__(self, returncode: int = 0) -> None:
        self.returncode = returncode
        self.command = ""

    def run(self, argv: list[str], check: bool) -> SimpleNamespace:
        self.command = argv[-1]
        if self.returncode:
            raise subprocess.CalledProcessError(self.returncode, argv)
        return SimpleNamespace(returncode=0)


def build(monkeypatch: pytest.MonkeyPatch, returncode: int, timeout_sec: float | None) -> Build:
    fake = Build(returncode)
    monkeypatch.setattr(
        images,
        "subprocess",
        SimpleNamespace(run=fake.run, CalledProcessError=subprocess.CalledProcessError),
    )
    monkeypatch.setattr(images, "image_exists", lambda box, image: False)
    images.build_image(LocalBox(), "arx-t-environment:abc", "/box/context", None, timeout_sec)
    return fake


def test_a_task_names_how_long_its_images_may_take_to_build(tmp_path: Path) -> None:
    assert load_task(FIXTURE).build_timeout_sec is None
    assert load_task(task_with(tmp_path, "build_timeout_sec = 3600")).build_timeout_sec == 3600.0


@pytest.mark.parametrize("value", ["0", "-5", '"an hour"', "true"])
def test_a_build_limit_that_is_not_a_number_of_seconds_is_refused(
    tmp_path: Path, value: str
) -> None:
    with pytest.raises(ValueError, match="build_timeout_sec must be a number of seconds"):
        load_task(task_with(tmp_path, f"build_timeout_sec = {value}"))


def test_a_build_is_stopped_on_the_box_at_the_tasks_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ARX_HOME", str(tmp_path))

    assert build(monkeypatch, 0, None).command.startswith("docker build ")
    limited = build(monkeypatch, 0, 3600.0).command
    assert limited.startswith("timeout --kill-after=30 3600 docker build ")

    with pytest.raises(RuntimeError, match=r"longer than the task's build_timeout_sec \(3600 s\)"):
        build(monkeypatch, images.TIMED_OUT, 3600.0)

    # Any other failure is the build's own, and so is a 124 of a build with no limit.
    with pytest.raises(subprocess.CalledProcessError):
        build(monkeypatch, 1, 3600.0)
    with pytest.raises(subprocess.CalledProcessError):
        build(monkeypatch, images.TIMED_OUT, None)
