"""Reads that must not hang: a command on a box gives up after its timeout, and a box that
cannot be read still lists, marked unreachable, with its runs from the local records."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from arx import clouds, ec2, listing
from arx.box import LocalBox
from arx.settings import Settings


def test_a_box_command_gives_up_after_its_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARX_HOME", str(tmp_path))

    with pytest.raises(RuntimeError, match="timed out"):
        LocalBox().run("sleep 5", timeout=0.3)


def test_an_unreachable_box_still_lists_with_the_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARX_HOME", str(tmp_path))
    now = datetime.now(UTC)
    boxes = [
        ec2.BoxInfo("box-a", "i-a", "g6e.2xlarge", "running", "10.0.0.1", now, "us-west-2"),
        ec2.BoxInfo("box-b", "i-b", "m7i.large", "stopped", None, now, "us-west-2"),
    ]
    monkeypatch.setattr(ec2, "list_boxes", lambda region, timeout=None: boxes)
    monkeypatch.setattr(ec2, "allow_this_machine", lambda region: "sg-1")
    monkeypatch.setattr(listing, "deployed_apps", lambda settings: [])

    def unreachable(box: object, timeout: float | None = None) -> list:
        raise RuntimeError("ssh: connect to host 10.0.0.1 port 22: Operation timed out")

    monkeypatch.setattr(listing, "read_runs", unreachable)
    settings = Settings(region="us-west-2")

    state = listing.gather(settings, timeout=5)

    rows = {row["box"]: row for row in state["boxes"]}
    assert rows["box-a"]["reachable"] is False
    assert "timed out" in rows["box-a"]["error"]
    assert rows["box-b"]["reachable"] is None


def test_boxes_list_from_every_region_and_one_out_of_reach_hides_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARX_HOME", str(tmp_path))
    now = datetime.now(UTC)
    for region in ("us-east-1", "us-west-2", "eu-west-1"):
        (tmp_path / "ssh").mkdir(mode=0o700, exist_ok=True)
        (tmp_path / "ssh" / f"arx-{region}.pem").write_text("key")
    boxes = {
        "us-west-2": [
            ec2.BoxInfo("box-w", "i-w", "m7i.large", "running", "10.0.0.1", now, "us-west-2"),
        ],
        "us-east-1": [
            ec2.BoxInfo("box-e", "i-e", "m7i.large", "stopped", None, now, "us-east-1"),
        ],
    }

    def list_boxes(region: str, timeout: float | None = None) -> list[ec2.BoxInfo]:
        if region == "eu-west-1":
            raise RuntimeError("Could not connect to the endpoint URL")
        return boxes[region]

    allowed: list[str] = []
    monkeypatch.setattr(ec2, "list_boxes", list_boxes)
    monkeypatch.setattr(ec2, "allow_this_machine", allowed.append)
    monkeypatch.setattr(listing, "deployed_apps", lambda settings: [])
    monkeypatch.setattr(listing, "read_runs", lambda box, timeout=None: [])
    settings = Settings(region="us-west-2")

    state = listing.gather(settings, timeout=5)

    assert state["regions"] == ["us-west-2", "eu-west-1", "us-east-1"]
    assert {row["box"]: row["region"] for row in state["boxes"]} == {
        "box-w": "us-west-2",
        "box-e": "us-east-1",
    }
    assert "endpoint" in state["region_errors"]["eu-west-1"]
    assert allowed == ["us-west-2"]
    assert clouds.find_box(settings, "box-e").region == "us-east-1"
    with pytest.raises(RuntimeError, match="AWS eu-west-1 could not be listed"):
        clouds.find_box(settings, "box-missing")
