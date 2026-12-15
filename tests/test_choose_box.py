"""Where a run goes: the one option `--box`, its words (auto, new, local) and a box's name."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from arx import runs
from arx.box import LOCAL_BOX, LocalBox
from arx.cli import build_parser, run_request
from arx.ec2 import BoxInfo
from arx.runs import BOX_AUTO, BOX_NEW, BOX_WORDS, RunRequest, choose_box
from arx.task import load_task
from tests.test_task_and_compose import FIXTURE


def box_info(name: str, state: str = "running") -> BoxInfo:
    return BoxInfo(
        name=name,
        instance_id=f"i-{name}",
        instance_type="c7i.xlarge",
        state=state,
        public_ip="203.0.113.7",
        launched_at=datetime(2026, 1, 1, tzinfo=UTC),
        region="us-east-1",
    )


@pytest.fixture
def boxes(monkeypatch: pytest.MonkeyPatch) -> dict:
    """A stand-in for the clouds and the boxes' own state. `listed` is what they list, `busy` the
    boxes with a run going, `launched` the launches made and `connected` the boxes reached by
    name."""
    world = {"listed": [], "busy": set(), "launched": [], "connected": []}

    def connect(settings: object, name: str) -> str:
        if name not in {info.name for info in world["listed"]}:
            raise LookupError(f"no box named {name!r} in us-east-1")
        world["connected"].append(name)
        return name

    def launch(task: object, request: RunRequest, settings: object, gpus_needed: int) -> str:
        world["launched"].append(request.instance_type)
        return "a new box"

    monkeypatch.setattr(runs.clouds, "list_all_boxes", lambda settings: (world["listed"], {}))
    monkeypatch.setattr(runs, "connect_box", connect)
    monkeypatch.setattr(
        runs, "connect_box_info", lambda settings, info: connect(settings, info.name)
    )
    monkeypatch.setattr(runs, "launch_new_box", launch)
    monkeypatch.setattr(
        runs,
        "read_runs",
        lambda box: [{"status": "running"}] if box in world["busy"] else [],
    )
    monkeypatch.setattr(runs, "gpu_count", lambda box: 0)
    monkeypatch.setattr(runs, "gpus_in_use", lambda box_runs: [])
    return world


def choose(box: str = BOX_AUTO, instance_type: str | None = None) -> object:
    request = RunRequest(task_dir=FIXTURE, box=box, instance_type=instance_type)
    return choose_box(load_task(FIXTURE), request, settings=None)


def test_a_request_goes_to_auto_unless_it_says_otherwise() -> None:
    assert RunRequest(task_dir=FIXTURE).box == BOX_AUTO


def test_auto_shares_a_running_box_with_room(boxes: dict) -> None:
    boxes["listed"] = [
        box_info("box-off", state="stopped"),
        box_info("box-busy"),
        box_info("box-idle"),
    ]
    boxes["busy"] = {"box-busy"}

    assert choose() == "box-idle"
    assert boxes["launched"] == []


def test_auto_launches_a_box_when_none_has_room(boxes: dict) -> None:
    boxes["listed"] = [box_info("box-busy")]
    boxes["busy"] = {"box-busy"}

    assert choose() == "a new box"
    assert boxes["launched"] == [None]


def test_new_launches_a_box_without_looking_for_one_to_share(
    boxes: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boxes["listed"] = [box_info("box-idle")]
    monkeypatch.setattr(
        runs.clouds,
        "list_all_boxes",
        lambda settings: pytest.fail("looked for a box to share"),
    )

    assert choose(BOX_NEW, instance_type="g6e.xlarge") == "a new box"
    assert boxes["launched"] == ["g6e.xlarge"]
    assert boxes["connected"] == []


def test_a_name_is_the_box_of_that_name(boxes: dict) -> None:
    boxes["listed"] = [box_info("box-idle"), box_info("box-1a2b")]

    assert choose("box-1a2b") == "box-1a2b"
    assert boxes["launched"] == []


def test_local_is_this_machines_docker() -> None:
    assert isinstance(choose(LOCAL_BOX), LocalBox)


def test_a_name_no_box_has_is_refused_with_the_words(boxes: dict) -> None:
    with pytest.raises(LookupError) as refused:
        choose("own")

    message = str(refused.value)
    assert "no box named 'own'" in message
    assert all(word in message for word in BOX_WORDS)


@pytest.mark.parametrize("box", [LOCAL_BOX, "box-1a2b"])
def test_an_instance_type_is_refused_where_no_box_is_launched(boxes: dict, box: str) -> None:
    boxes["listed"] = [box_info("box-1a2b")]

    with pytest.raises(ValueError, match="--instance is for a box that arx launches"):
        choose(box, instance_type="g6e.xlarge")

    assert boxes["connected"] == [] and boxes["launched"] == []


def test_every_word_that_launches_is_a_word() -> None:
    assert set(runs.BOX_WORDS_THAT_LAUNCH) <= set(BOX_WORDS)
    assert LOCAL_BOX in BOX_WORDS and LOCAL_BOX not in runs.BOX_WORDS_THAT_LAUNCH


def test_the_command_line_takes_the_box_option() -> None:
    parser = build_parser()

    default = run_request(parser.parse_args(["run", "a-task"]), rollouts=1)
    new = run_request(parser.parse_args(["run", "a-task", "--box", "new"]), rollouts=1)
    named = run_request(parser.parse_args(["run", "a-task", "--box", "box-1a2b"]), rollouts=1)

    assert (default.box, new.box, named.box) == (BOX_AUTO, BOX_NEW, "box-1a2b")
    assert default.task_dir == Path("a-task")


def test_own_box_is_gone(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "a-task", "--own-box"])

    assert "unrecognized arguments: --own-box" in capsys.readouterr().err


def test_the_help_lists_every_word(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "--help"])

    shown = capsys.readouterr().out
    assert all(f"`{word}`" in shown for word in BOX_WORDS)
