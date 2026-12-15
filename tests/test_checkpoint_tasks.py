"""Tasks graded once on what the agent leaves behind (a model checkpoint): the judge settings, what
the run's container and its judge are given, the instruction, large snapshots sent in parts, and the
instance type that comes with them (one H100)."""

import hashlib
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from arx import runs
from arx.compose import compose_project
from arx.instances import choose_instance_type
from arx.judge.server import JudgeSettings, create_app
from arx.task import Task, load_task
from tests.test_judge_server import RUN, SUBMIT
from tests.test_task_and_compose import FIXTURE, make_plan

CHECKPOINT = """
[judge]
location = "modal"
final = "last"
agent_submits = false
submit_at_end = true
max_submission_gb = 40
compress = false
"""


def task_with(tmp_path: Path, judge: str, name: str = "task") -> Task:
    directory = tmp_path / name
    shutil.copytree(FIXTURE, directory)
    toml = directory / "task.toml"
    text = toml.read_text()
    start = text.find("[judge]")
    if start != -1:
        rest = text[start + 1 :]
        following = rest.find("\n[")
        text = text[:start] + (rest[following + 1 :] if following != -1 else "")
    toml.write_text(text + judge)
    return load_task(directory)


def test_checkpoint_settings_are_read(tmp_path: Path) -> None:
    judge = task_with(tmp_path, CHECKPOINT).judge

    assert (judge.agent_submits, judge.submit_at_end, judge.compress) == (False, True, False)
    assert (judge.final, judge.max_submission_gb) == ("last", 40.0)
    assert load_task(FIXTURE).judge.agent_submits is True


def test_a_task_nobody_submits_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs submit_at_end"):
        task_with(tmp_path, '\n[judge]\nlocation = "modal"\nagent_submits = false\n')
    tool = '\n[[tools]]\nname = "quick"\nkind = "evaluate"\ndescription = "a quick look"\n'
    with pytest.raises(ValueError, match="no judge token"):
        task_with(tmp_path, CHECKPOINT + tool, name="with-a-tool")


class CopyBox:
    """Takes the run directory as a box would, into a local folder."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def upload(self, source: Path, target: str) -> None:
        shutil.copytree(source, self.root / target.strip("/"))


def test_the_agent_holds_no_judge_token_when_it_never_submits(tmp_path: Path) -> None:
    def files(plan: runs.RunPlan, name: str) -> Path:
        box = CopyBox(tmp_path / name)
        runs.write_run_files(box, plan, {}, None, "Do it.", {"KEY": "v"}, None, "tok", "adm")
        return box.root / plan.run_dir.strip("/")

    checkpoint_plan = replace(make_plan(), task=task_with(tmp_path, CHECKPOINT))

    graded_at_end = files(checkpoint_plan, "end")
    assert "ARX_JUDGE_TOKEN" not in (graded_at_end / "secrets.env").read_text()
    token = graded_at_end / "secrets" / "judge_token"
    assert token.read_text() == "tok\n" and token.stat().st_mode & 0o777 == 0o600

    usual = files(make_plan(), "usual")
    assert "ARX_JUDGE_TOKEN=tok" in (usual / "secrets.env").read_text()
    assert not (usual / "secrets" / "judge_token").exists()


def test_the_run_and_its_judge_get_the_checkpoint_settings(tmp_path: Path) -> None:
    task = task_with(tmp_path, CHECKPOINT)
    plan = replace(make_plan(), task=task)
    services = compose_project(plan)["services"]
    main = services["main"]

    assert main["environment"]["ARX_COMPRESS"] == "0"
    assert main["environment"]["ARX_SUBMIT_AT_END"] == "1"
    assert not any(
        volume.endswith(("/usr/local/bin/submit:ro", "/usr/local/bin/choose:ro"))
        for volume in main["volumes"]
    )
    assert any(volume.endswith("/usr/local/bin/finish:ro") for volume in main["volumes"])

    on_box = task_with(tmp_path, CHECKPOINT.replace('"modal"', '"box"'), name="on-box")
    box_plan = replace(make_plan(), task=on_box)
    box_judge = compose_project(box_plan)["services"]["judge"]
    assert box_judge["environment"]["ARX_JUDGE_MAX_SUBMISSION_GB"] == "40.0"

    usual = compose_project(make_plan())["services"]["main"]
    assert usual["environment"]["ARX_COMPRESS"] == "1"
    assert any(volume.endswith("/usr/local/bin/submit:ro") for volume in usual["volumes"])


class PartsGrader:
    """Records what it was asked to grade: the snapshot's file or its parts."""

    def __init__(self) -> None:
        self.seen: dict[str, list[str]] = {}

    def start(self, record_dir: Path, env: dict[str, str] | None = None) -> str:
        parts = record_dir / "snapshot.parts"
        self.seen[record_dir.name] = (
            sorted(path.name for path in parts.iterdir()) if parts.is_dir() else []
        )
        return record_dir.name

    def check(self, record_dir: Path, handle: str) -> dict | None:
        return {"reward": {"public": 1.0, "private": 1.0, "valid": 1}}


def test_a_large_snapshot_arrives_in_parts(tmp_path: Path) -> None:
    settings = JudgeSettings(
        state_dir=tmp_path,
        submit_token="submit-token",
        admin_token="admin-token",
        max_submission_bytes=10,
    )
    grader = PartsGrader()
    with TestClient(create_app(settings, grader)) as client:
        upload = client.post("/uploads", params=RUN, headers=SUBMIT).json()["upload"]
        for part, chunk in enumerate((b"abcd", b"efgh")):
            sent = client.post(
                f"/uploads/{upload}",
                params={**RUN, "part": part},
                content=chunk,
                headers=SUBMIT,
            )
            assert sent.json() == {"part": part, "bytes": 4}
        digest = hashlib.sha256(b"abcdefgh").hexdigest()
        params = {**RUN, "label": "final", "upload": upload, "sha256": digest}
        record = client.post("/submit", params=params, headers=SUBMIT).json()
        for _ in range(50):
            if record["id"] in grader.seen:
                break
            time.sleep(0.1)

        assert grader.seen[record["id"]] == ["part-00000", "part-00001"]
        stored = json.loads((tmp_path / "r1" / "a1" / record["id"] / "record.json").read_text())
        assert (stored["sha256"], stored["size_bytes"]) == (digest, 8)
        assert not (tmp_path / ".uploads" / upload).exists()

        # The same snapshot again is a repeat, its upload cleared. Too large is refused, and so is
        # another run's agent writing into an upload.
        again = client.post("/uploads", params=RUN, headers=SUBMIT).json()["upload"]
        client.post(
            f"/uploads/{again}",
            params={**RUN, "part": 0},
            content=b"abcdefgh",
            headers=SUBMIT,
        )
        repeat = client.post("/submit", params={**params, "upload": again}, headers=SUBMIT).json()
        assert repeat["duplicate"] is True and not (tmp_path / ".uploads" / again).exists()

        large = client.post("/uploads", params=RUN, headers=SUBMIT).json()["upload"]
        client.post(
            f"/uploads/{large}",
            params={**RUN, "part": 0},
            content=b"x" * 11,
            headers=SUBMIT,
        )
        refused = client.post(
            "/submit",
            params={**params, "upload": large, "sha256": "0" * 64},
            headers=SUBMIT,
        )
        assert refused.status_code == 400
        other = {"run": "r1", "agent": "a2"}
        from_another_run = client.post(
            f"/uploads/{large}",
            params={**other, "part": 1},
            content=b"x",
            headers=SUBMIT,
        )
        assert from_another_run.status_code == 404
        unknown = client.post(
            "/uploads/not-an-id",
            params={**RUN, "part": 0},
            content=b"x",
            headers=SUBMIT,
        )
        assert unknown.status_code == 400


def test_one_h100_is_a_p5_4xlarge() -> None:
    assert choose_instance_type(1, "H100", 16, 128).name == "p5.4xlarge"
    assert choose_instance_type(8, "H100", 64, 512).name == "p5.48xlarge"
