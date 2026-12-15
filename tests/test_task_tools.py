"""Task tools ([[tools]]): parsed from task.toml, served by the judge apart from submissions, put on
the agent's PATH and described in its instruction."""

import json
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from arx.compose import compose_project
from arx.judge.server import JudgeSettings, create_app
from arx.judges import modal_app_name
from arx.task import Task, TaskTool, ToolParam, load_task, tools_json
from tests.test_judge_server import ADMIN, RUN, SUBMIT, FakeGrader
from tests.test_task_and_compose import FIXTURE, make_plan

QUICK = """
[[tools]]
name = "quick"
kind = "evaluate"
description = "grade a 5 MB prefix of your codec"
budget = { calls = 2 }
max_parallel = 2

[tools.params.bytes]
type = "int"
min = 1000
max = 25000
default = 5000
description = "prefix length"
"""


def task_with(tmp_path: Path, tools: str) -> Task:
    directory = tmp_path / "task"
    shutil.copytree(FIXTURE, directory)
    toml = directory / "task.toml"
    toml.write_text(toml.read_text() + tools)
    return load_task(directory)


def judge_client(tmp_path: Path, tools: tuple[TaskTool, ...]) -> tuple[TestClient, FakeGrader]:
    settings = JudgeSettings(
        state_dir=tmp_path / "state",
        submit_token="submit-token",
        admin_token="admin-token",
        tools=tools,
    )
    grader = FakeGrader()
    return TestClient(create_app(settings, grader)), grader


def done(client: TestClient, call_id: str) -> dict:
    for _ in range(50):
        call = client.get(f"/tools/calls/{call_id}", params=RUN, headers=SUBMIT).json()
        if call["status"] in ("scored", "invalid", "failed"):
            return call
        time.sleep(0.1)
    raise AssertionError("never graded")


def quick_tool() -> TaskTool:
    return TaskTool(
        name="quick",
        kind="evaluate",
        description="grade a prefix",
        params=(ToolParam("bytes", "int", default=5000, minimum=1000, maximum=25000),),
        budget_calls=2,
        max_parallel=2,
    )


def test_task_reads_its_tools(tmp_path: Path) -> None:
    task = task_with(tmp_path, QUICK)

    (tool,) = task.tools
    assert (tool.name, tool.kind, tool.budget_calls, tool.max_parallel) == (
        "quick",
        "evaluate",
        2,
        2,
    )
    assert tool.resolve({}) == {"bytes": 5000}
    assert tool.resolve({"bytes": "8000"}) == {"bytes": 8000}
    assert load_task(FIXTURE).tools == ()


@pytest.mark.parametrize(
    ("tools", "message"),
    [
        ('[[tools]]\nname = "submit"\nkind = "evaluate"\ndescription = "x"\n', "not one of"),
        ('[[tools]]\nname = "quick"\nkind = "oracle"\ndescription = "x"\n', "kind must be"),
        ('[[tools]]\nname = "quick"\nkind = "evaluate"\n', "needs a description"),
        (
            '[[tools]]\nname = "quick"\nkind = "evaluate"\ndescription = "x"\n'
            'params = { bytes = { type = "int", min = 10, default = 1 } }\n',
            "at least 10",
        ),
    ],
)
def test_bad_tools_are_refused(tmp_path: Path, tools: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        task_with(tmp_path, "\n" + tools)


def test_options_are_checked() -> None:
    tool = quick_tool()

    for options, message in (
        ({"bytes": "5.5"}, "must be int"),
        ({"bytes": 10}, "at least 1000"),
        ({"size": 3}, "no option size"),
    ):
        with pytest.raises(ValueError, match=message):
            tool.resolve(options)


def test_a_call_is_graded_with_its_tool_and_options_and_never_counts(tmp_path: Path) -> None:
    client, grader = judge_client(tmp_path, (quick_tool(),))
    with client:
        params = {**RUN, "params": json.dumps({"bytes": 8000})}
        sent = client.post("/tools/quick", params=params, content=b"abcd", headers=SUBMIT).json()
        call = done(client, sent["id"])

        assert sent["id"] == "t0001" and sent["calls_left"] == 1
        assert call["public"] == 4.0 and "private" not in call
        assert call["tool"] == "quick" and call["params"] == {"bytes": 8000}
        assert grader.started["t0001"] == {
            "ARX_TOOL": "quick",
            "ARX_TOOL_PARAMS": '{"bytes": 8000}',
        }

        # A tool call is never a submission: not listed, not choosable, not in the records.
        assert client.get("/submissions", params=RUN, headers=SUBMIT).json()["submissions"] == []
        chosen = client.post("/choose", params={**RUN, "submission": "t0001"}, headers=SUBMIT)
        assert chosen.status_code == 404
        assert client.get("/submissions/t0001", params=RUN, headers=SUBMIT).status_code == 404
        everything = client.get("/records", params={"run": "r1"}, headers=ADMIN).json()
        assert everything["records"] == [] and everything["calls"][0]["id"] == "t0001"


def test_budget_options_and_duplicates(tmp_path: Path) -> None:
    client, _ = judge_client(tmp_path, (quick_tool(),))
    with client:

        def call(body: bytes, options: dict) -> Response:
            params = {**RUN, "params": json.dumps(options)}
            return client.post("/tools/quick", params=params, content=body, headers=SUBMIT)

        assert call(b"one", {"bytes": 10}).status_code == 400
        missing = client.post("/tools/missing", params=RUN, content=b"x", headers=SUBMIT)
        assert missing.status_code == 404
        first = call(b"one", {}).json()
        again = call(b"one", {}).json()
        assert again["duplicate"] is True and again["id"] == first["id"]
        assert call(b"one", {"bytes": 6000}).status_code == 200
        refused = call(b"two", {})
        assert refused.status_code == 429 and "all 2" in refused.json()["detail"]


def test_tool_calls_have_their_own_lane(tmp_path: Path) -> None:
    client, grader = judge_client(tmp_path, (quick_tool(),))
    with client:
        submitted = client.post("/submit", params=RUN, content=b"code", headers=SUBMIT).json()
        params = {**RUN, "params": "{}"}
        sent = client.post("/tools/quick", params=params, content=b"code!", headers=SUBMIT).json()
        done(client, sent["id"])

        assert submitted["id"] in grader.started and grader.started[submitted["id"]] is None
        assert sent["id"] in grader.started


def test_tools_reach_the_judge_the_agent_and_the_instruction(tmp_path: Path) -> None:
    task = task_with(tmp_path, QUICK)
    plan = make_plan()
    plan = type(plan)(**{**plan.__dict__, "task": task})
    services = compose_project(plan)["services"]

    assert json.loads(services["main"]["environment"]["ARX_TASK_TOOLS"])[0]["name"] == "quick"
    assert any(
        volume.endswith(":/usr/local/bin/quick:ro") for volume in services["main"]["volumes"]
    )
    assert services["judge"]["environment"]["ARX_JUDGE_TOOLS"] == tools_json(task)

    assert modal_app_name(task) != modal_app_name(load_task(FIXTURE))


def test_an_apostrophe_in_a_tools_text_travels_as_an_escape(tmp_path: Path) -> None:
    """A Modal judge's settings are baked into its images as ENV lines, and Modal's builder cannot
    read a value that holds an apostrophe, so the tools' JSON carries none and reads back whole."""
    described = QUICK.replace("a 5 MB prefix of your codec", "a prefix of the corpus's first part")
    task = task_with(tmp_path, described)

    carried = tools_json(task)

    assert "'" not in carried
    assert json.loads(carried)[0]["description"] == "grade a prefix of the corpus's first part"
