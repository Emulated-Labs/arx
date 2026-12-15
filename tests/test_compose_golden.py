"""EC2 runs' compose files, byte for byte as they were before the Modal backend shared compose.py's
rules (main_environment, command_links): the EC2 path must not change. The golden files were
written by the compose.py of commit 0eca6c6; regenerate them only for a change to EC2 runs that is
meant (`ARX_WRITE_GOLDEN=1 pytest tests/test_compose_golden.py`)."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from arx.compose import RunPlan, compose_text
from arx.task import load_task
from tests.test_task_and_compose import make_plan

GOLDEN = Path(__file__).parent / "fixtures" / "compose_golden"


def every_branch_plan() -> RunPlan:
    """A claude-code run of the golden task: a Modal judge, a GPU, a model, a tool, a workdir."""
    task = load_task(GOLDEN / "task")
    return RunPlan(
        run="compose-golden-1121-0000-abcd",
        agent="a1",
        task=task,
        box_name="box-abcd",
        run_dir="/srv/arx/runs/compose-golden-1121-0000-abcd",
        task_dir="/srv/arx/tasks/compose-golden-0123-4567",
        environment_image="arx-compose-golden-environment:0123",
        agent_kind="claude-code",
        model="claude-opus-5-5",
        agent_user="agent",
        budget_seconds=3600,
        agent_gpus=(2,),
        cpus=16.0,
        memory_mb=131072,
        network_mode=task.agent_network_mode,
        allowed_hosts=("api.anthropic.com", "judge.example.modal.run"),
        judge_url="https://judge.example.modal.run",
        agent_tools="/srv/arx/tools/agents/claude-code-0123456789ab",
        agent_env={"DISABLE_AUTOUPDATER": "1", "IS_SANDBOX": "1"},
        models_dir="/srv/arx/models/hf",
    )


PLANS = {
    "box-judge-oracle": lambda: make_plan(),
    "box-judge-agent-gpu": lambda: make_plan("claude-code", agent_gpus=(0, 1)),
    "modal-judge-every-branch": every_branch_plan,
    "public-network": lambda: replace(every_branch_plan(), network_mode="public"),
    "no-limits": lambda: replace(make_plan(), cpus=None, memory_mb=None),
}


@pytest.mark.parametrize("name", sorted(PLANS))
def test_ec2_compose_is_unchanged(name: str) -> None:
    path = GOLDEN / f"{name}.json"
    text = compose_text(PLANS[name]())
    if os.environ.get("ARX_WRITE_GOLDEN") == "1":
        path.write_text(text)
    assert text == path.read_text()
