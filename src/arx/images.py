"""Getting a task onto a box: sync its files, build its images, install the agent's CLI.

Images are tagged with the content hash of what they are built from, so an unchanged task is not
rebuilt and two task versions can sit side by side on one box.
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

from arx.agents import Agent
from arx.box import Box
from arx.judges import RESULTS_PATH, TASK_PATH, judge_code_hash
from arx.models import BUILD_SECRET, build_token
from arx.task import Task

PACKAGE_DIR = Path(__file__).parent

# Where an adapter's install script runs: a plain image, so what it installs runs in any image.
INSTALL_IMAGE = "ubuntu:24.04"

# What `timeout` exits with when it stopped its command, and how long it then waits for the
# command to end before it kills it.
TIMED_OUT = 124
STOP_GRACE_SECONDS = 30


def sync_task(box: Box, task: Task) -> str:
    remote = f"{box.root}/tasks/{task.name}-{task.environment_hash}-{task.tests_hash}"
    box.upload(task.directory, remote)
    return remote


def image_exists(box: Box, image: str) -> bool:
    return box.run(f"docker image inspect {shlex.quote(image)}", check=False).returncode == 0


def write_secret_file(box: Box, secret: str) -> str:
    """A new file on the box holding `secret`, which only the box's user can read (the docker
    client reads it as that user). The secret goes in on stdin, never on a command line."""
    tools = shlex.quote(f"{box.root}/tools")
    command = (
        f"mkdir -p {tools} && umask 077 && path=$(mktemp {tools}/build-secret.XXXXXX) "
        '&& cat > "$path" && echo "$path"'
    )
    return box.run(command, input_text=secret).stdout.strip()


def build_image(
    box: Box,
    image: str,
    context: str,
    dockerfile: Path | None = None,
    timeout_sec: float | None = None,
) -> str:
    """Build `image` from a directory on the box, unless it is already there. Output is shown.
    When `dockerfile` (the context's, on this machine) asks for the build secret hf_token, this
    machine's Hugging Face token reaches the build that way, from a file removed when the build
    ends, however it ends: never a build argument, a layer or a line of output.

    A build that runs past `timeout_sec` is stopped on the box and refused. Docker has no limit
    of its own, and a step that waits on something a build does not have never ends: a TPU
    framework asked for its devices waits on chips and settings only a run is given (tpu.py)."""
    if image_exists(box, image):
        return image
    print(f"building {image}")
    token = build_token(dockerfile) if dockerfile else None
    secret_file = write_secret_file(box, token) if token else None
    secret_flag = (
        f"--secret id={BUILD_SECRET},src={shlex.quote(secret_file)} " if secret_file else ""
    )
    build = f"docker build {secret_flag}-t {shlex.quote(image)} {shlex.quote(context)}"
    if timeout_sec:
        # On the box, so that it is the build that stops: the docker client ends it when told to.
        build = f"timeout --kill-after={STOP_GRACE_SECONDS} {timeout_sec:.0f} {build}"
    try:
        subprocess.run(box.command_argv(build), check=True)
    except subprocess.CalledProcessError as error:
        if not timeout_sec or error.returncode != TIMED_OUT:
            raise
        raise RuntimeError(
            f"building {image} took longer than the task's build_timeout_sec "
            f"({timeout_sec:.0f} s) and was stopped. A step that never ends is often one waiting "
            "on what a build does not have, such as a TPU framework asked for its devices"
        ) from None
    finally:
        if secret_file:
            box.run(f"rm -f {shlex.quote(secret_file)}", check=False)
    return image


def build_task_images(box: Box, task: Task, remote_task_dir: str) -> tuple[str, str | None]:
    """The environment image, and the image that grades when grading happens on this box (tests/
    has its own, or the environment). A Modal judge builds its grading image on Modal instead."""
    environment_image = build_image(
        box,
        f"arx-{task.name}-environment:{task.environment_hash}",
        f"{remote_task_dir}/environment",
        task.environment_dir / "Dockerfile",
        task.build_timeout_sec,
    )
    if task.judge.location != "box":
        return environment_image, None
    if not task.tests_have_own_image:
        return environment_image, environment_image
    grading_image = build_image(
        box,
        f"arx-{task.name}-tests:{task.tests_hash}",
        f"{remote_task_dir}/tests",
        task.tests_dir / "Dockerfile",
        task.build_timeout_sec,
    )
    return environment_image, grading_image


def build_judge_image(box: Box) -> str:
    """The box judge: the judge server and a Docker client, built from this package's judge code."""
    image = f"arx-judge:{judge_code_hash()}"
    if image_exists(box, image):
        return image

    with tempfile.TemporaryDirectory() as temporary:
        context = Path(temporary)
        shutil.copy(PACKAGE_DIR / "box_files" / "judge.Dockerfile", context / "Dockerfile")
        (context / "arx").mkdir()
        (context / "arx" / "__init__.py").write_text("")
        shutil.copytree(
            PACKAGE_DIR / "judge",
            context / "arx" / "judge",
            ignore=shutil.ignore_patterns("__pycache__", "modal_app.py"),
        )

        # The server reads the result rules (results.py), which read the judge settings (task.py).
        for module in (RESULTS_PATH, TASK_PATH):
            shutil.copy(module, context / "arx" / module.name)
        remote = f"{box.root}/tools/judge-build"
        box.upload(context, remote)
    return build_image(box, image, remote)


def image_user(box: Box, image: str) -> str | None:
    """The USER an image runs as, which Harbor uses when a task names no [agent].user."""
    result = box.run(f"docker image inspect -f '{{{{.Config.User}}}}' {shlex.quote(image)}")
    return result.stdout.strip() or None


def install_agent(box: Box, agent: Agent) -> str:
    """The agent's CLI on the box, installed once per version of its adapter's install script in a
    throwaway container, so any task image can run it without the task knowing about the agent.
    Returns the folder it is in, which runs mount read-only at /arx/tools."""
    tools = f"{box.root}/tools/agents/{agent.tools_name}"
    if box.run(f"test -f {shlex.quote(tools)}/VERSION", check=False).returncode == 0:
        return tools

    print(f"installing {agent.title} on {box.name}")
    staging = f"{tools}.partial"
    box.run(f"rm -rf {shlex.quote(staging)}")
    box.upload(agent.directory, f"{staging}/.adapter")

    # The install runs as root; what it leaves is handed back to the box's user.
    owner = box.run("echo $(id -u):$(id -g)").stdout.strip()
    script = shlex.quote(f"bash /out/.adapter/install && chown -R {owner} /out")
    box.run(f"docker run --rm -v {shlex.quote(staging)}:/out {INSTALL_IMAGE} bash -c {script}")
    box.run(
        f"rm -rf {shlex.quote(staging)}/.adapter {shlex.quote(tools)} "
        f"&& mv {shlex.quote(staging)} {shlex.quote(tools)}"
    )
    return tools


def agent_version(box: Box, tools: str) -> str:
    """What the installed CLI reported as its version when it was installed."""
    return box.run(f"cat {shlex.quote(tools)}/VERSION").stdout.strip()
