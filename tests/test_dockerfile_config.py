"""An image's Env, User and WorkingDir from its Dockerfile, as Docker sets them (dockerfile_config).
The base image is a stand-in here; against real images and Docker's own configs it was checked on
every v1.1 task (all equal)."""

from pathlib import Path

import pytest

from arx.dockerfile_config import (
    dockerfile_config,
    image_reference,
    instructions,
    substitute,
)

BASES = {
    "python:3.12-slim@sha256:aaa": {
        "Env": ["PATH=/usr/local/bin:/usr/bin:/bin", "LANG=C.UTF-8", "PYTHON_VERSION=3.12.12"],
        "WorkingDir": "",
    },
    "nvidia/cuda:12.8.1-devel-ubuntu22.04@sha256:bbb": {
        "Env": ["PATH=/usr/local/cuda/bin:/usr/bin", "CUDA_VERSION=12.8.1"],
        "User": "",
        "WorkingDir": "/",
    },
}


def config(tmp_path: Path, text: str) -> dict:
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(text)
    return dockerfile_config(dockerfile, base=lambda reference: BASES[reference])


def test_env_is_set_in_place_or_added_and_substituted_from_before_the_instruction(
    tmp_path: Path,
) -> None:
    found = config(
        tmp_path,
        "FROM python:3.12-slim@sha256:aaa\n"
        'ENV PATH=/opt/venv/bin:$PATH VENV=/opt/venv TWO="two words"\n'
        "ENV OLD_FORM value with spaces\n"
        "ENV LANG=${LANG}-x SEEN=$VENV\n",
    )
    assert found["Env"] == [
        "PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin",
        "LANG=C.UTF-8-x",
        "PYTHON_VERSION=3.12.12",
        "VENV=/opt/venv",
        "TWO=two words",
        "OLD_FORM=value with spaces",
        "SEEN=/opt/venv",
    ]


def test_args_reach_from_and_the_stage_and_defaults_apply(tmp_path: Path) -> None:
    found = config(
        tmp_path,
        "ARG BASE_IMAGE=python:3.12-slim@sha256:aaa\n"
        "FROM ${BASE_IMAGE}\n"
        "ARG BASE_IMAGE\n"
        "ARG USER_NAME=agent\n"
        "ENV FROM_ARG=${BASE_IMAGE} MISSING=${NOPE:-fallback} SET=${USER_NAME:+yes}\n"
        "USER ${USER_NAME}\n",
    )
    assert "FROM_ARG=python:3.12-slim@sha256:aaa" in found["Env"]
    assert "MISSING=fallback" in found["Env"] and "SET=yes" in found["Env"]
    assert found["User"] == "agent"
    assert not any(line.startswith("USER_NAME=") for line in found["Env"]), "an ARG is no ENV"


def test_the_last_stage_counts_and_a_named_stage_is_inherited(tmp_path: Path) -> None:
    found = config(
        tmp_path,
        "FROM nvidia/cuda:12.8.1-devel-ubuntu22.04@sha256:bbb AS toolkit\n"
        "ENV ONLY_IN_TOOLKIT=1\n"
        "FROM python:3.12-slim@sha256:aaa AS base\n"
        "ENV IN_BASE=1\n"
        "WORKDIR /app\n"
        "FROM base AS sets\n"
        "ENV IN_SETS=1\n"
        "FROM base\n"
        "WORKDIR data\n",
    )
    assert "IN_BASE=1" in found["Env"]
    assert not any("ONLY_IN_TOOLKIT" in line or "IN_SETS" in line for line in found["Env"])
    assert found["WorkingDir"] == "/app/data"


def test_heredocs_continuations_and_comments_are_not_instructions(tmp_path: Path) -> None:
    found = config(
        tmp_path,
        "# syntax=docker/dockerfile:1\n"
        "FROM python:3.12-slim@sha256:aaa\n"
        "RUN apt-get update \\\n"
        "# a comment inside a continuation\n"
        "    && echo done\n"
        "RUN python - <<'PY'\n"
        "from torchvision.datasets import MNIST\n"
        "ENV NOT_AN_INSTRUCTION=1\n"
        "PY\n"
        "ENV AFTER=1\n",
    )
    assert "AFTER=1" in found["Env"]
    assert not any("NOT_AN_INSTRUCTION" in line for line in found["Env"])


def test_an_escaped_or_single_quoted_dollar_stays_literal(tmp_path: Path) -> None:
    assert substitute("\\$HOME and $HOME", {"HOME": "/root"}) == "$HOME and /root"
    found = config(
        tmp_path,
        "FROM python:3.12-slim@sha256:aaa\nENV A=\"x $LANG\" B='$LANG' C=\\$LANG\n",
    )
    assert found["Env"][-3:] == ["A=x C.UTF-8", "B=$LANG", "C=$LANG"]


def test_an_escape_directive_changes_the_continuation_character() -> None:
    parsed = instructions("# escape=`\nFROM scratch\nRUN a `\n  b\nENV X=1\n")
    assert [keyword for keyword, _ in parsed] == ["FROM", "RUN", "ENV"]
    assert parsed[1][1].split() == ["a", "b"]


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        ("python:3.12-slim", ("registry-1.docker.io", "library/python", "3.12-slim")),
        ("ubuntu", ("registry-1.docker.io", "library/ubuntu", "latest")),
        (
            "nvidia/cuda:12.8.1@sha256:bbb",
            ("registry-1.docker.io", "nvidia/cuda", "sha256:bbb"),
        ),
        ("ghcr.io/org/tool:1.0", ("ghcr.io", "org/tool", "1.0")),
        ("localhost:5000/img", ("localhost:5000", "img", "latest")),
    ],
)
def test_image_references_are_read_as_docker_pull_reads_them(
    reference: str, expected: tuple[str, str, str]
) -> None:
    assert image_reference(reference) == expected
