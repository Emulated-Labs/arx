"""The judge container on a box: the judge server grading with Docker on the same box."""

from __future__ import annotations

import uvicorn

from arx.judge.docker_grader import DockerGrader
from arx.judge.server import JudgeSettings, create_app


def main() -> None:
    settings = JudgeSettings.from_env()
    grader = DockerGrader.from_env()
    app = create_app(settings, grader)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
