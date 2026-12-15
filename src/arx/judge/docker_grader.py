"""Grading on a box: a fresh `docker run` of the grading image per submission.

The judge container reaches the box's Docker through its socket, and the run directory is mounted
at the same path inside the judge as on the box, so the paths it hands to `docker run` are real
box paths. The grading container has no network and gets the GPUs set aside for grading, plus the
mounts arx asks for (the model repositories the task declares, each read-only at its place in the
cache, and none of another task's). The verifier's folder is the record's own `verifier/`, so
everything the grader wrote is on this disk when the grade ends, and stays there whether the grade
gave a reward or failed. Its report.json is also kept beside the record (grading.keep_report), and
the record notes what the folder holds (grading.keep_verifier).
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from arx.judge.grading import GradeError, grade_result, keep_report, keep_verifier, snapshot_in


def image_user(image: str) -> str | None:
    """The image's USER, which Harbor runs the verifier as when [verifier].user is not set."""
    result = subprocess.run(
        ["docker", "image", "inspect", "-f", "{{.Config.User}}", image],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() or None


@dataclass(frozen=True)
class DockerGrader:
    image: str
    grade_script: str
    gpus: tuple[str, ...] = ()
    cpus: float | None = None
    memory_mb: int | None = None
    user: str | None = None
    env: tuple[tuple[str, str], ...] = ()
    tests_dir: str | None = None
    mounts: tuple[str, ...] = ()

    @classmethod
    def from_env(cls) -> DockerGrader:
        env = os.environ
        gpus = env.get("ARX_GRADER_GPUS", "")
        return cls(
            image=env["ARX_GRADER_IMAGE"],
            grade_script=env["ARX_GRADE_SCRIPT"],
            gpus=tuple(gpu for gpu in gpus.split(",") if gpu),
            cpus=float(env["ARX_GRADER_CPUS"]) if env.get("ARX_GRADER_CPUS") else None,
            memory_mb=int(env["ARX_GRADER_MEMORY_MB"]) if env.get("ARX_GRADER_MEMORY_MB") else None,
            user=env.get("ARX_GRADER_USER") or image_user(env["ARX_GRADER_IMAGE"]),
            env=tuple(json.loads(env.get("ARX_VERIFIER_ENV", "{}")).items()),
            tests_dir=env.get("ARX_TESTS_DIR") or None,
            mounts=tuple(json.loads(env.get("ARX_GRADER_MOUNTS", "[]"))),
        )

    def container_name(self, record_dir: Path) -> str:
        submission_id, agent, run = record_dir.parts[-1], record_dir.parts[-2], record_dir.parts[-3]
        return f"arx-grade-{run}-{agent}-{submission_id}"

    def start(self, record_dir: Path, env: dict[str, str] | None = None) -> str:
        """Start the grade as a detached container named for its record, so the name is the
        handle and a judge that restarts finds the grade again."""
        name = self.container_name(record_dir)
        snapshot = snapshot_in(record_dir)
        verifier_dir = record_dir / "verifier"
        verifier_dir.mkdir(exist_ok=True)

        # Open here so that a verifier under an account of its own can write through the mount.
        # The grade script closes it to root alone before a root verifier starts.
        verifier_dir.chmod(0o777)
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)

        command = [
            "docker",
            "run",
            "-d",
            "--name",
            name,
            "--network",
            "none",
            "-v",
            f"{snapshot}:/arx/{snapshot.name}:ro",
            "-e",
            f"ARX_SNAPSHOT=/arx/{snapshot.name}",
            "-v",
            f"{self.grade_script}:/arx/grade.sh:ro",
            "-v",
            f"{verifier_dir}:/logs/verifier",
        ]
        if self.tests_dir:
            command += ["-v", f"{self.tests_dir}:/tests:ro"]
        for mount in self.mounts:
            command += ["-v", mount]
        if self.gpus:
            command += ["--gpus", f'"device={",".join(self.gpus)}"']
        if self.cpus:
            command += ["--cpus", str(self.cpus)]
        if self.memory_mb:
            command += ["--memory", f"{self.memory_mb}m"]
        command += ["--user", "0", "-e", f"ARX_VERIFIER_USER={self.user or 'root'}"]
        for key, value in [*self.env, *(env or {}).items()]:
            command += ["-e", f"{key}={value}"]
        command += [self.image, "bash", "/arx/grade.sh"]

        subprocess.run(command, check=True, capture_output=True, text=True)
        return name

    def check(self, record_dir: Path, handle: str) -> dict | None:
        """None while the container runs; once it has exited, its reward and log, with the
        container removed, the grader's report kept beside the record and both noted in the
        result. A grade with no reward raises with the two notes (GradeError.kept)."""
        inspection = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Status}}", handle],
            capture_output=True,
            text=True,
        )
        if inspection.returncode != 0:
            raise GradeError("the grading container disappeared")
        if inspection.stdout.strip() in ("created", "running", "restarting"):
            return None

        logs = subprocess.run(["docker", "logs", handle], capture_output=True, text=True)
        subprocess.run(["docker", "rm", "-f", handle], capture_output=True)
        verifier_dir = record_dir / "verifier"

        # A root verifier keeps this folder to itself while it grades (the grade script). The
        # grade is over and its container is gone, so the folder is opened to be read again:
        # `arx pull` copies a run's folder as the box's user, and stops at one it cannot enter.
        verifier_dir.chmod(0o755)
        kept = {
            "report": keep_report(record_dir, verifier_dir),
            "verifier": keep_verifier(verifier_dir),
        }

        try:
            result = grade_result(verifier_dir, logs.stdout + logs.stderr)
        except GradeError as error:
            raise GradeError(str(error), kept=kept) from None
        return {**result, **kept}

    def cancel(self, record_dir: Path, handle: str) -> None:
        """Stop the grade by removing its container."""
        subprocess.run(["docker", "rm", "-f", handle], capture_output=True)
