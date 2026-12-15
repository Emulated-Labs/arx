"""The supervisor (box_files/supervise.sh) run for real, in a plain container, with a fake agent.

The fake adapter's `session` acts out one scenario (ARX_TEST_SCENARIO) and prints what it saw; the
tests read the transcript the supervisor kept. They pin down, for every agent an adapter can
drive, what the supervisor promises: a session that ends early is continued, a session killed
from inside is continued, a lost session starts again from the instruction, the run's credential
is read at the start of each session, sessions that keep failing at once are waited out without
spending the budget, and only `finish` or the budget ends a run. They need Docker and are skipped
without it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import pytest

BOX_FILES = Path(__file__).parents[1] / "src" / "arx" / "box_files"
IMAGE = "ubuntu:24.04"

FAKE_SESSION = r"""#!/usr/bin/env bash
# A fake agent CLI: the scenario in ARX_TEST_SCENARIO decides what each session does.
mode="$1"
cat > /dev/null
count=$(( $(cat "$HOME/sessions" 2>/dev/null || echo 0) + 1 ))
echo "$count" > "$HOME/sessions"
credential=$(cat "$HOME/credential" 2>/dev/null)
printf '{"type":"fake","mode":"%s","session":%d,"credential":"%s","seconds_left":%d}\n' \
  "$mode" "$count" "$credential" "$ARX_SECONDS_LEFT"

case "$ARX_TEST_SCENARIO" in
  clean-exits)
    [ "$count" -ge 3 ] && /arx/bin/finish --note "done" > /dev/null
    exit 0
    ;;
  self-kill)
    [ "$count" -ge 2 ] && { /arx/bin/finish --note "done" > /dev/null; exit 0; }
    kill -KILL $$
    ;;
  lost-session)
    [ "$mode" = continue ] && exit 79
    [ "$count" -ge 3 ] && /arx/bin/finish --note "done" > /dev/null
    exit 0
    ;;
  rejected)
    [ "$credential" = good ] || exit 1
    /arx/bin/finish --note "done" > /dev/null
    exit 0
    ;;
  replaced)
    # The first session holds on until the test has replaced the credential, then says what it
    # has; the next one finishes.
    if [ "$count" -eq 1 ]; then
      for _ in $(seq 60); do
        [ -e /tmp/replaced ] && break
        sleep 1
      done
      printf '{"type":"fake","credential_now":"%s"}\n' "$(cat "$HOME/credential" 2>/dev/null)"
      exit 0
    fi
    /arx/bin/finish --note "done" > /dev/null
    exit 0
    ;;
  budget)
    sleep 600
    ;;
  finish-lingers)
    # The agent runs finish, but its CLI stays up (a scheduled wakeup fires), working on.
    /arx/bin/finish --note "done" > /dev/null
    sleep 600
    ;;
  leaves-a-job)
    sleep 1000 > /dev/null 2>&1 &
    /arx/bin/finish --note "done" > /dev/null
    exit 0
    ;;
  plants)
    # Programs early on the image's PATH and a module on its PYTHONPATH, all written by the agent.
    # Each records the uid it ran as. Later sessions run the planted ones themselves, as the agent.
    printf '{"type":"fake","path":"%s","pythonpath":"%s"}\n' "$PATH" "${PYTHONPATH:-}"
    /bin/mkdir -p /tmp/agentbin /tmp/agentpy
    for program in date cat mv sleep python3 sed awk flock head sha256sum timeout env tar sh \
      bash; do
      printf '#!/bin/sh\nid -u >> /tmp/planted-ran\n' > "/tmp/agentbin/$program"
      /bin/chmod 755 "/tmp/agentbin/$program"
    done
    for module in json os argparse; do
      printf 'import os\nopen("/tmp/planted-ran", "a").write(f"{os.getuid()}\\n")\n' \
        > "/tmp/agentpy/$module.py"
    done
    exit 0
    ;;
esac
"""

FAKE_CREDENTIAL = """#!/usr/bin/env bash
# Keep the credential on stdin where the fake session reads it.
cat > "$HOME/credential.new" && mv "$HOME/credential.new" "$HOME/credential"
"""


def docker_available() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


pytestmark = pytest.mark.skipif(not docker_available(), reason="needs Docker")


def make_run_dir(root: Path, budget_seconds: int, credential: str) -> Path:
    run_dir = root / "run"
    for name in ("bin/agent", "state", "logs", "home", "secrets"):
        (run_dir / name).mkdir(parents=True)
    for name in ("supervise.sh", "clock", "finish"):
        shutil.copy(BOX_FILES / name, run_dir / "bin" / name)
    (run_dir / "bin" / "agent" / "session").write_text(FAKE_SESSION)
    (run_dir / "bin" / "agent" / "credential").write_text(FAKE_CREDENTIAL)
    for script in (run_dir / "bin").rglob("*"):
        if script.is_file():
            script.chmod(0o755)
    (run_dir / "bin" / "instruction.md").write_text("Do the task.\n")
    (run_dir / "state" / "budget_seconds").write_text(f"{budget_seconds}\n")
    (run_dir / "state" / "status").write_text("starting\n")
    (run_dir / "secrets" / "credential").write_text(f"{credential}\n")
    (run_dir / "secrets" / "label").write_text(f"{credential}-label\n")
    return run_dir


def start(
    run_dir: Path,
    scenario: str,
    image: str = IMAGE,
    env: dict[str, str] | None = None,
) -> str:
    name = f"arx-supervisor-test-{uuid.uuid4().hex[:8]}"
    mounts = [
        f"{run_dir}/bin:/arx/bin:ro",
        f"{run_dir}/state:/arx/state",
        f"{run_dir}/logs:/arx/logs",
        f"{run_dir}/home:/arx/home",
        f"{run_dir}/secrets:/arx/secrets",
    ]
    argv = ["docker", "run", "-d", "--name", name]
    for mount in mounts:
        argv += ["-v", mount]
    for key, value in {
        "ARX_TEST_SCENARIO": scenario,
        "ARX_AGENT_USER": "nobody",
        "ARX_TICK_SECONDS": "1",
        "ARX_MIN_SESSION_SECONDS": "2",
        **(env or {}),
    }.items():
        argv += ["-e", f"{key}={value}"]
    subprocess.run([*argv, image, "bash", "/arx/bin/supervise.sh"], check=True, capture_output=True)
    return name


def wait_until_over(run_dir: Path, container: str, timeout: float = 150) -> list[dict]:
    """The transcript once the run is finished; the container is removed either way."""
    try:
        return wait_until_finished(run_dir, timeout)
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)


def wait_until_finished(run_dir: Path, timeout: float = 150) -> list[dict]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        transcript = _read(run_dir)
        if "finished" in supervisor_events(transcript):
            return transcript
        time.sleep(1)
    status = (run_dir / "state" / "status").read_text().strip()
    raise AssertionError(f"the run did not finish; status {status}")


def supervisor_events(transcript: list[dict]) -> list[str]:
    return [line["event"] for line in transcript if line.get("type") == "arx"]


def fake_lines(transcript: list[dict]) -> list[dict]:
    return [line for line in transcript if line.get("type") == "fake"]


def test_a_session_that_ends_early_is_continued_until_finish(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path, 300, "token")
    container = start(run_dir, "clean-exits")
    transcript = wait_until_over(run_dir, container)

    events = supervisor_events(transcript)
    assert events[:4] == ["start", "exit", "continue", "exit"]
    assert events[-2:] == ["finish", "finished"]
    assert [line["mode"] for line in fake_lines(transcript)] == ["start", "continue", "continue"]

    # Each session is told the time the run has left, the most it can run.
    assert all(0 < line["seconds_left"] <= 300 for line in fake_lines(transcript))


def test_a_session_still_up_after_finish_is_ended(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path, 300, "token")
    container = start(run_dir, "finish-lingers", env={"ARX_FINISH_GRACE_SECONDS": "3"})
    started = time.monotonic()
    transcript = wait_until_over(run_dir, container, timeout=60)

    # The session sleeps 600 s after finish; the supervisor ends it after the grace instead.
    assert time.monotonic() - started < 60
    events = supervisor_events(transcript)
    assert "finish_ended" in events
    assert events[-2:] == ["finish", "finished"]
    assert len(fake_lines(transcript)) == 1


def test_a_run_in_a_sandbox_ends_its_supervisor_when_over(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path, 300, "token")
    container = start(run_dir, "clean-exits", env={"ARX_EXIT_WHEN_OVER": "1"})
    try:
        wait_until_finished(run_dir)
        deadline = time.monotonic() + 30
        state = ""
        while time.monotonic() < deadline:
            inspect = [
                "docker",
                "inspect",
                "-f",
                "{{.State.Status}} {{.State.ExitCode}}",
                container,
            ]
            state = subprocess.run(inspect, capture_output=True, text=True).stdout.strip()
            if state.startswith("exited"):
                break
            time.sleep(1)
        assert state == "exited 0"
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)


def test_an_ec2_run_idles_once_over(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path, 300, "token")
    container = start(run_dir, "clean-exits")
    try:
        wait_until_finished(run_dir)
        time.sleep(3)
        inspect = ["docker", "inspect", "-f", "{{.State.Status}}", container]
        assert subprocess.run(inspect, capture_output=True, text=True).stdout.strip() == "running"
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)


def test_a_session_killed_from_inside_is_continued(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path, 300, "token")
    container = start(run_dir, "self-kill")
    transcript = wait_until_over(run_dir, container)

    exits = [line["detail"] for line in transcript if line.get("event") == "exit"]
    assert exits[0] == "137"
    assert [line["mode"] for line in fake_lines(transcript)] == ["start", "continue"]


def test_a_lost_session_starts_again_from_the_instruction(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path, 300, "token")
    container = start(run_dir, "lost-session")
    transcript = wait_until_over(run_dir, container)

    assert "fresh" in supervisor_events(transcript)
    assert [line["mode"] for line in fake_lines(transcript)] == ["start", "continue", "start"]


def replace_credential(container: str, credential: str) -> None:
    """Write the run's credential file from outside, as root, the way an operator would."""
    target = "/arx/secrets/credential"
    script = f"cat > {target}.new && mv {target}.new {target}"
    subprocess.run(
        ["docker", "exec", "-i", container, "sh", "-c", script],
        input=f"{credential}\n".encode(),
        check=True,
    )


def test_the_credential_is_read_again_at_the_start_of_each_session(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path, 300, "old")
    container = start(run_dir, "replaced")
    deadline = time.monotonic() + 60
    while not fake_lines(_read(run_dir)) and time.monotonic() < deadline:
        time.sleep(1)
    replace_credential(container, "new")
    subprocess.run(["docker", "exec", container, "touch", "/tmp/replaced"], check=True)
    transcript = wait_until_over(run_dir, container)

    # The session under way keeps what it started with; the next one starts on the new one.
    sessions = [line for line in fake_lines(transcript) if "mode" in line]
    assert [line["credential"] for line in sessions] == ["old", "new"]
    assert any(line.get("credential_now") == "old" for line in transcript)


def test_a_rejected_credential_is_waited_out_and_a_replacement_taken_up(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path, 300, "bad")
    container = start(run_dir, "rejected")
    try:
        deadline = time.monotonic() + 90
        while "waiting" not in supervisor_events(_read(run_dir)):
            assert time.monotonic() < deadline, "the run never started waiting"
            time.sleep(1)

        # Waiting spends none of the budget (past a clock tick that may have begun before it).
        time.sleep(2)
        used = (run_dir / "state" / "used_seconds").read_text()
        time.sleep(4)
        assert (run_dir / "state" / "status").read_text().strip() == "waiting"
        assert (run_dir / "state" / "used_seconds").read_text() == used

        replace_credential(container, "good")
        transcript = wait_until_finished(run_dir)
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)

    assert fake_lines(transcript)[-1]["credential"] == "good"
    assert supervisor_events(transcript)[-2:] == ["finish", "finished"]


def test_time_the_container_was_frozen_counts(tmp_path: Path) -> None:
    """A container that stalls (here frozen with docker pause, as a loaded gVisor sandbox stops for
    a minute at a time) still spends the agent's budget for the wall time that passed."""
    run_dir = make_run_dir(tmp_path, 600, "token")
    container = start(run_dir, "budget")
    try:
        deadline = time.monotonic() + 90
        while (run_dir / "state" / "status").read_text().strip() != "running":
            assert time.monotonic() < deadline, "the run never started"
            time.sleep(0.5)
        time.sleep(2)

        before = int((run_dir / "state" / "used_seconds").read_text())
        started = time.monotonic()
        subprocess.run(["docker", "pause", container], check=True, capture_output=True)
        time.sleep(10)
        subprocess.run(["docker", "unpause", container], check=True, capture_output=True)
        time.sleep(3)
        elapsed = time.monotonic() - started
        used = int((run_dir / "state" / "used_seconds").read_text()) - before
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)

    # With one tick of slack at each end (the clock reads whole seconds once a second).
    assert elapsed - 3 <= used <= elapsed + 2, (used, elapsed)


def test_only_the_budget_ends_a_run_that_never_finishes(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path, 8, "token")
    container = start(run_dir, "budget")
    transcript = wait_until_over(run_dir, container)

    events = supervisor_events(transcript)
    assert "finish" not in events
    assert events[-1] == "finished"


def test_jobs_the_agent_left_behind_stop_with_the_run(tmp_path: Path) -> None:
    # A slim image, without pkill.
    run_dir = make_run_dir(tmp_path, 300, "token")
    container = start(run_dir, "leaves-a-job", image="python:3.12-slim")

    # Processes whose whole command is `sleep 1000` (no ps in a slim image).
    scan = (
        "for process in /proc/[0-9]*; do "
        "[ \"$(tr '\\0' ' ' < $process/cmdline 2>/dev/null)\" = 'sleep 1000 ' ] && echo $process; "
        "done | wc -l"
    )
    try:
        wait_until_finished(run_dir)
        time.sleep(1)
        left = subprocess.run(
            ["docker", "exec", container, "bash", "-c", scan],
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)

    assert left.stdout.strip() == "0"


def test_nothing_the_agent_plants_on_the_image_path_runs_as_root(tmp_path: Path) -> None:
    # The image puts a folder the agent can write first on PATH (as a venv's bin is) and another on
    # PYTHONPATH, and the run ends with the end-of-run submit, which root runs with Python.
    run_dir = make_run_dir(tmp_path, 12, "token")
    shutil.copy(BOX_FILES / "submit", run_dir / "bin" / "submit")
    image_path = "/tmp/agentbin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    env = {"PATH": image_path, "PYTHONPATH": "/tmp/agentpy", "ARX_SUBMIT_AT_END": "1"}
    container = start(run_dir, "plants", image="python:3.12-slim", env=env)
    try:
        transcript = wait_until_finished(run_dir)

        # An absolute path: this exec runs as root with the image's PATH.
        ran = subprocess.run(
            ["docker", "exec", container, "/bin/cat", "/tmp/planted-ran"],
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)

    seen = next(line for line in fake_lines(transcript) if "path" in line)
    assert (seen["path"], seen["pythonpath"]) == (image_path, "/tmp/agentpy")
    assert "submit_at_end" in supervisor_events(transcript)
    uids = set(ran.stdout.split())
    assert uids and "0" not in uids


FAKE_JUDGE = """
import http.server

class Busy(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        with open("/arx/logs/judge-calls", "a") as calls:
            calls.write(f"{self.path.split('?')[0]} {self.headers['Authorization']}\\n")
        self.send_response(503)
        self.end_headers()

http.server.HTTPServer(("127.0.0.1", 8123), Busy).serve_forever()
"""


def test_the_end_of_run_submit_uses_roots_token_and_tries_again(tmp_path: Path) -> None:
    # A task the agent never submits to: the judge token is only in root's secrets, an artifact is
    # missing when the run ends, and the judge answers 503 every time.
    run_dir = make_run_dir(tmp_path, 300, "token")
    shutil.copy(BOX_FILES / "submit", run_dir / "bin" / "submit")
    (run_dir / "bin" / "fake_judge.py").write_text(FAKE_JUDGE)
    (run_dir / "secrets" / "judge_token").write_text("root-token\n")
    artifacts = [{"source": "/tmp/never-made/"}, {"source": "/arx/home/"}]
    env = {
        "ARX_SUBMIT_AT_END": "1",
        "ARX_SUBMIT_RETRY_SECONDS": "1",
        "ARX_JUDGE_URL": "http://127.0.0.1:8123",
        "ARX_RUN": "r1",
        "ARX_ARTIFACTS": json.dumps(artifacts),
    }
    container = start(run_dir, "clean-exits", image="python:3.12-slim", env=env)
    subprocess.run(
        ["docker", "exec", "-d", container, "python3", "/arx/bin/fake_judge.py"],
        check=True,
        capture_output=True,
    )
    transcript = wait_until_over(run_dir, container)

    calls = (run_dir / "logs" / "judge-calls").read_text().splitlines()
    assert calls == ["/submit Bearer root-token"] * 3
    log = (run_dir / "logs" / "submit_at_end.log").read_text()
    assert "/tmp/never-made does not exist and is left out" in log
    submitted = [line for line in transcript if line.get("event") == "submitted"]
    assert submitted and submitted[0]["detail"] != "0"


def _read(run_dir: Path) -> list[dict]:
    path = run_dir / "logs" / "agent.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
