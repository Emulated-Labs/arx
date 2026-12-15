"""The prompt a run's agent was given: read from the run's copy on the box and cached; when the
box cannot be read, the cached copy, else the task's own instruction.md. `arx prompt` prints it,
and the supervisor records every resume message it sends."""

import json
import subprocess
from pathlib import Path

import pytest

from arx import cli
from arx.box import LocalBox
from arx.runs import read_prompt

PROMPT = "# Make it fast\n\nWrite `answer.txt` and run `submit`.\n"


@pytest.fixture
def record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """A run whose box copy and task copy of instruction.md differ, so the source shows."""
    monkeypatch.setenv("ARX_HOME", str(tmp_path / "home"))
    run_dir = tmp_path / "run"
    (run_dir / "bin").mkdir(parents=True)
    (run_dir / "bin" / "instruction.md").write_text(PROMPT)
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "instruction.md").write_text("# The task as it is now\n")
    return {"run": "r1", "run_dir": str(run_dir), "task_dir": str(task_dir), "box": "local"}


class DownBox(LocalBox):
    """A box that cannot be reached: every command times out."""

    def run(self, command: str, **options: object) -> subprocess.CompletedProcess:
        raise RuntimeError(f"on {self.name}: `{command}` timed out after 20s")


def test_the_prompt_comes_from_the_run_and_is_cached(record: dict[str, str]) -> None:
    from_box = read_prompt(record, LocalBox())
    offline = read_prompt(record, DownBox())
    without_box = read_prompt(record, None)

    assert (from_box.text, from_box.source) == (PROMPT, "box")
    assert (offline.text, offline.source) == (PROMPT, "cache")
    assert without_box.source == "cache"


def test_with_nothing_cached_the_local_task_stands_in(
    record: dict[str, str],
    tmp_path: Path,
) -> None:
    prompt = read_prompt(record, DownBox())

    assert (prompt.text, prompt.source) == ("# The task as it is now\n", "task")

    (tmp_path / "task" / "instruction.md").unlink()
    with pytest.raises(LookupError):
        read_prompt(record, None)


def test_arx_prompt_prints_it_and_says_where_it_came_from(
    record: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "load_record", lambda kind, name: record)
    monkeypatch.setattr(cli, "connect_box", lambda settings, name: LocalBox())

    cli.main(["prompt", "r1"])
    online = capsys.readouterr()

    def stopped(settings: object, name: str) -> None:
        raise RuntimeError("box box-c86e is stopped")

    monkeypatch.setattr(cli, "connect_box", stopped)
    cli.main(["prompt", "r1"])
    offline = capsys.readouterr()

    assert online.out == PROMPT and online.err == ""
    assert offline.out == PROMPT
    assert "is stopped" in offline.err and "cached on this machine" in offline.err


SUPERVISOR = Path(__file__).parents[1] / "src" / "arx" / "box_files" / "supervise.sh"


def supervisor_events(tmp_path: Path, calls: str) -> list[dict]:
    """Run supervise.sh's own functions (everything but its final `main`) with the transcript
    in a scratch file, and read back the event lines they wrote. The run's `clock` is whatever
    `clock` the calls define."""
    functions = tmp_path / "functions.sh"
    lines = SUPERVISOR.read_text().replace("/arx/bin/clock", "clock").rstrip().splitlines()
    assert lines[-1] == "main"
    functions.write_text("\n".join(lines[:-1]) + "\n")
    transcript = tmp_path / "agent.jsonl"
    script = (
        f"source {functions}\nTRANSCRIPT={transcript}\nused_seconds() {{ echo 1865; }}\n{calls}\n"
    )
    subprocess.run(["bash", "-c", script], check=True)
    return [json.loads(line) for line in transcript.read_text().splitlines()]


def test_a_continue_event_carries_the_exact_message_sent(tmp_path: Path) -> None:
    message = 'Your session ended ("0h31m" used).\n\tKeep going \\ until the clock runs out.'
    sent = tmp_path / "message.txt"
    sent.write_text(message)
    calls = f'message=$(cat {sent})\nlog_event continue "" "$message"\nlog_event exit 0\n'

    continued, exited = supervisor_events(tmp_path, calls)

    assert continued["event"] == "continue"
    assert continued["message"] == message
    assert continued["used_seconds"] == 1865
    assert set(exited) == {"type", "event", "at", "used_seconds", "detail"}
    assert exited["detail"] == "0"


def test_finish_is_recorded_once_with_the_agents_note(tmp_path: Path) -> None:
    """`finish` leaves a request in the agent's home; the supervisor logs its note (JSON-safe)
    and moves the request into the root-only state, so the next check finds nothing."""
    request = tmp_path / "home" / "finish"
    request.parent.mkdir()
    request.write_text('No idea left "worth" a session.\n')
    state = tmp_path / "state"
    state.mkdir()
    calls = (
        f"FINISH_REQUEST={request}\nSTATE={state}\nAGENT_UID=0\nAGENT_GID=0\n"
        # setpriv is Linux only; here the note is read as this user.
        'setpriv() { shift 3; "$@"; }\n'
        "agent_finished && echo first > /dev/null\n"
        "agent_finished || log_event exit nothing-left\n"
    )

    finished, second = supervisor_events(tmp_path, calls)

    assert finished["event"] == "finish"
    assert finished["detail"] == 'No idea left "worth" a session.'
    assert second["detail"] == "nothing-left"
    assert not request.exists() and (state / "finish_request").is_file()


def test_a_finish_note_is_logged_whole_up_to_its_bound(tmp_path: Path) -> None:
    """A note of a few paragraphs is logged whole (spin-glass's 850 characters were cut at 500),
    and only a request past FINISH_NOTE_BYTES is cut there."""
    long_note = "Flat in the end phase: tempering, retuning, profile-guided builds. " * 80
    for name, note in (("whole", long_note[:3000]), ("cut", long_note)):
        request = tmp_path / name / "home" / "finish"
        request.parent.mkdir(parents=True)
        request.write_text(note)
        state = tmp_path / name / "state"
        state.mkdir()
        calls = (
            f"FINISH_REQUEST={request}\nSTATE={state}\nAGENT_UID=0\nAGENT_GID=0\n"
            'setpriv() { shift 3; "$@"; }\n'
            "agent_finished\n"
        )

        (finished,) = supervisor_events(tmp_path / name, calls)

        assert finished["detail"] == note[:4000]
    assert len(long_note) > 4000


def test_the_resume_note_says_the_time_left_and_does_not_invite_stopping(tmp_path: Path) -> None:
    calls = 'clock() { echo "1h00m left"; }\nlog_event continue "" "$(continue_message)"\n'

    (continued,) = supervisor_events(tmp_path, calls)

    assert continued["message"] == (
        "Your session ended, but your time is not up (1h00m left). Continue working from where "
        "you left off."
    )
