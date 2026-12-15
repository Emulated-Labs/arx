from pathlib import Path

from arx.box import LocalBox
from arx.runs import read_log


def make_run(tmp_path: Path, transcript: bytes) -> dict[str, str]:
    logs = tmp_path / "run" / "logs"
    logs.mkdir(parents=True)
    (logs / "agent.jsonl").write_bytes(transcript)
    return {"run": "r1", "run_dir": str(tmp_path / "run")}


def test_read_log_returns_the_bytes_after_an_offset(tmp_path: Path) -> None:
    transcript = b'{"type":"arx","event":"start"}\n{"type":"arx","event":"exit"}\n'
    record = make_run(tmp_path, transcript)
    box = LocalBox()

    whole = read_log(record, box, "agent")
    rest = read_log(record, box, "agent", offset=31)

    assert whole == transcript
    assert rest == b'{"type":"arx","event":"exit"}\n'
    assert read_log(record, box, "agent", offset=len(transcript)) == b""


def test_read_log_of_a_missing_file_is_empty(tmp_path: Path) -> None:
    record = make_run(tmp_path, b"")

    assert read_log(record, LocalBox(), "oracle") == b""
