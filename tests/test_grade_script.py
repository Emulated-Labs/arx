"""The grade script, run with stand-ins for the commands that would change this machine, so that
what it asks for can be read back."""

import gzip
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from arx.judge import grading
from arx.judge.grading import GRADE_SCRIPT, close_host_files, max_unpacked_bytes

STAND_INS = ("mkdir", "chown", "chmod", "tar", "find", "bash", "setpriv", "getent", "id")

# What the stand-in for tar lists as the snapshot's members.
MEMBERS = ("app/work/tool", "app/work/notes.txt")

# Lines of tar's long listing, whose first letter is the member's type.
HEAD = "rwxr-xr-x agent/agent 0 2026-01-01 00:00"
HARD_LINK = f"h{HEAD} app/work/truth.txt link to tests/held_out/truth.txt"
NAMED_PIPE = f"p{HEAD} app/work/pipe"
DEVICE = f"c{HEAD} app/work/zero"
LINK_TO_AN_ABSOLUTE_PATH = f"l{HEAD} app/work/model.bin -> /arx/models/hf/other/model.bin"
LINK_THAT_CLIMBS = f"l{HEAD} app/work/sub/answers -> ../../../tests/held_out"
LINK_THAT_STAYS = f"l{HEAD} app/work/latest -> checkpoints/step-900"
PLAIN_FILE = f"-{HEAD} app/work/tool"


def run_grade(
    tmp_path: Path,
    verifier_user: str | None,
    artifact_paths: str = "app/work",
    long_listing: str = PLAIN_FILE,
    snapshot_bytes: bytes = b"not read by the stand-in for tar",
    max_unpacked_bytes: int | None = None,
) -> tuple[list[str], str]:
    """Run the grade script for a verifier's user (None leaves it unset). Returns the commands it
    ran, in order, and what it wrote to standard error. A stand-in records its name and arguments
    and reads what it is piped, and the one for tar also prints the snapshot's members when asked
    to list them, and `long_listing` when asked for the long listing. The snapshot is
    `snapshot_bytes`, which the real gzip, head and wc read for the size limit."""
    calls = tmp_path / "calls.txt"
    listing = tmp_path / "long_listing.txt"
    listing.write_text(long_listing + "\n")
    stand_ins = tmp_path / "bin"
    stand_ins.mkdir()
    for name in STAND_INS:
        record_the_call = f'echo "{name} $*" >> "{calls}"'
        read_what_is_piped = "[ -t 0 ] || cat > /dev/null"
        answer = ""
        if name == "tar":
            members = "\\n".join(MEMBERS)
            list_the_members = f'*" -t "*) printf "{members}\\n" ;;'
            list_them_long = f'*" -tv "*) cat "{listing}" ;;'
            answer = f'case " $* " in {list_the_members} {list_them_long} esac'
        stand_in = stand_ins / name
        lines = ["#!/bin/sh", record_the_call, read_what_is_piped, answer]
        stand_in.write_text("\n".join(lines) + "\n")
        stand_in.chmod(0o755)

    script = tmp_path / "grade.sh"
    script.write_text(GRADE_SCRIPT)
    snapshot = tmp_path / "snapshot.tar.gz"
    snapshot.write_bytes(snapshot_bytes)

    real_bash = shutil.which("bash")
    environment = {
        "PATH": f"{stand_ins}:/usr/bin:/bin",
        "ARX_SNAPSHOT": str(snapshot),
        "ARX_ARTIFACT_PATHS": artifact_paths,
    }
    if verifier_user is not None:
        environment["ARX_VERIFIER_USER"] = verifier_user
    if max_unpacked_bytes is not None:
        environment["ARX_MAX_UNPACKED_BYTES"] = str(max_unpacked_bytes)
    finished = subprocess.run(
        [real_bash, str(script)],
        env=environment,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    return calls.read_text().splitlines(), finished.stderr


def commands_of_a_grade(
    tmp_path: Path,
    verifier_user: str | None,
    artifact_paths: str = "app/work",
) -> list[str]:
    commands, _ = run_grade(tmp_path, verifier_user, artifact_paths)
    return commands


def first(commands: list[str], start: str) -> int:
    """Where the first command that starts with `start` is."""
    return next(index for index, command in enumerate(commands) if command.startswith(start))


@pytest.mark.parametrize("verifier_user", [None, "root", "0"])
def test_a_root_verifier_keeps_its_output_folder_to_itself(
    tmp_path: Path,
    verifier_user: str | None,
) -> None:
    commands = commands_of_a_grade(tmp_path, verifier_user)

    # A grader may run the submission's code under another account, which must not be able to
    # leave a reward where the judge reads one.
    assert "chown 0:0 /logs/verifier" in commands
    assert "chmod 700 /logs/verifier" in commands
    assert "chmod 777 /logs/verifier" not in commands
    assert commands.index("chmod 700 /logs/verifier") < commands.index("bash /tests/test.sh")


def test_a_verifier_under_its_own_account_can_write_its_output_folder(tmp_path: Path) -> None:
    commands = commands_of_a_grade(tmp_path, "grader")

    assert "chmod 777 /logs/verifier" in commands
    assert "chmod 700 /logs/verifier" not in commands
    assert not any(command.startswith("chown") for command in commands)
    assert commands[-1].startswith("setpriv ")
    assert commands[-1].endswith("bash /tests/test.sh")


def test_setuid_bits_are_cleared_from_the_artifacts_before_the_verifier_starts(
    tmp_path: Path,
) -> None:
    commands = commands_of_a_grade(tmp_path, "root")

    # The agent can send a tar it built by hand, and root's tar keeps a setuid program as it is.
    clearing = "chmod -R ug-s -- app/work"
    assert clearing in commands
    assert first(commands, "tar -x") < commands.index(clearing)
    assert commands.index(clearing) < commands.index("bash /tests/test.sh")


def test_setuid_bits_are_cleared_from_every_member_when_the_whole_snapshot_is_unpacked(
    tmp_path: Path,
) -> None:
    commands = commands_of_a_grade(tmp_path, "root", artifact_paths="")

    # Only the members themselves, never a folder walked from the top: the image's own setuid
    # programs under the same folders keep theirs.
    clearing = (
        "find ./app/work/tool ./app/work/notes.txt -maxdepth 0"
        " ( -perm -4000 -o -perm -2000 ) -exec chmod ug-s {} +"
    )
    assert clearing in commands
    assert first(commands, "tar -x") < commands.index(clearing)
    assert commands.index(clearing) < commands.index("bash /tests/test.sh")


@pytest.mark.parametrize(
    ("member", "reason"),
    [
        # Root's tar links a hard-link member to any file of the image, the truth included.
        (HARD_LINK, "it holds a hard link"),
        # A grader that opened a pipe would wait on it for as long as its timeout allows.
        (NAMED_PIPE, "it holds a named pipe or a device"),
        (DEVICE, "it holds a named pipe or a device"),
        # A link out of what was sent can name a file of the grader's as the agent's own.
        (LINK_TO_AN_ABSOLUTE_PATH, "a symbolic link whose target is absolute or has .. in it"),
        (LINK_THAT_CLIMBS, "a symbolic link whose target is absolute or has .. in it"),
    ],
)
@pytest.mark.parametrize("artifact_paths", ["app/work", ""])
def test_a_submission_that_holds_what_a_grade_must_not_unpack_is_refused_before_it_is(
    tmp_path: Path,
    member: str,
    reason: str,
    artifact_paths: str,
) -> None:
    listing = "\n".join([PLAIN_FILE, member])
    commands, errors = run_grade(tmp_path, "root", artifact_paths, long_listing=listing)

    assert not any(command.startswith("tar -x") for command in commands)
    assert "bash /tests/test.sh" not in commands
    assert reason in errors


def test_a_link_that_stays_in_its_folder_is_unpacked_and_graded(tmp_path: Path) -> None:
    listing = "\n".join([PLAIN_FILE, LINK_THAT_STAYS])
    commands, errors = run_grade(tmp_path, "root", long_listing=listing)

    assert any(command.startswith("tar -x") for command in commands)
    assert commands[-1] == "bash /tests/test.sh"
    assert "could not be unpacked" not in errors


ZEROS = gzip.compress(bytes(100_000))


@pytest.mark.parametrize("artifact_paths", ["app/work", ""])
def test_a_gzip_that_unpacks_past_the_limit_is_refused_before_tar_reads_it(
    tmp_path: Path,
    artifact_paths: str,
) -> None:
    # A decompression bomb: zeros compress about a thousand to one, and tar would read all of
    # what they unpack to to list them, and again to unpack them.
    commands, errors = run_grade(
        tmp_path,
        "root",
        artifact_paths,
        snapshot_bytes=ZEROS,
        max_unpacked_bytes=99_999,
    )

    assert not any(command.startswith("tar") for command in commands)
    assert "bash /tests/test.sh" not in commands
    assert "it unpacks to more than 99999 bytes" in errors


def test_a_gzip_within_the_limit_is_unpacked_and_graded(tmp_path: Path) -> None:
    commands, errors = run_grade(
        tmp_path,
        "root",
        snapshot_bytes=ZEROS,
        max_unpacked_bytes=100_000,
    )

    assert any(command.startswith("tar -x") for command in commands)
    assert commands[-1] == "bash /tests/test.sh"
    assert "could not be unpacked" not in errors


@pytest.mark.parametrize("artifact_paths", ["app/work", ""])
def test_members_that_declare_more_than_the_limit_are_refused(
    tmp_path: Path,
    artifact_paths: str,
) -> None:
    # A sparse member declares far more than its stream holds, and a grader reads all of it.
    sparse = "-rw-r--r-- agent/agent 5000000 2026-01-01 00:00 app/work/predictions.csv"
    listing = "\n".join([PLAIN_FILE, sparse])
    commands, errors = run_grade(
        tmp_path,
        "root",
        artifact_paths,
        long_listing=listing,
        max_unpacked_bytes=4_999_999,
    )

    assert not any(command.startswith("tar -x") for command in commands)
    assert "bash /tests/test.sh" not in commands
    assert "its members declare more than 4999999 bytes" in errors


# tar, listing in a UTF-8 locale, shows a byte that is not part of text as \\ and three octal
# digits; the names below are written the way tar prints them.
NOT_TEXT = f"-{HEAD} app/work/x\\377\\376.py"
TOO_DEEP = f"-{HEAD} app/work/" + "d/" * 31 + "f.txt"
TOO_LONG = f"-{HEAD} app/work/" + "n" * 1100
DEEP_BUT_FINE = f"-{HEAD} app/work/" + "d/" * 29 + "f.txt"
TEXT_THAT_IS_NOT_ASCII = f"-{HEAD} app/work/café_data.csv"


@pytest.mark.parametrize(
    ("member", "reason"),
    [
        (NOT_TEXT, "it holds a file name that is not text"),
        (TOO_DEEP, "it holds a path more than 32 folders deep"),
        (TOO_LONG, "it holds a path longer than 1024 characters"),
    ],
)
@pytest.mark.parametrize("artifact_paths", ["app/work", ""])
def test_a_name_graders_fail_on_is_refused_before_anything_is_unpacked(
    tmp_path: Path,
    member: str,
    reason: str,
    artifact_paths: str,
) -> None:
    # Graders crashed on these (a report written as UTF-8, a recursive walk, a copy under a
    # longer folder), leaving no reward: a failed grade instead of an invalid one with a reason.
    listing = "\n".join([PLAIN_FILE, member])
    commands, errors = run_grade(tmp_path, "root", artifact_paths, long_listing=listing)

    assert not any(command.startswith("tar -x") for command in commands)
    assert "bash /tests/test.sh" not in commands
    assert reason in errors


@pytest.mark.parametrize("member", [DEEP_BUT_FINE, TEXT_THAT_IS_NOT_ASCII])
def test_ordinary_names_are_unpacked_and_graded(tmp_path: Path, member: str) -> None:
    listing = "\n".join([PLAIN_FILE, member])
    commands, errors = run_grade(tmp_path, "root", long_listing=listing)

    assert any(command.startswith("tar -x") for command in commands)
    assert commands[-1] == "bash /tests/test.sh"
    assert "could not be unpacked" not in errors


@pytest.mark.parametrize("artifact_paths", ["app/work", ""])
def test_files_are_unpacked_as_roots_whatever_owner_the_tar_names(
    tmp_path: Path,
    artifact_paths: str,
) -> None:
    # Root's tar otherwise makes the owners a hand-built tar names, such as the account a grader
    # runs the public part of a grade under, which could then leave a file for the private part.
    commands = commands_of_a_grade(tmp_path, "root", artifact_paths)

    unpacking = [command for command in commands if command.startswith("tar -x")]
    assert unpacking
    assert all("--no-same-owner" in command for command in unpacking)


@pytest.mark.parametrize("verifier_user", [None, "root", "0"])
def test_what_a_root_verifier_unpacks_is_closed_to_other_accounts(
    tmp_path: Path,
    verifier_user: str | None,
) -> None:
    commands = commands_of_a_grade(tmp_path, verifier_user)

    # A tar built by hand can name any mode. A folder that the account a grader runs submitted
    # code under may write (mode 777) would carry state from one step of a grade to the next.
    closing = "chmod -R go-w -- app/work"
    assert closing in commands
    assert first(commands, "tar -x") < commands.index(closing)
    assert commands.index(closing) < commands.index("bash /tests/test.sh")


def test_a_verifier_under_its_own_account_gets_the_modes_the_snapshot_names(
    tmp_path: Path,
) -> None:
    commands = commands_of_a_grade(tmp_path, "grader")

    assert any(command.startswith("tar -x") for command in commands)
    assert not any("go-w" in command for command in commands)


def test_every_member_is_closed_to_other_accounts_when_the_whole_snapshot_is_unpacked(
    tmp_path: Path,
) -> None:
    commands = commands_of_a_grade(tmp_path, "root", artifact_paths="")

    # Only the members themselves, as for the setuid bits, and never a link, whose mode is its
    # target's.
    closing = (
        "find ./app/work/tool ./app/work/notes.txt -maxdepth 0"
        " ! -type l -perm /022 -exec chmod go-w {} +"
    )
    assert closing in commands
    assert first(commands, "tar -x") < commands.index(closing)
    assert commands.index(closing) < commands.index("bash /tests/test.sh")


def test_the_unpacked_limit_is_16_gib_or_the_upload_limit_when_larger() -> None:
    assert max_unpacked_bytes(1.0) == 16 * 1024**3
    assert max_unpacked_bytes(26) == 26 * 1024**3


def test_submit_packs_a_file_with_several_names_as_a_file() -> None:
    submit = Path(__file__).parent.parent / "src" / "arx" / "box_files" / "submit"

    # The judge refuses a snapshot that holds a hard link, so an honest one must never hold one.
    assert '"--hard-dereference"' in submit.read_text()


def test_host_files_any_account_could_write_are_closed(tmp_path: Path) -> None:
    lock = tmp_path / "deps" / ".lock"
    lock.parent.mkdir()
    lock.write_text("")
    lock.chmod(0o666)
    open_folder = tmp_path / "open"
    open_folder.mkdir()
    open_folder.chmod(0o1777)
    kept = tmp_path / "deps" / "module.py"
    kept.write_text("")
    kept.chmod(0o644)
    link = tmp_path / "link"
    link.symlink_to(lock)

    closed = close_host_files(tmp_path)

    # The lock file Modal leaves writable to every account, and any such folder, lose other
    # write; what was not writable to others, and a link, are left as they were.
    assert sorted(closed) == sorted([str(lock), str(open_folder)])
    assert stat.S_IMODE(lock.stat().st_mode) == 0o664
    assert stat.S_IMODE(open_folder.stat().st_mode) == 0o1775
    assert stat.S_IMODE(kept.stat().st_mode) == 0o644
    assert close_host_files(tmp_path / "absent") == []


def test_a_folder_on_another_file_system_is_not_entered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A volume mounted under the host's folder is not the host's: its modes are the volume's own.
    volume = tmp_path / "volume"
    volume.mkdir()
    volume.chmod(0o777)
    data = volume / "data"
    data.write_text("")
    data.chmod(0o666)
    host_device = grading._device

    def device(path: Path) -> int | None:
        return -1 if path == volume else host_device(path)

    monkeypatch.setattr(grading, "_device", device)

    assert close_host_files(tmp_path) == []
    assert stat.S_IMODE(volume.stat().st_mode) == 0o777
    assert stat.S_IMODE(data.stat().st_mode) == 0o666
