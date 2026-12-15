"""One grade: the task's verifier run on one submission, the way Harbor verifies after a run.

The submission is a tarball of the task's artifacts, paths relative to /. Those paths, and nothing
else in it, are unpacked where the agent had them and then /tests/test.sh runs, writing
/logs/verifier/reward.json (a number or an object of numbers) or reward.txt. Standard library only:
this runs inside grading images.

A grader also writes report.json there: everything it measured, for whoever reads the run
afterwards (each item's numbers, the private part's detail, its own checks). It is kept with the
submission's record on the judge as a file of its own, exactly as the grader wrote it, where only
the admin token's holder reads it: it is never part of the record's JSON, of a reward, or of
anything the agent is shown. A box judge copies it out of the verifier's folder (keep_report). A
Modal grading container has no network, and its call returns at most about 8 KiB, so there the
report travels apart from the result, through a queue, as a parcel (report_parcel, store_report).
A grader that writes none, or one that is not JSON or is over MAX_REPORT_BYTES, is no fault: the
record then says that there is no report and why.

The rest of what a grader writes to /logs/verifier (the submission's outputs: generations,
predictions, screenshots, logs) is kept the same way. A box judge's verifier folder is the
record's own `verifier/`. A Modal grading container packs that folder's plain files into a tar.gz
of at most MAX_VERIFIER_PACKED_BYTES (pack_verifier), which travels through the same queue in
pieces (verifier_parcel) and is kept beside the record as verifier.tar.gz (store_verifier): one
file on the judge's volume however many the grader wrote. `arx pull` unpacks it into the same
`verifier/` a box judge's pull has. The record holds only a note of it (verifier_note): how many
files and bytes were kept, and what was left out and why, since a folder over the limit is kept
in part rather than failing the grade. Both are kept when a grade fails too.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import stat
import subprocess
import tarfile
import tempfile
import time
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from arx.task import Artifact

GRADE_SCRIPT = """#!/usr/bin/env bash
# Put the submitted artifacts back where the agent had them (as root, as Harbor places them), then
# run the task's verifier as the verifier's user (ARX_VERIFIER_USER, default root).
set -uo pipefail
user="${ARX_VERIFIER_USER:-root}"
verifier_is_root=0
if [ "$user" = "root" ] || [ "$user" = "0" ]; then
  verifier_is_root=1
fi

# /logs/verifier is where the reward is read from. A root verifier keeps the folder to itself: a
# grader often runs the submission's code under another account, and that code must not be able to
# leave a reward there, or a folder named like a file the grader writes, which stops the grader
# and leaves the planted reward to be read. A verifier under an account of its own has to write
# there itself, so for it the folder is open.
mkdir -p /logs/verifier
if [ "$verifier_is_root" = 1 ]; then
  chown 0:0 /logs/verifier
  chmod 700 /logs/verifier
else
  chmod 777 /logs/verifier
fi
snapshot="${ARX_SNAPSHOT:-/arx/snapshot.tar.gz}"

# The snapshot is one file, or a folder of parts (a large upload) read back in order. It is a gzip
# or a plain tar (a task that sends weights does not compress them); tar cannot tell which from a
# stream, so the first two bytes decide.
read_snapshot() {
  if [ -d "$snapshot" ]; then
    cat "$snapshot"/part-*
  else
    cat "$snapshot"
  fi
}
first=$snapshot
[ -d "$snapshot" ] && first=$(ls "$snapshot"/part-* | head -n 1)
gzip_flag=""
[ "$(head -c 2 "$first" | od -An -tx1 | tr -d ' \\n')" = "1f8b" ] && gzip_flag="-z"

# A snapshot may unpack to at most ARX_MAX_UNPACKED_BYTES (grading.max_unpacked_bytes), checked
# before anything is listed or unpacked. tar reads the whole stream to list it and again to
# unpack it, so a small gzip of zeros (a decompression bomb: zeros compress about a thousand to
# one) would otherwise hold the grade for its whole timeout and fill the container's disk. A
# gzip's stream is read no further than a byte past the limit, which takes seconds. A plain tar
# is no larger than the upload, which the judge limits already. The sizes the members declare
# are added up too (why_refused), since a sparse member can declare far more than its stream
# holds. gzip, which tar runs for a gzip anyway, head and wc are all this needs.
max_unpacked="${ARX_MAX_UNPACKED_BYTES:-17179869184}"

over_the_size_limit() {
  # Prints why the snapshot is refused for its size, if it is.
  [ -n "$gzip_flag" ] || return 0
  local streamed
  streamed=$(read_snapshot | gzip -dc 2>/dev/null | head -c "$((max_unpacked + 1))" | wc -c)
  if (( streamed > max_unpacked )); then
    echo "it unpacks to more than $max_unpacked bytes"
  fi
}

declared_bytes() {
  # The sizes the members of a long listing (its standard input) declare, added up: the third
  # field of each line. A device's is not a number, and a device is refused anyway.
  local total=0 mode owner size rest
  while read -r mode owner size rest; do
    if [[ $size =~ ^[0-9]+$ ]]; then
      total=$((total + size))
    fi
  done
  echo "$total"
}

# Only the task's artifact paths are unpacked (ARX_ARTIFACT_PATHS, one per line, relative to /): a
# submission is those paths and nothing else, so nothing in a snapshot lands on the grader at
# /tests or anywhere outside them. A path the snapshot does not hold is skipped. Without the list
# (a judge from before it) the whole snapshot is unpacked.
#
# The agent holds the token `submit` sends with, so it can send a tar it built by hand, and root's
# tar makes whatever the tar names. So a submission is read from the tar's own long listing first,
# whose first letter of a line is the member's type, and it is refused before anything is unpacked
# when it holds:
#   - a hard link, which root's tar makes to any file already in the image: what a grade scores
#     against, under a name inside the artifacts, past the folder modes that keep it from the code
#     a grade runs
#   - a symbolic link whose target is absolute or has .. in it, which on this machine can be a
#     file of the grader's: a model in the shared cache, sent as the agent's own, or the answers.
#     A link with a plain relative target stays inside the folder it is in, and is unpacked
#   - a named pipe or a device, which a grader that opens what it was sent would wait on for as
#     long as its timeout allows, or read a device of the machine through
#   - a name no submission needs (odd_names), which graders' own walks and messages fail on
# What is unpacked then has its setuid and setgid bits cleared, since a program with one would run
# the submission's code as the program's owner where the container honours the bit. Only tar, grep
# and chmod are used, which every grading image has.
#
# For a root verifier what is unpacked also loses group and other write. A grader often runs the
# submission's code under another account, and a folder that account may write (a tar built by
# hand can name mode 777) is a place for that code to keep something from one step of a grade to
# the next. A verifier under an account of its own keeps the modes the snapshot names, since the
# files are root's and those modes are how it writes in them.
refused=""

# The deepest and the longest member name a submission may hold. Real submissions so far (2026-11)
# are at most 5 folders deep with names of at most 41 characters below their artifact folder;
# graders failed from about 60 folders deep (a walk's own limit, Python's recursion limit) and
# near PATH_MAX (4096), once a grader copies a tree under a folder of its own.
max_depth=32
max_name=1024

outside_the_artifacts() {
  # Symbolic links of a long listing whose target is absolute or has a .. in it.
  grep -E '^l.* -> (/|(.*/)?\\.\\.(/|$))'
}

odd_names() {
  # Prints what is wrong with the first member of a long listing (its standard input, listed in a
  # UTF-8 locale) whose name is not text, or is more than max_depth folders deep, or is longer
  # than max_name characters. tar shows a byte that is not part of printable text, a byte of a
  # name that is not UTF-8 among them, as a backslash and three octal digits.
  local mode owner size day clock name slashes
  while read -r mode owner size day clock name; do
    name=${name%% -> *}
    name=${name%/}
    if [[ $name =~ \\\\[0-7][0-7][0-7] ]]; then
      echo "it holds a file name that is not text: ${name:0:200}"
      return
    fi
    slashes=${name//[^\\/]/}
    if (( ${#slashes} >= max_depth )); then
      echo "it holds a path more than $max_depth folders deep: ${name:0:200}..."
      return
    fi
    if (( ${#name} > max_name )); then
      echo "it holds a path longer than $max_name characters: ${name:0:200}..."
      return
    fi
  done
}

why_refused() {
  # $@: the members to read (none for all of them). Prints why the snapshot is refused, if it is.
  local listing problem
  listing=$(read_snapshot | LC_ALL=C.UTF-8 tar -tv $gzip_flag -f - "$@") \\
    || { echo "it cannot be read"; return; }
  if grep -q '^h' <<< "$listing"; then
    echo "it holds a hard link"
  elif grep -q '^[pcb]' <<< "$listing"; then
    echo "it holds a named pipe or a device"
  elif outside_the_artifacts <<< "$listing" > /dev/null; then
    echo "it holds a symbolic link whose target is absolute or has .. in it"
  elif (( $(declared_bytes <<< "$listing") > max_unpacked )); then
    echo "its members declare more than $max_unpacked bytes"
  else
    problem=$(odd_names <<< "$listing")
    [ -z "$problem" ] || echo "$problem"
  fi
}

unpack() {
  refused=$(over_the_size_limit)
  [ -z "$refused" ] || return 1
  if [ -z "${ARX_ARTIFACT_PATHS:-}" ]; then
    refused=$(why_refused)
    [ -z "$refused" ] || return 1
    read_snapshot | tar -x --no-same-owner $gzip_flag -f - -C / || return 1
    local clear='find "$@" -maxdepth 0 \\( -perm -4000 -o -perm -2000 \\) -exec chmod ug-s {} +'
    read_snapshot | tar -t $gzip_flag -f - | sed 's|^|./|' | tr '\\n' '\\0' \\
      | (cd / && xargs -0 -r sh -c "$clear" sh)
    if [ "$verifier_is_root" = 1 ]; then
      # Never a link: chmod would change its target's mode instead.
      local close='find "$@" -maxdepth 0 ! -type l -perm /022 -exec chmod go-w {} +'
      read_snapshot | tar -t $gzip_flag -f - | sed 's|^|./|' | tr '\\n' '\\0' \\
        | (cd / && xargs -0 -r sh -c "$close" sh)
    fi
    return 0
  fi
  local listing path
  local wanted=()
  listing=$(read_snapshot | tar -t $gzip_flag -f -) || return 1
  listing=$'\\n'"$listing"$'\\n'
  while IFS= read -r path; do
    [ -n "$path" ] || continue
    case "$listing" in
      *$'\\n'"$path"$'\\n'* | *$'\\n'"$path"/*) wanted+=("$path") ;;
    esac
  done <<< "$ARX_ARTIFACT_PATHS"
  [ "${#wanted[@]}" -gt 0 ] || return 0
  refused=$(why_refused -- "${wanted[@]}")
  [ -z "$refused" ] || return 1
  read_snapshot | tar -x --no-same-owner $gzip_flag -f - -C / -- "${wanted[@]}" || return 1
  for path in "${wanted[@]}"; do
    if [ -L "/$path" ]; then
      refused="/$path itself is a symbolic link"
      return 1
    fi
  done
  (cd / && chmod -R ug-s -- "${wanted[@]}")
  if [ "$verifier_is_root" = 1 ]; then
    (cd / && chmod -R go-w -- "${wanted[@]}")
  fi
  return 0
}

# A submission that cannot be unpacked is an invalid grade, and the agent is told why in the file
# it is shown, when the task has one.
if ! unpack; then
  reason="the submission could not be unpacked${refused:+: $refused}"
  echo "$reason" >&2
  echo '{"valid": 0}' > /logs/verifier/reward.json
  if [ -n "${ARX_JUDGE_SHOWN_FILE:-}" ]; then
    echo "invalid: $reason" > "/logs/verifier/$ARX_JUDGE_SHOWN_FILE"
  fi
  exit 0
fi
if [ "$verifier_is_root" = 1 ]; then
  exec bash /tests/test.sh
fi
home=$(getent passwd "$user" | cut -d: -f6)
exec setpriv --reuid="$(id -u "$user")" --regid="$(id -g "$user")" --init-groups \\
  env HOME="${home:-/tmp}" USER="$user" bash /tests/test.sh
"""

LOG_TAIL_CHARS = 4000
SHOWN_TEXT_CHARS = 64_000

# Modal returns a spawned call's result inline only up to 8 KiB; anything larger it uploads to
# blob storage from inside the container, which a grading container without network cannot reach.
PACKED_RESULT_BYTES = 7_500
REPORT_FILE = "report.json"

# The largest report.json that is kept with a record. The reports of the tasks so far run from
# under a kilobyte to a few hundred kilobytes. A larger one is left out whole, since a JSON file
# that was cut no longer parses.
MAX_REPORT_BYTES = 2_000_000

# A report leaves a Modal grading container compressed and in pieces of this size, as the items of
# a queue. Modal takes an item of up to 1 MiB from a container without network (1,044,480 bytes
# went through and 1,052,672 were refused, measured 2026-11-11), and a report of the largest size
# in four such pieces took a twentieth of a second.
REPORT_PIECE_BYTES = 512 * 1024

# Where a record keeps its verifier's folder: as the folder itself on a box judge, as one archive
# of it on a Modal judge (a v1 volume takes at most 500,000 files, and a judge keeps every grade
# of every run of its task), and as the folder again in a pulled run.
VERIFIER_FOLDER = "verifier"
VERIFIER_ARCHIVE = "verifier.tar.gz"

# The largest verifier.tar.gz a Modal grade keeps. The v1.1 graders' outputs run from kilobytes
# to a few megabytes (gzipped generations, a dozen screenshots, a positions trace), so this leaves
# room for a hundred times that, and a grade packs and sends it in about 12 seconds (220 MB of
# incompressible files took 10.4 s, measured 2026-11-20). What does not fit is left out file by
# file, the smallest files first in, and the record's note names what was left out.
MAX_VERIFIER_PACKED_BYTES = 256 * 1024**2

# The most of the folder that is read to pack it, compressed or not: it bounds the time packing
# takes in the grading container (at the rate above, under two minutes, well inside the 600 s a
# grading function has past the grade's own timeout) and what one archive unpacks to on a pull.
MAX_VERIFIER_READ_BYTES = 2 * 1024**3

# The most files one grade keeps, and how many of those left out a note names (it counts all).
MAX_VERIFIER_FILES = 100_000
LISTED_OMISSIONS = 100

# A packed folder leaves a Modal grading container through the reports queue. Modal's queue takes
# an item of up to 1 MiB and a partition of up to 5,000 items and 64 MiB, and clears a partition
# 24 hours after its last put (modal.Queue reference, read 2026-11-20). So the archive goes in
# pieces of 768 KiB, 64 to a partition (48 MiB), in partitions of their own beside the report's
# (verifier_partition), and a few pieces at a time are in memory at either end.
VERIFIER_PIECE_BYTES = 768 * 1024
VERIFIER_PIECES_PER_PARTITION = 64
VERIFIER_BATCH_PIECES = 8
PARTITION_BYTES = VERIFIER_PIECE_BYTES * VERIFIER_PIECES_PER_PARTITION
VERIFIER_PARTITIONS = math.ceil(MAX_VERIFIER_PACKED_BYTES / PARTITION_BYTES)

# What a submission may unpack to when its task's upload limit is lower (max_unpacked_bytes).
MIN_UNPACKED_LIMIT_BYTES = 16 * 1024**3

# How often a grade's memory is read while it runs (run_watched).
MEMORY_POLL_SECONDS = 0.02

# A grade is stopped when the disk its container writes to has less free than this, or less than
# a quarter of what was free when it started. A Modal grading container's disk is an overlay of
# 512 GiB, and the code a grade runs could fill it in minutes (about 1-2.5 GB/s, measured
# 2026-11-13); a grader that then cannot write its reward leaves a failed grade, and the memory
# watch does not see disk.
DISK_FLOOR_BYTES = 8 * 1024**3

# A grade is stopped when its container holds more processes than this. A Modal container has no
# limit of its own below the kernel's 65,536, and at that point root cannot start a process to
# end the grade (measured 2026-11-13); real grades run tens.
MAX_PROCESSES = 4096


def unmet_cpu_flags(wanted: tuple[str, ...], present: list[str]) -> list[str]:
    """The task's CPU flags a host does not meet, given the flags its /proc/cpuinfo lists: a flag
    the host lacks, or a flag written with a leading ! (one the host must not have) that it has.
    The second kind pins the hosts without a newer instruction set, which a list of flags to have
    cannot name."""
    unmet = []
    for flag in wanted:
        must_be_absent = flag.startswith("!")
        is_present = flag.removeprefix("!") in present
        if is_present == must_be_absent:
            unmet.append(flag)
    return unmet


def artifact_paths(artifacts: tuple[Artifact, ...]) -> str:
    """The task's artifact paths as the grade script reads them: one per line, relative to / (the
    names they have in a snapshot)."""
    return "\n".join(artifact.source.strip("/") for artifact in artifacts)


class GradeError(Exception):
    """The verifier did not produce a reward: a grading fault, not a score. `kept` says what
    became of the grade's report and verifier folder, which are kept even then: their notes under
    the record's own field names ("report", "verifier"), for the server to record with the
    failure."""

    def __init__(self, message: str, kept: dict[str, dict] | None = None) -> None:
        super().__init__(message)
        self.kept = kept or {}


def read_reward(verifier_dir: Path) -> dict[str, float]:
    json_path = verifier_dir / "reward.json"
    text_path = verifier_dir / "reward.txt"
    if json_path.is_file():
        value = json.loads(json_path.read_text())
    elif text_path.is_file():
        value = float(text_path.read_text().strip())
    else:
        raise GradeError("the verifier wrote no reward.json or reward.txt")

    reward = value if isinstance(value, dict) else {"reward": value}
    return {
        key: float(number)
        for key, number in reward.items()
        if isinstance(number, (int, float)) and math.isfinite(number)
    }


def snapshot_in(record_dir: Path) -> Path:
    """A record's snapshot: its folder of parts when it came in parts, else the one file."""
    parts = record_dir / "snapshot.parts"
    return parts if parts.is_dir() else record_dir / "snapshot.tar.gz"


def close_to_owner(path: Path) -> None:
    """Leave a snapshot (one file, or a folder of parts) or a folder of them to its owner alone.
    A grader may run the submission's code under another account, which must not read the
    submission's own tarball or another run's waiting beside it."""
    path.chmod(0o700 if path.is_dir() else 0o600)


def close_host_files(root: Path) -> list[str]:
    """Take the write bit for other accounts off everything under `root` that has it, and return
    what was closed. A Modal container carries the host's own folder, and a file there that any
    account can write (its lock file is one) is a place where one step of a grade can leave
    something for a later step, however well the task keeps its own folders apart. A link is left
    alone, a folder on another file system is not entered (a volume mounted there is not the
    host's), and a path that cannot be changed is passed over: this narrows what a submission's
    code can reach, and is never a fault of the grade."""
    device = _device(root)
    if device is None:
        return []
    closed = []
    for folder, folders, files in os.walk(root):
        # As `find -xdev` does, only a folder is asked for its device: a file of an overlay can
        # name the device of the layer it sits in, which is not its folder's.
        folders[:] = [name for name in folders if _device(Path(folder) / name) == device]
        for name in (*folders, *files):
            path = Path(folder) / name
            try:
                mode = path.lstat().st_mode
                if stat.S_ISLNK(mode) or not mode & stat.S_IWOTH:
                    continue
                path.chmod(stat.S_IMODE(mode) & ~stat.S_IWOTH)
            except OSError:
                continue
            closed.append(str(path))
    return closed


def _device(path: Path) -> int | None:
    """The file system a path is on, or None when the path cannot be read."""
    try:
        return path.lstat().st_dev
    except OSError:
        return None


def snapshot_path(directory: Path, name: str) -> Path:
    """The snapshot `name` in `directory` (a file, or a folder of parts), where the judge left it
    for grading. One that is not there is a grading fault, not a score."""
    path = directory / name
    if not path.exists():
        raise GradeError(f"no snapshot {name} where the judge leaves them for grading")
    return path


def max_unpacked_bytes(max_submission_gb: float) -> int:
    """The most a task's submission may unpack to (the grade script's ARX_MAX_UNPACKED_BYTES):
    16 GiB, or the task's upload limit when that is larger, since a task that takes a checkpoint
    sends it as a plain tar, which unpacks to its own size. calcium-source-extraction's largest
    accepted file, 2.1 GB before compression (its task.toml), is well inside it."""
    return max(MIN_UNPACKED_LIMIT_BYTES, int(max_submission_gb * 1024**3))


def memory_margin_mb(limit_mb: int) -> int:
    """How far below its container's memory limit a grade is stopped: a sixteenth of the limit,
    from 256 MiB to 1 GiB. On Modal (measured 2026-11-12) a process growing as fast as it could
    went at most 173 MB past a watch reading every 50 ms on one CPU, and 13 MB and 64 MB (two
    probes) past one reading every 20 ms on two."""
    return min(1024, max(256, limit_mb // 16))


def container_memory_mb() -> tuple[int, int] | None:
    """This container's memory and how much of it is in use, in MiB, from /proc/meminfo (None
    without one). In a Modal container MemTotal is the container's limit, and the use counts what
    Modal's limit counts: processes' memory, not files written to disk."""
    try:
        text = Path("/proc/meminfo").read_text()
    except OSError:
        return None
    values = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        if name in ("MemTotal", "MemAvailable"):
            values[name] = int(rest.split()[0]) // 1024
    if len(values) < 2:
        return None
    return values["MemTotal"], values["MemTotal"] - values["MemAvailable"]


def process_tree(root: int) -> list[int]:
    """`root` and every process descended from it, through the parent links in /proc (only
    `root` without /proc). A grader that runs the submission's code in a session of its own
    (start_new_session) takes it out of the grade's process group, but not out of this tree."""
    children: dict[int, list[int]] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        entries = []
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            stat_line = Path(f"/proc/{entry}/stat").read_text()
        except OSError:
            continue
        parent = int(stat_line.rsplit(")", 1)[1].split()[1])
        children.setdefault(parent, []).append(int(entry))

    tree, waiting = [], [root]
    while waiting:
        pid = waiting.pop()
        tree.append(pid)
        waiting.extend(children.get(pid, []))
    return tree


def free_disk_bytes(path: str = "/") -> int | None:
    """Free bytes on the filesystem holding `path`, as an unprivileged account sees it."""
    try:
        status = os.statvfs(path)
    except OSError:
        return None
    return status.f_bavail * status.f_frsize


def process_count() -> int:
    """How many processes this container holds (its /proc lists processes, not threads)."""
    try:
        return sum(1 for entry in os.listdir("/proc") if entry.isdigit())
    except OSError:
        return 0


def kill_other_accounts() -> None:
    """Kill every process not run by root, a few passes over /proc. Graders run a submission's
    code under accounts of their own; a process that leaves the grade's tree (a fork bomb's
    children, adopted by PID 1) is still one of those accounts'. Only for a grading container,
    which holds one grade, so nothing else runs under them; run_watched asks for it only there,
    and it does nothing unless this process is root."""
    if os.geteuid() != 0:
        return
    for _ in range(5):
        found = False
        try:
            entries = os.listdir("/proc")
        except OSError:
            return
        for entry in entries:
            if not entry.isdigit():
                continue
            try:
                if os.stat(f"/proc/{entry}").st_uid == 0:
                    continue
                os.kill(int(entry), signal.SIGKILL)
                found = True
            except (OSError, ValueError):
                continue
        if not found:
            return


def stop_grade(process: subprocess.Popen, in_grading_container: bool = False) -> None:
    """Kill everything the grade started: its process group and its whole process tree, and in a
    grading container also what its accounts left running outside the tree."""
    tree = process_tree(process.pid)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    for pid in tree:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if in_grading_container:
        kill_other_accounts()
    process.wait()


def run_watched(
    argv: list[str],
    env: dict[str, str],
    timeout_sec: float,
    memory_limit_mb: int | None,
    in_grading_container: bool = False,
) -> tuple[str, str]:
    """Run a grade and return its output (standard output, then standard error) and, when it was
    stopped for its memory, its disk or its processes, why ("" when it was not).

    On Modal a container that goes over its memory limit is killed whole, this process with it,
    and Modal starts the call again (about eight times in a probe) before it fails with "Server
    has lost track of input". That reads as a fault of the judge: the record is failed, and the
    same bytes may be sent again. So the grade's memory is read every MEMORY_POLL_SECONDS and the
    grade is stopped memory_margin_mb short of the limit, which leaves this process to say why.
    The watch is on only where /proc/meminfo describes this container (its MemTotal is no more
    than the limit the grade was given), as in a Modal container. The disk and the number of
    processes are read as often, with the same end: a grade that fills the disk
    (DISK_FLOOR_BYTES) or starts more than MAX_PROCESSES processes is stopped while the grader
    can still say why, instead of the grader failing to write its reward or root failing to start
    a process. Those two watches, and the killing of what the grade's accounts left behind, are
    only for a grading container (`in_grading_container`), where the disk and /proc are the
    grade's own. A grade past timeout_sec is stopped and raises GradeError, a grading fault, as
    before."""
    memory = container_memory_mb() if memory_limit_mb else None
    watched = memory is not None and memory[0] <= memory_limit_mb
    limit_mb = memory[0] if watched else 0
    stop_at_mb = limit_mb - memory_margin_mb(limit_mb)
    free_at_start = free_disk_bytes() if in_grading_container else None
    disk_floor = min(DISK_FLOOR_BYTES, free_at_start // 4) if free_at_start else 0
    deadline = time.monotonic() + timeout_sec
    why = ""

    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        process = subprocess.Popen(
            argv,
            stdout=stdout,
            stderr=stderr,
            env=env,
            start_new_session=True,
        )
        while True:
            try:
                process.wait(timeout=MEMORY_POLL_SECONDS)
                break
            except subprocess.TimeoutExpired:
                pass
            if time.monotonic() > deadline:
                stop_grade(process, in_grading_container)
                raise GradeError(f"grading took longer than {timeout_sec:g}s")
            in_use = container_memory_mb() if watched else None
            if in_use and in_use[1] > stop_at_mb:
                stop_grade(process, in_grading_container)
                why = (
                    f"the grade was stopped with {in_use[1]} MiB of memory in use, near the"
                    f" {limit_mb} MiB its container has (a grade may use up to {stop_at_mb} MiB)"
                )
                break
            free = free_disk_bytes() if disk_floor else None
            if free is not None and free < disk_floor:
                stop_grade(process, in_grading_container)
                why = (
                    f"the grade was stopped with {free / 1024**3:.1f} GiB of disk left: what it"
                    f" ran filled the disk (a grade may leave no less than"
                    f" {disk_floor / 1024**3:.1f} GiB free)"
                )
                break
            processes = process_count() if in_grading_container else 0
            if processes > MAX_PROCESSES:
                stop_grade(process, in_grading_container)
                why = (
                    f"the grade was stopped with {processes} processes running: what it ran"
                    f" started more than the {MAX_PROCESSES} a grade may have"
                )
                break

        stdout.seek(0)
        stderr.seek(0)
        output = stdout.read() + stderr.read()
    return output.decode(errors="replace"), why


def grade_here(
    snapshot: Path,
    timeout_sec: int,
    env: dict[str, str] | None = None,
    memory_limit_mb: int | None = None,
) -> dict:
    """Grade in this container (used by the Modal grading function, one fresh container each),
    with `env` (a tool call's name and options, the unpacked size limit) added to the grade's
    environment. A grade stopped for its memory, its disk or its processes (run_watched) is an
    invalid grade that says why."""
    work = Path(tempfile.mkdtemp(prefix="arx-grade-"))
    script_path = work / "grade.sh"
    script_path.write_text(GRADE_SCRIPT)

    environment = dict(os.environ, ARX_SNAPSHOT=str(snapshot), **(env or {}))
    argv = ["bash", str(script_path)]
    output, stopped = run_watched(
        argv,
        environment,
        timeout_sec,
        memory_limit_mb,
        in_grading_container=True,
    )

    if stopped:
        log_tail = f"{output}\n{stopped}\n"[-LOG_TAIL_CHARS:]
        return {
            "reward": {"valid": 0},
            "log_tail": log_tail,
            "shown_text": f"invalid: {stopped}",
        }
    return grade_result(Path("/logs/verifier"), output)


def pack_result(result: dict) -> bytes:
    """The result compressed to fit a spawned call's inline limit. When it does not fit, the log
    tail is shortened and the middle of the shown text is cut, keeping its beginning (the run
    card) and its end, with a note of how much was cut. When the reward itself is too large (a
    grader that names a key for each of the submission's own things), it keeps only the keys the
    judge scores with (essential_reward) and the shown text says so."""

    def encode(value: dict) -> bytes:
        return zlib.compress(json.dumps(value).encode(), 9)

    packed = encode(result)
    shown = result.get("shown_text", "")
    keep = len(shown)
    while len(packed) > PACKED_RESULT_BYTES and keep > 1000:
        keep = int(keep * 0.8)
        trimmed = {**result, "log_tail": result.get("log_tail", "")[-1000:]}
        if shown:
            cut = len(shown) - keep
            note = f"\n... ({cut} characters cut here to fit the grade's size limit) ...\n"
            trimmed["shown_text"] = shown[: keep // 2] + note + shown[-(keep - keep // 2) :]
        packed = encode(trimmed)
    reward = result.get("reward")
    if len(packed) > PACKED_RESULT_BYTES and isinstance(reward, dict):
        kept = essential_reward(reward)
        note = (
            f"(the grade's reward had {len(reward)} keys, too many to return; only"
            f" {', '.join(sorted(kept)) or 'none'} were kept)"
        )
        smaller = {
            **result,
            "reward": kept,
            "log_tail": result.get("log_tail", "")[-1000:],
            "shown_text": f"{note}\n{shown[:2000]}",
        }
        packed = encode(smaller)
    return packed


def essential_reward(reward: dict) -> dict:
    """The keys of a reward the judge scores and selects with: valid, the public and private
    scores (ARX_JUDGE_PUBLIC_KEY, ARX_JUDGE_PRIVATE_KEY, by default public and private) and a
    plain reward.txt's reward."""
    names = {
        "valid",
        "reward",
        os.environ.get("ARX_JUDGE_PUBLIC_KEY", "public"),
        os.environ.get("ARX_JUDGE_PRIVATE_KEY", "private"),
    }
    return {key: value for key, value in reward.items() if key in names}


def unpack_result(data: bytes | dict) -> dict:
    """A grade's result from pack_result, or the plain dict an older judge returned."""
    if isinstance(data, dict):
        return data
    return json.loads(zlib.decompress(data))


def grade_result(verifier_dir: Path, output: str) -> dict:
    """The reward and the end of the verifier's output; a missing reward keeps the output in the
    error, since that is where the reason is."""
    log_tail = output[-LOG_TAIL_CHARS:]
    try:
        reward = read_reward(verifier_dir)
    except (GradeError, ValueError) as error:
        raise GradeError(f"{error}; verifier output: {log_tail[-800:]}") from None
    result = {"reward": reward, "log_tail": log_tail}

    # The task's shown file (ARX_JUDGE_SHOWN_FILE), which the agent sees in full.
    shown_file = os.environ.get("ARX_JUDGE_SHOWN_FILE", "")
    if shown_file and (verifier_dir / shown_file).is_file():
        text = (verifier_dir / shown_file).read_text(errors="replace")
        result["shown_text"] = text[-SHOWN_TEXT_CHARS:]
    return result


def read_report(verifier_dir: Path) -> tuple[bytes | None, str]:
    """The grader's report.json as it wrote it, or None and why there is none to keep. The file
    is opened without following a link and without waiting on a pipe: whatever ran in the grade
    may have left something else under that name, and this is read by the judge."""
    path = verifier_dir / REPORT_FILE
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None, f"the grader wrote no {REPORT_FILE}"
    except OSError:
        return None, f"{REPORT_FILE} is not a plain file"

    status = os.fstat(descriptor)
    if not stat.S_ISREG(status.st_mode):
        os.close(descriptor)
        return None, f"{REPORT_FILE} is not a plain file"
    with os.fdopen(descriptor, "rb") as handle:
        data = handle.read(MAX_REPORT_BYTES + 1)

    size = max(status.st_size, len(data))
    if size > MAX_REPORT_BYTES:
        over = f"{size:,} bytes, over the {MAX_REPORT_BYTES:,} that are kept"
        return None, f"{REPORT_FILE} is {over}"
    try:
        json.loads(data)
    except (ValueError, RecursionError):
        return None, f"{REPORT_FILE} is not JSON"
    return data, ""


def report_note(data: bytes | None, why: str = "") -> dict:
    """What a record says of its report: that it is kept, with its size and hash, or that there
    is none and why. This note is all of a report that a record's JSON ever holds."""
    if data is None:
        return {"kept": False, "why": why}
    return {"kept": True, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def write_report(record_dir: Path, data: bytes) -> None:
    """The report as a file of its own in the record's folder, beside the snapshot and with the
    modes of the record, which `arx pull` copies as the box's user."""
    temporary = record_dir / f"{REPORT_FILE}.tmp"
    temporary.write_bytes(data)
    temporary.replace(record_dir / REPORT_FILE)


def keep_report(record_dir: Path, verifier_dir: Path) -> dict:
    """Keep the report a grade left in `verifier_dir` with its record, and return what the record
    says of it (report_note). Used by a box judge, whose verifier folders are on its own disk. A
    report that cannot be kept is never a fault of the grade."""
    try:
        data, why = read_report(verifier_dir)
        if data is not None:
            write_report(record_dir, data)
    except OSError as error:
        data, why = None, f"{REPORT_FILE} could not be kept: {error}"
    return report_note(data, why)


def report_parcel(verifier_dir: Path) -> list[bytes]:
    """The report as it leaves a Modal grading container: its note as JSON, with the number of
    pieces, then the report compressed and cut into pieces of REPORT_PIECE_BYTES. Without a
    report to keep the parcel is the note alone, which says why."""
    data, why = read_report(verifier_dir)
    note = report_note(data, why)
    if data is None:
        return [json.dumps(note).encode()]
    packed = zlib.compress(data, 6)
    pieces = [
        packed[start : start + REPORT_PIECE_BYTES]
        for start in range(0, len(packed), REPORT_PIECE_BYTES)
    ]
    return [json.dumps({**note, "pieces": len(pieces)}).encode(), *pieces]


def store_report(record_dir: Path, parcel: list[bytes]) -> dict:
    """Put a parcel's report in the record's folder and return what the record says of it. A
    parcel that did not arrive whole is no report: nothing is written, and the note says why. An
    empty parcel after the report was already stored (a judge that restarted between reading the
    parcel and saving the record) is answered from the file."""
    missing = "no report arrived from the grading container"
    stored = record_dir / REPORT_FILE
    if not parcel:
        return report_note(stored.read_bytes()) if stored.is_file() else report_note(None, missing)
    try:
        note = json.loads(parcel[0])
        if not note["kept"]:
            return report_note(None, str(note["why"])[:300])
        pieces = parcel[1:]
        if len(pieces) != note["pieces"]:
            arrived = f"{len(pieces)} of its {note['pieces']} pieces arrived"
            return report_note(None, f"the report did not arrive whole: {arrived}")

        # Unpacked no further than the limit, whatever the pieces hold, and taken only when it is
        # the whole of what was packed and has the size and hash the note came with.
        unpacker = zlib.decompressobj()
        data = unpacker.decompress(b"".join(pieces), MAX_REPORT_BYTES + 1)
        whole = report_note(data)
        ended = unpacker.eof and not unpacker.unused_data
        if not ended or whole != {key: note[key] for key in whole}:
            return report_note(None, "the report did not arrive as it was sent")
        write_report(record_dir, data)
        return whole
    except (ValueError, KeyError, TypeError, zlib.error, OSError) as error:
        return report_note(None, f"the report could not be read: {type(error).__name__}")


class VerifierFull(Exception):
    """A file being packed took the archive past MAX_VERIFIER_PACKED_BYTES."""


def omission(path: str, size: int, why: str) -> dict:
    """One entry of what a note says was left out of a verifier's folder."""
    return {"path": path[:300], "bytes": size, "why": why}


def verifier_files(verifier_dir: Path) -> tuple[list[tuple[str, int]], list[dict]]:
    """The plain files of a verifier's folder as (path relative to it, size), the smallest first,
    and what is left out because it is not a plain file (a link, a pipe, a device) or cannot be
    read. A link is never followed: whatever the grade ran may have left one to a file of the
    grader's or of the judge's, and this is read as root."""
    files: list[tuple[str, int]] = []
    omitted: list[dict] = []
    for folder, folders, names in os.walk(verifier_dir):
        base = Path(folder)

        # os.walk does not enter a link to a folder, but lists it with the folders.
        linked = [name for name in folders if (base / name).is_symlink()]
        for name in (*linked, *names):
            path = base / name
            relative = path.relative_to(verifier_dir).as_posix()
            try:
                status = path.lstat()
            except OSError as error:
                omitted.append(omission(relative, 0, f"could not be read: {type(error).__name__}"))
                continue
            if stat.S_ISREG(status.st_mode):
                files.append((relative, status.st_size))
            else:
                omitted.append(omission(relative, 0, "not a plain file"))

    files.sort(key=lambda entry: (entry[1], entry[0]))
    return files, omitted


def verifier_note(
    files: int,
    size: int,
    omitted: list[dict],
    archive: Path | None = None,
) -> dict:
    """What a record says of its verifier's folder: how many files and bytes are kept, the
    archive's size and hash when it is kept as one (a Modal judge), and what was left out and
    why, the first LISTED_OMISSIONS by name and all of them counted. This note is all of the
    folder that a record's JSON ever holds."""
    note = {"kept": True, "files": files, "bytes": size}
    if archive is not None:
        note["packed_bytes"] = archive.stat().st_size
        note["sha256"] = file_sha256(archive)
    if omitted:
        note["omitted_files"] = len(omitted)
        note["omitted_bytes"] = sum(entry["bytes"] for entry in omitted)
        note["omitted"] = omitted[:LISTED_OMISSIONS]
    return note


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def keep_verifier(verifier_dir: Path) -> dict:
    """The note of a box judge's verifier folder, which is kept whole where the grade left it.
    What a pull copies of it is its plain files, as a Modal judge's archive holds."""
    try:
        files, omitted = verifier_files(verifier_dir)
    except OSError as error:
        return {"kept": False, "why": f"the verifier folder could not be read: {error}"}
    size = sum(file_size for _, file_size in files)
    return verifier_note(len(files), size, omitted)


def pack_verifier(verifier_dir: Path, archive: Path) -> dict:
    """Pack a Modal grade's verifier folder into `archive` and return its note (verifier_note).
    The archive is a tar.gz whose every file is a gzip member of its own, which tar and Python
    read as one: a file that would take it past MAX_VERIFIER_PACKED_BYTES is cut off again at
    its own start and left out, and the files after it are still tried. A file is also left out
    past MAX_VERIFIER_FILES files or MAX_VERIFIER_READ_BYTES read, or when it cannot be read; the
    note names each. Nothing here fails the grade."""
    if not verifier_dir.is_dir():
        return {"kept": False, "why": "the grade left no verifier folder"}

    files, omitted = verifier_files(verifier_dir)
    end = gzip_member(b"\0" * (2 * tarfile.BLOCKSIZE))
    room = MAX_VERIFIER_PACKED_BYTES - len(end)
    kept_files = kept_bytes = read_bytes = 0
    with archive.open("wb") as stream:
        for relative, size in files:
            start = stream.tell()
            why = ""
            if kept_files >= MAX_VERIFIER_FILES:
                why = f"past the {MAX_VERIFIER_FILES:,} files a grade keeps"
            elif read_bytes + size > MAX_VERIFIER_READ_BYTES:
                why = f"past the {MAX_VERIFIER_READ_BYTES:,} bytes a grade's folder is read to"
            else:
                read_bytes += size
                try:
                    kept_bytes += append_member(stream, verifier_dir / relative, relative, room)
                    kept_files += 1
                except VerifierFull:
                    why = f"past the {MAX_VERIFIER_PACKED_BYTES:,} packed bytes a grade keeps"
                except (OSError, ValueError) as error:
                    why = f"could not be read: {error}"[:200]
            if why:
                stream.seek(start)
                stream.truncate()
                omitted.append(omission(relative, size, why))
        stream.write(end)

    return verifier_note(kept_files, kept_bytes, omitted, archive)


def gzip_member(data: bytes) -> bytes:
    compressor = zlib.compressobj(6, zlib.DEFLATED, 31)
    return compressor.compress(data) + compressor.flush()


def append_member(stream: BinaryIO, path: Path, name: str, room: int) -> int:
    """Append one plain file to a packed verifier folder as a gzip member (its tar header, its
    bytes and the padding to a tar block) and return its size. Opened without following a link
    and without waiting on a pipe, and read to the size it had when opened, so a file that grows
    meanwhile is kept as it was. Raises VerifierFull once the stream is past `room`."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as handle:
        status = os.fstat(handle.fileno())
        if not stat.S_ISREG(status.st_mode):
            raise ValueError("not a plain file")

        info = tarfile.TarInfo(name)
        info.size = status.st_size
        info.mtime = int(status.st_mtime)
        info.mode = 0o644
        compressor = zlib.compressobj(6, zlib.DEFLATED, 31)
        stream.write(compressor.compress(info.tobuf(tarfile.PAX_FORMAT, "utf-8", "strict")))

        remaining = info.size
        while remaining:
            chunk = handle.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise ValueError("the file shrank while it was packed")
            stream.write(compressor.compress(chunk))
            remaining -= len(chunk)
            if stream.tell() > room:
                raise VerifierFull

        padding = b"\0" * (-info.size % tarfile.BLOCKSIZE)
        stream.write(compressor.compress(padding) + compressor.flush())
    if stream.tell() > room:
        raise VerifierFull
    return info.size


def verifier_partition(report_key: str, index: int) -> str:
    """The reports queue's partition for piece batch `index` of a grade's packed folder."""
    return f"{report_key}-verifier-{index}"


def verifier_parcel(note: dict, archive: Path) -> Iterator[tuple[int, list[bytes]]]:
    """A packed verifier folder as it leaves a Modal grading container: batches of queue items,
    each with the index of the partition it goes in. The first item of partition 0 is the note
    as JSON; the archive follows in pieces of VERIFIER_PIECE_BYTES, VERIFIER_PIECES_PER_PARTITION
    to a partition. Without an archive the parcel is the note alone, which says why."""
    yield 0, [json.dumps(note).encode()]
    if not note.get("kept"):
        return

    with archive.open("rb") as handle:
        index = 0
        while True:
            # A batch never runs past the end of its partition.
            room = VERIFIER_PIECES_PER_PARTITION - index % VERIFIER_PIECES_PER_PARTITION
            batch = []
            while len(batch) < min(VERIFIER_BATCH_PIECES, room):
                piece = handle.read(VERIFIER_PIECE_BYTES)
                if not piece:
                    break
                batch.append(piece)
            if not batch:
                return
            yield index // VERIFIER_PIECES_PER_PARTITION, batch
            index += len(batch)


def clean_verifier_note(note: dict) -> dict:
    """A note that came out of a grading container, cut to the fields and sizes a record keeps:
    whatever a grade ran could have written it, and it goes into the record's JSON."""
    kept = {"kept": True}
    for key in ("files", "bytes", "packed_bytes", "omitted_files", "omitted_bytes"):
        if key in note:
            kept[key] = int(note[key])
    kept["sha256"] = str(note["sha256"])[:64]
    omitted = note.get("omitted") or []
    if omitted:
        kept["omitted"] = [
            omission(str(entry["path"]), int(entry["bytes"]), str(entry["why"])[:200])
            for entry in omitted[:LISTED_OMISSIONS]
        ]
    return kept


def store_verifier(record_dir: Path, first: list[bytes], pieces: Iterable[bytes]) -> dict:
    """Put a packed verifier folder that came through the reports queue beside the record as
    VERIFIER_ARCHIVE and return what the record says of it. `first` is what partition 0 held
    first (the note, or nothing), `pieces` the archive's pieces in order. An archive that did not
    arrive whole, with the size and hash its note gave, is not kept, and the note says why. An
    empty parcel after the archive was stored (a judge that restarted between reading the parcel
    and saving the record) is answered from the file."""
    stored = record_dir / VERIFIER_ARCHIVE
    if not first:
        if stored.is_file():
            return {
                "kept": True,
                "packed_bytes": stored.stat().st_size,
                "sha256": file_sha256(stored),
            }
        return {"kept": False, "why": "no verifier folder arrived from the grading container"}

    temporary = record_dir / f"{VERIFIER_ARCHIVE}.tmp"
    try:
        note = json.loads(first[0])
        if not note["kept"]:
            return {"kept": False, "why": str(note["why"])[:300]}

        # Taken no further than the size the note gives, and kept only when it is that size and
        # has that hash.
        expected = int(note["packed_bytes"])
        digest = hashlib.sha256()
        received = 0
        with temporary.open("wb") as handle:
            for piece in pieces:
                received += len(piece)
                if received > min(expected, MAX_VERIFIER_PACKED_BYTES):
                    break
                digest.update(piece)
                handle.write(piece)
        if received != expected or digest.hexdigest() != note["sha256"]:
            temporary.unlink()
            return {"kept": False, "why": "the verifier folder did not arrive as it was sent"}

        kept = clean_verifier_note(note)
        temporary.replace(stored)
        return kept
    except (ValueError, KeyError, TypeError, OSError) as error:
        temporary.unlink(missing_ok=True)
        return {
            "kept": False,
            "why": f"the verifier folder could not be read: {type(error).__name__}",
        }
