"""The judge on Modal: one app per task version, deployed by `arx run` (see arx/judges.py).

Three functions. `grade` runs the task's verifier on one submission, in a fresh container of the
grading image (single use, no network) with the compute the task declares for its verifier, and
the task's model repository mounted read-only: its folder of the shared `arx-models` volume (see
arx/models.py) at its place in the cache, and nothing else of the volume, which holds every
task's models. Modal mounts a volume at one place in a function, so a task that declares several
repositories still gets the whole volume.
`judge` is the web server, a single small container that owns the records on a volume and spawns
`grade` calls; it scales to zero when idle, and picks up grades in flight by their call ids.
`grade` reads its snapshot from that volume, since one sent as the call's argument fails past
about 80 MB ("Server has lost track of input"): the web server copies it into the volume's
grading folder, the only part a grading container mounts (read-only), so the code it grades never
sees the records and their private scores.
`sweep` runs every few minutes and, while any submission is queued or being graded, wakes the
judge, so everything submitted is graded and recorded even after the runs have ended and nobody
is reading (a sleeping judge records nothing and starts nothing).

A grade's report.json (grading.py) cannot come back with its result: a spawned call returns at
most about 8 KiB, more is uploaded to blob storage, and a grading container has no network to
upload with. Modal's own queues are still in its reach, so `grade` puts the report there in
pieces, in a partition named by a key only its call was given, and the web server takes the
pieces out again when it reads the result and writes them beside the record. The result itself
is the same bytes with a report as without one. The rest of the verifier's folder goes the same
way, packed (grading.pack_verifier), in partitions of its own under the same key. Both are sent
whether the grade gave a reward or failed, so a failed grade keeps what its grader wrote. Each
container of a grade sends under an attempt of its own (attempt_key), which its result names, so
a container that Modal lost mid-grade cannot stand in for the one that finished.

The grading container only hands bytes to the queue; the web server, which is trusted, is the one
that writes them to the state volume. A grading container mounts nothing it can write that other
grades share, and reads no other grade's outputs: a partition is opened only with its grade's
key. Nothing of the verifier's folder is in any answer of the judge (server.public_view).

Modal imports this module twice: on the laptop to deploy, and inside each container. The ARX_*
settings exist only on the laptop, so they are baked into both images' environment and read back
from there in the containers.

    ARX_TASK_DIR=... ARX_JUDGE_APP=... python -m modal deploy -m arx.judge.modal_app
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import modal

if TYPE_CHECKING:
    from fastapi import FastAPI

SETTING_NAMES = (
    "ARX_JUDGE_APP",
    "ARX_JUDGE_SECRET",
    "ARX_JUDGE_PUBLIC_KEY",
    "ARX_JUDGE_SCORED",
    "ARX_JUDGE_SHOWN_KEYS",
    "ARX_JUDGE_MAX_PARALLEL",
    "ARX_JUDGE_MAX_TOTAL",
    "ARX_JUDGE_MAX_GRADES",
    "ARX_JUDGE_QUEUE",
    "ARX_JUDGE_SHOWN_FILE",
    "ARX_GRADE_TIMEOUT_SEC",
    "ARX_GRADER_GPU",
    "ARX_GRADER_CPUS",
    "ARX_GRADER_MEMORY_MB",
    "ARX_GRADER_REGION",
    "ARX_GRADER_CPU_FLAGS",
    "ARX_TESTS_OWN_IMAGE",
    "ARX_VERIFIER_USER",
    "ARX_MODELS_VOLUME",
    "ARX_MODELS_MOUNT",
    "ARX_MODELS_FOLDERS",
    "ARX_ARTIFACT_PATHS",
    "ARX_JUDGE_TOOLS",
    "ARX_JUDGE_MAX_SUBMISSION_GB",
)
SETTINGS = {name: os.environ[name] for name in SETTING_NAMES if name in os.environ}

APP_NAME = SETTINGS["ARX_JUDGE_APP"]
TASK_DIR = Path(os.environ.get("ARX_TASK_DIR", "/task-not-available-in-containers"))
GRADE_TIMEOUT_SEC = int(SETTINGS.get("ARX_GRADE_TIMEOUT_SEC", "3600"))
GRADER_GPU = SETTINGS.get("ARX_GRADER_GPU") or None
GRADER_CPUS = float(SETTINGS.get("ARX_GRADER_CPUS", "2"))
GRADER_MEMORY_MB = int(SETTINGS.get("ARX_GRADER_MEMORY_MB", "8192"))
GRADER_REGION = SETTINGS.get("ARX_GRADER_REGION") or None
GRADER_CPU_FLAGS = tuple(SETTINGS.get("ARX_GRADER_CPU_FLAGS", "").split())

# How many containers a grade may be started in to find a host that meets GRADER_CPU_FLAGS. Of
# Modal's L40S hosts about one in four has avx512_bf16 (9 of 40 measured), so a task that pins it
# needs about four starts on average. The starts are not independent, though: Modal tends to start
# a grade again on the same kind of host. An H100 grade pinning !avx512f took up to 20 starts in
# wave 2 and failed after 30 in wave 3, with 4 of 12 H100 hosts measured right. A wrong host exits
# in seconds, so the margin costs little.
HOST_TRIES = 60

# How many containers a grade may be started in when Modal loses one mid-grade (a preemption, a
# lost host) and runs the grade again from the start. Each container gets the judge's whole time
# cap (the server counts it from the current container's start, ModalGrader.container_started),
# so this is what bounds a grade overall: at most MAX_GRADE_CONTAINERS caps of
# GRADE_TIMEOUT_SEC + 600 s, plus the wait for hosts. hutter s0011 lost four containers.
MAX_GRADE_CONTAINERS = 5

# How much of a failed grade's error its result carries: the end, where the reason is, and more
# than the record keeps (server._check keeps the last 1000 characters).
GRADE_ERROR_CHARS = 2000

# How long the judge's event loop may go without running before its watchdog ends the container.
JUDGE_WATCHDOG_SECONDS = 120.0

# How often `sweep` looks for pending work; the judge sleeps after 10 idle minutes.
SWEEP_MINUTES = 2
VERIFIER_ENV = json.loads(os.environ.get("ARX_VERIFIER_ENV", "{}"))
MODELS_ENV = json.loads(os.environ.get("ARX_MODELS_ENV", "{}"))
MODELS_VOLUME = SETTINGS.get("ARX_MODELS_VOLUME")

# The folders of the task's model repositories in that volume (models.modal_folders).
MODELS_FOLDERS = json.loads(SETTINGS.get("ARX_MODELS_FOLDERS", "[]"))

app = modal.App(APP_NAME)
state_volume = modal.Volume.from_name(f"{APP_NAME}-state", create_if_missing=True)

# Snapshots waiting for a grade, <run>/<agent>/<id>.tar.gz in the state volume (a name no run can
# have), and where `grade` mounts that folder alone.
GRADING_FOLDER = ".grading"
GRADING_MOUNT = Path("/arx/grading")

# The host's own folder in a container, closed to other accounts before a grade (grade).
HOST_FOLDER = Path("/__modal")
grading_volume = state_volume.with_mount_options(read_only=True, sub_path=f"/{GRADING_FOLDER}")

# Where a grade's verifier writes its reward, report and outputs (grading.GRADE_SCRIPT).
VERIFIER_DIR = Path("/logs/verifier")

# Where a grade's report waits between its grading container and the web server, each in a
# partition of its own. A partition is emptied by the read, and Modal clears one that nobody
# read a day after it was written.
reports_queue = modal.Queue.from_name(f"{APP_NAME}-reports", create_if_missing=True)

# One read takes a whole parcel: its note and at most four pieces (grading.report_parcel).
PARCEL_ITEMS = 16

# How many container starts one read of a grade's starts partition takes (announce_start).
START_READ_ITEMS = 16

# How many items one read of a verifier folder's partitions takes: a few pieces in memory at once.
VERIFIER_READ_ITEMS = 8

# A Dockerfile that asks for the build secret hf_token (a private Hugging Face download) is built
# with the named secret arx keeps from the deploying machine's token (judges.py; set at deploy
# only). Modal's builder skips RUN --mount secrets and gives it as the variable HF_TOKEN.
BUILD_SECRET_NAME = os.environ.get("ARX_BUILD_SECRET")
build_secrets = [modal.Secret.from_name(BUILD_SECRET_NAME)] if BUILD_SECRET_NAME else []

# The grading image is built exactly as Harbor builds a verifier: from tests/ when it has its own
# Dockerfile, otherwise the environment image with tests/ at /tests.
if SETTINGS.get("ARX_TESTS_OWN_IMAGE") == "1":
    grading_image = modal.Image.from_dockerfile(
        TASK_DIR / "tests" / "Dockerfile",
        context_dir=TASK_DIR / "tests",
        secrets=build_secrets,
    )
else:
    grading_image = modal.Image.from_dockerfile(
        TASK_DIR / "environment" / "Dockerfile",
        context_dir=TASK_DIR / "environment",
        secrets=build_secrets,
    ).add_local_dir(TASK_DIR / "tests", "/tests", copy=True)
grading_env = {**SETTINGS, **MODELS_ENV, **VERIFIER_ENV}

# Modal's builder cannot read an ENV line whose value holds an apostrophe. The settings that are
# JSON carry theirs as escapes (task.json_for_env), so one left here is a plain value of the
# task's, and saying which is kinder than a build that fails on a line of a generated Dockerfile.
# Checked where the images are built, on the deploying machine: in a container the settings are
# read back from the image, where an escape has become the apostrophe again.
DEPLOYING = "ARX_TASK_DIR" in os.environ
with_apostrophe = sorted(name for name, value in grading_env.items() if "'" in str(value))
if DEPLOYING and with_apostrophe:
    names = ", ".join(with_apostrophe)
    raise ValueError(f"{names}: a value baked into a Modal image cannot hold an apostrophe")
grading_image = grading_image.env(grading_env).add_local_python_source("arx")
grading_volumes = {str(GRADING_MOUNT): grading_volume}
if MODELS_VOLUME and len(MODELS_FOLDERS) == 1:
    # The task's one repository, alone, at the path it has when the whole volume is mounted: no
    # other task's model is in the container for the code a grade runs to read.
    models_folder = MODELS_FOLDERS[0]
    models_volume = modal.Volume.from_name(MODELS_VOLUME)
    grading_volumes[f"{SETTINGS['ARX_MODELS_MOUNT']}/{models_folder}"] = (
        models_volume.with_mount_options(read_only=True, sub_path=f"/{models_folder}")
    )
elif MODELS_VOLUME and MODELS_FOLDERS:
    # Modal refuses a function that mounts one volume at two places, so several repositories
    # cannot each be mounted alone: such a task gets the whole volume, as every task once did.
    models_volume = modal.Volume.from_name(MODELS_VOLUME).read_only()
    grading_volumes[SETTINGS["ARX_MODELS_MOUNT"]] = models_volume

web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi==0.115.*")
    .env({**SETTINGS, "ARX_JUDGE_STATE": "/state"})
    .add_local_python_source("arx")
)


@app.function(
    image=grading_image,
    gpu=GRADER_GPU,
    volumes=grading_volumes,
    # Request and limit alike, as the box judge's docker --cpus and --memory: a grade gets what the
    # task declares and no more, so timed grades do not depend on how busy the host is.
    cpu=(GRADER_CPUS, GRADER_CPUS),
    memory=(GRADER_MEMORY_MB, GRADER_MEMORY_MB),
    # Pinned when the task names a region, so every grade runs on the same kind of host.
    region=GRADER_REGION,
    timeout=GRADE_TIMEOUT_SEC + 600,
    # Modal may preempt a Function and run it again from the start, which costs a long grade its
    # whole time so far (and can run it past the judge's cap). A CPU grade is kept from that, at 3x
    # the price of its CPU and memory; Modal offers no such option for a GPU Function. Not when the
    # task pins CPU flags: Modal's non-preemptible CPU hosts are nearly all of one kind (1 of 20
    # measured had vaes without avx512f, against 15 of 20 preemptible), so a grade that pins
    # another kind could not find a host in HOST_TRIES starts (hutter and ca1 in wave 3).
    nonpreemptible=GRADER_GPU is None and not GRADER_CPU_FLAGS,
    block_network=True,
    # No container cap: the web server starts at most max_parallel grades for each run (and
    # max_total in all, when a launcher set one), and runs sharing this app must not wait on one
    # another beyond that.
    single_use_containers=True,
)
def grade(
    snapshot_name: str,
    env: dict[str, str] | None = None,
    report_key: str | None = None,
) -> bytes:
    """Grade one snapshot of the grading folder, named <run>/<agent>/<id>.tar.gz, with `env` added
    to the grade's environment (a tool call's name and options). On a host whose CPU does not
    meet the task's flags it grades nothing and says so at once, and ModalGrader starts it again.
    The grader's report.json and the rest of its verifier folder go to the reports queue under
    `report_key` and this container's own attempt (attempt_key), apart from the result, whether
    the grade gave a reward or failed; the result names the attempt. A grade that failed returns
    its error as {"error": ...} rather than raising it. The grade is stopped short of the
    container's memory limit (grading.run_watched)."""
    from arx.judge.grading import (
        close_host_files,
        grade_here,
        max_unpacked_bytes,
        pack_result,
        snapshot_path,
    )

    missing, model = missing_cpu_flags()
    if missing:
        return pack_result({"wrong_host": {"missing": missing, "cpu": model}})

    # This container's own name for what it sends. Modal runs a grade again from the start in a
    # new container when it loses one, and the container it lost sends what it had as it ends
    # (no report.json, a partial folder): under one key for both, the web server read that first.
    attempt = secrets.token_hex(6)
    outputs_key = attempt_key(report_key, attempt) if report_key else None
    if report_key:
        announce_start(report_key, attempt)
    try:
        # A fresh container already has the latest commit; the reload is for one that does not.
        grading_volume.reload()
        snapshot = snapshot_path(GRADING_MOUNT, snapshot_name)
        max_submission_gb = float(SETTINGS.get("ARX_JUDGE_MAX_SUBMISSION_GB", "1"))
        limits = {"ARX_MAX_UNPACKED_BYTES": str(max_unpacked_bytes(max_submission_gb))}
        closed = close_host_files(HOST_FOLDER)
        if closed:
            print(f"closed to other accounts: {', '.join(closed[:10])}", flush=True)
        grade_env = {**limits, **(env or {})}
        began = time.monotonic()
        result = grade_here(snapshot, GRADE_TIMEOUT_SEC, grade_env, GRADER_MEMORY_MB)
    except Exception as error:  # noqa: BLE001  a grading fault is the result, not the call's error
        # Returned, not raised: an error of the call itself is then always Modal's own, which
        # ModalGrader.check can tell apart from a grade that failed (polling_fault).
        return pack_result({"error": str(error)[-GRADE_ERROR_CHARS:], "attempt": attempt})
    finally:
        if outputs_key:
            send_report(outputs_key)
            send_verifier(outputs_key)

    # How long the grade itself ran in its container, for a record's timing: the rest of the
    # time between a submit and its score is the wait for a container and for a host.
    result["timing"] = {"grade_seconds": round(time.monotonic() - began, 1)}
    result["attempt"] = attempt
    return pack_result(result)


def starts_partition(report_key: str) -> str:
    """The reports queue's partition where each container of a grade says it started."""
    return f"{report_key}-starts"


def attempt_key(report_key: str, attempt: str) -> str:
    """The key one container of a grade sends its report and verifier folder under: the grade's
    key with the container's attempt. 32 + 1 + 12 characters, so its verifier partitions stay
    within Modal's 64."""
    return f"{report_key}-{attempt}"


def clean_attempt(value: object) -> str | None:
    """An attempt as a grading container gave it (announce_start, the result), if it is one: it
    goes into partition names, and whatever a grade ran could have written it."""
    if isinstance(value, str) and len(value) == 12 and set(value) <= set("0123456789abcdef"):
        return value
    return None


def announce_start(report_key: str, attempt: str) -> None:
    """Say in the reports queue that the grade started in this container, with when and under
    which attempt it sends its outputs (attempt_key). Modal runs a grade again from the start in
    a new container when it loses one, and the call looks the same from outside, so this is how
    the web server learns of each start (note_starts). Whatever goes wrong here is printed and
    the grade goes on: the cap then counts from an earlier start."""
    try:
        start = json.dumps({"at": time.time(), "attempt": attempt}).encode()
        reports_queue.put_many([start], partition=starts_partition(report_key))
    except Exception as error:  # noqa: BLE001  never a fault of the grade
        print(f"the start was not announced: {type(error).__name__}: {error}", flush=True)


def send_report(report_key: str) -> None:
    """Leave the grade's report in the reports queue for the web server. Whatever goes wrong here
    is printed and the grade goes on: the record then says that no report arrived."""
    from arx.judge.grading import report_parcel

    try:
        parcel = report_parcel(VERIFIER_DIR)
        reports_queue.put_many(parcel, partition=report_key)
    except Exception as error:  # noqa: BLE001  a report is never a fault of the grade
        print(f"the report was not sent: {type(error).__name__}: {error}", flush=True)


def send_verifier(report_key: str) -> None:
    """Leave the grade's verifier folder, packed, in the reports queue for the web server
    (grading.verifier_parcel). Whatever goes wrong here is printed and the grade goes on: the
    record then says that no verifier folder arrived."""
    from arx.judge.grading import pack_verifier, verifier_parcel, verifier_partition

    began = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="arx-verifier-") as work:
            archive = Path(work) / "verifier.tar.gz"
            note = pack_verifier(VERIFIER_DIR, archive)
            for index, items in verifier_parcel(note, archive):
                reports_queue.put_many(items, partition=verifier_partition(report_key, index))
        seconds = time.monotonic() - began
        print(f"verifier folder sent in {seconds:.1f}s: {json.dumps(note)[:500]}", flush=True)
    except Exception as error:  # noqa: BLE001  the verifier folder is never a fault of the grade
        print(f"the verifier folder was not sent: {type(error).__name__}: {error}", flush=True)


def missing_cpu_flags() -> tuple[list[str], str]:
    """The task's CPU flags this host does not meet, and its CPU model."""
    from arx.judge.grading import unmet_cpu_flags

    if not GRADER_CPU_FLAGS:
        return [], ""
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    flags = next((line.split(":", 1)[1].split() for line in lines if line.startswith("flags")), [])
    model = next(
        (line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")),
        "",
    )
    return unmet_cpu_flags(GRADER_CPU_FLAGS, flags), model


def polling_fault(error: BaseException) -> bool:
    """Whether an error from asking Modal about a grade's call is Modal's API failing to answer
    for now (a deadline it missed, a service that is away, a dropped connection), which says
    nothing of the call, and not an end of the call itself (its timeout, its cancel, a failure
    of its input). A grade never raises out of its call (it returns its error), so these are all
    Modal's own. hutter s0005 was failed by one such "Deadline exceeded" while its grade ran on
    and finished valid."""
    import grpclib

    passing = (
        modal.exception.ServiceError,
        modal.exception.InternalError,
        modal.exception.ResourceExhaustedError,
        modal.exception.ConnectionError,
        OSError,
    )
    if isinstance(error, passing):
        return True

    # A gRPC error Modal did not map to one of its own types.
    return isinstance(error, grpclib.GRPCError) and not isinstance(error, modal.exception.Error)


def remove(path: Path) -> None:
    """A grading copy, one file or a folder of parts."""
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


class ReportsQueue(Protocol):
    """The two things a ModalGrader does with the reports queue."""

    def get_many(self, n_values: int, block: bool = True, *, partition: str) -> list[bytes]:
        """Take up to n_values items out of a partition."""

    def clear(self, *, partition: str) -> None:
        """Empty a partition."""


class ModalGrader:
    """Grades by spawning `grade` on a copy of the record's snapshot in the grading folder,
    committed first so the grading container finds it; the call id is the handle. The copy is
    removed once the grade is in, and the server's next commit takes it off the volume.

    Each grade is given a key of its own, under which its container leaves the grader's report and
    its packed verifier folder in `reports`. When the result is in, both are taken out of the
    queue and written beside the record (grading.store_report, grading.store_verifier), and the
    result says what became of them under "report" and "verifier". A grade that failed keeps
    them too: the error it is raised with carries the two notes (GradeError.kept).

    A grade that landed on a host that does not meet the task's CPU flags is spawned again, up
    to HOST_TRIES times. The call in flight then differs from the handle the server keeps, so it
    is kept in the record's folder (HOST_FILE), with the tries so far, and check and cancel follow
    it."""

    HOST_FILE = "grade_call.json"

    def __init__(self, state_dir: Path, commit: Callable[[], None], reports: ReportsQueue) -> None:
        self.state_dir = state_dir
        self.commit = commit
        self.reports = reports

    def grading_copy(self, record_dir: Path) -> Path:
        from arx.judge.grading import snapshot_in

        name = record_dir.relative_to(self.state_dir).as_posix()
        suffix = ".parts" if snapshot_in(record_dir).is_dir() else ".tar.gz"
        return self.state_dir / GRADING_FOLDER / f"{name}{suffix}"

    def start(self, record_dir: Path, env: dict[str, str] | None = None) -> str:
        from arx.judge.grading import close_to_owner, snapshot_in

        copy = self.grading_copy(record_dir)
        copy.parent.mkdir(parents=True, exist_ok=True)
        snapshot = snapshot_in(record_dir)
        if snapshot.is_dir():
            shutil.rmtree(copy, ignore_errors=True)
            shutil.copytree(snapshot, copy)
        else:
            shutil.copyfile(snapshot, copy)

        # Every grading container mounts the whole grading folder, with the modes it has here.
        # Root alone reads it, so code a grader runs under another account sees neither its own
        # submission's tarball nor another run's.
        close_to_owner(self.state_dir / GRADING_FOLDER)
        close_to_owner(copy)
        self.commit()
        snapshot_name = copy.relative_to(self.state_dir / GRADING_FOLDER).as_posix()

        # Known to this server and to the grade's own call, so no other grade can take the report.
        report_key = secrets.token_hex(16)
        try:
            handle = grade.spawn(snapshot_name, env, report_key).object_id
        except Exception:
            remove(copy)
            raise
        host = {
            "call": handle,
            "snapshot": snapshot_name,
            "env": env,
            "tries": 1,
            "hosts": [],
            "report_key": report_key,
        }
        (record_dir / self.HOST_FILE).write_text(json.dumps(host))
        return handle

    def current(self, record_dir: Path, handle: str) -> dict:
        """The call in flight for this grade: the handle, or the one it was spawned again as."""
        path = record_dir / self.HOST_FILE
        if path.is_file():
            return json.loads(path.read_text())
        return {"call": handle, "snapshot": "", "env": None, "tries": 1, "hosts": []}

    def check(self, record_dir: Path, handle: str) -> dict | None:
        from arx.judge.grading import GradeError, unpack_result

        host = self.note_starts(record_dir, self.current(record_dir, handle))
        starts = len(host.get("starts", []))
        if starts > MAX_GRADE_CONTAINERS:
            self.cancel(record_dir, handle)
            lost = f"Modal lost the grade's container {starts - 1} times and started it again"
            raise GradeError(f"{lost}; it is not started again past {MAX_GRADE_CONTAINERS}")
        try:
            packed = modal.FunctionCall.from_id(host["call"]).get(timeout=0)
        except TimeoutError:
            return None
        except (Exception, modal.exception.InputCancellation) as error:
            if polling_fault(error):
                # Modal's API failed to answer, which says nothing of the call: the grade is still
                # grading, and the next check asks again (the server's time cap bounds the wait).
                print(f"a grade's call could not be read: {type(error).__name__}", flush=True)
                return None
            remove(self.grading_copy(record_dir))
            kept = self.collect_outputs(record_dir, host)
            raise GradeError(str(error), kept=kept) from error
        result = unpack_result(packed)

        # The container whose outputs go with this result, which a record keeps no more of.
        host["attempt"] = clean_attempt(result.pop("attempt", None))
        if "error" in result:
            remove(self.grading_copy(record_dir))
            kept = self.collect_outputs(record_dir, host)
            raise GradeError(str(result["error"]), kept=kept)
        if "wrong_host" not in result:
            remove(self.grading_copy(record_dir))
            result.update(self.collect_outputs(record_dir, host))

            # How many hosts the grade was started on, and the CPUs of those that did not meet
            # the task's flags: what the time before the grade itself went on.
            refused = [str(wrong.get("cpu", "")) for wrong in host.get("hosts", [])]
            timing = {"host_tries": host.get("tries", 1), "hosts_refused": refused}
            result["timing"] = {**result.get("timing", {}), **timing}
            return result

        host["hosts"].append(result["wrong_host"])
        if host["tries"] >= HOST_TRIES or not host["snapshot"]:
            remove(self.grading_copy(record_dir))
            missing = " ".join(result["wrong_host"]["missing"])
            raise GradeError(f"no grading host with {missing} in {host['tries']} tries")
        host["call"] = grade.spawn(host["snapshot"], host["env"], host.get("report_key")).object_id
        host["tries"] += 1
        (record_dir / self.HOST_FILE).write_text(json.dumps(host))
        return None

    def note_starts(self, record_dir: Path, host: dict) -> dict:
        """Take the grade's new container starts out of the queue (announce_start) and keep them
        in its HOST_FILE, each at the time its container gave, but never later than now. Returns
        the host with them. A queue that cannot be read is printed and passed over: the next
        check reads it again."""
        report_key = host.get("report_key")
        if not report_key:
            return host
        try:
            items = self.reports.get_many(
                START_READ_ITEMS,
                block=False,
                partition=starts_partition(report_key),
            )
        except Exception as error:  # noqa: BLE001
            print(f"a grade's starts could not be read: {type(error).__name__}", flush=True)
            return host
        if not items:
            return host

        seen = time.time()
        starts = host.setdefault("starts", [])
        for item in items:
            try:
                start = json.loads(item)
                at = float(start["at"])
            except (ValueError, KeyError, TypeError):
                start, at = {}, seen
            attempt = clean_attempt(start.get("attempt")) if isinstance(start, dict) else None
            starts.append({"at": min(at, seen), "attempt": attempt})
        (record_dir / self.HOST_FILE).write_text(json.dumps(host))
        return host

    def container_started(self, record_dir: Path, handle: str) -> float | None:
        """When the grade's current container started, as epoch seconds: the server counts the
        grade's time cap from there, so a grade Modal started again gets a cap of its own. None
        before any container said it started."""
        starts = self.current(record_dir, handle).get("starts") or []
        return starts[-1]["at"] if starts else None

    @staticmethod
    def outputs_key(host: dict) -> str:
        """The key a grade's report and verifier folder are read under: that of the container
        whose result came in (host["attempt"]), else of the last container that said it started
        (a call that ended with no result), else the grade's own key (a grade from before
        attempts). Never the first container's, which Modal may have lost."""
        starts = [start.get("attempt") for start in host.get("starts", [])]
        attempt = host.get("attempt") or next((one for one in reversed(starts) if one), None)
        return attempt_key(host["report_key"], attempt) if attempt else host["report_key"]

    @staticmethod
    def output_keys(host: dict) -> list[str]:
        """Every key the grade's containers can have left outputs under, to empty them all."""
        keys = [host["report_key"]]
        attempts = [start.get("attempt") for start in host.get("starts", [])]
        for attempt in [*attempts, host.get("attempt")]:
            key = attempt_key(host["report_key"], attempt) if attempt else None
            if key and key not in keys:
                keys.append(key)
        return keys

    def collect_outputs(self, record_dir: Path, host: dict) -> dict[str, dict]:
        """The grade's report and verifier folder taken out of the queue and kept beside the
        record, and the notes the record keeps of them, by its field names."""
        return {
            "report": self.collect_report(record_dir, host),
            "verifier": self.collect_verifier(record_dir, host),
        }

    def collect_report(self, record_dir: Path, host: dict) -> dict:
        """Take the grade's report out of the queue, write it beside the record, and return what
        the record says of it. A report that cannot be had is said so, never raised: the grade
        has its reward either way."""
        from arx.judge.grading import report_note, store_report

        report_key = host.get("report_key")
        if not report_key:
            return report_note(None, "this grade was started without a report key")
        try:
            partition = self.outputs_key(host)
            parcel = self.reports.get_many(PARCEL_ITEMS, block=False, partition=partition)
        except Exception as error:  # noqa: BLE001
            return report_note(None, f"the reports queue could not be read: {type(error).__name__}")
        note = store_report(record_dir, parcel)
        self.drop_report(host)
        return note

    def collect_verifier(self, record_dir: Path, host: dict) -> dict:
        """Take the grade's packed verifier folder out of the queue, write it beside the record,
        and return what the record says of it. A folder that cannot be had is said so, never
        raised. Its partitions are emptied after, whatever was read of them."""
        from arx.judge.grading import VERIFIER_PARTITIONS, store_verifier, verifier_partition

        if not host.get("report_key"):
            return {"kept": False, "why": "this grade was started without a report key"}
        report_key = self.outputs_key(host)

        def pieces() -> Iterator[bytes]:
            for index in range(VERIFIER_PARTITIONS):
                partition = verifier_partition(report_key, index)
                while items := self.reports.get_many(
                    VERIFIER_READ_ITEMS,
                    block=False,
                    partition=partition,
                ):
                    yield from items

        first_partition = verifier_partition(report_key, 0)
        try:
            first = self.reports.get_many(1, block=False, partition=first_partition)
            return store_verifier(record_dir, first, pieces())
        except Exception as error:  # noqa: BLE001
            why = f"the reports queue could not be read: {type(error).__name__}"
            return {"kept": False, "why": why}
        finally:
            self.drop_verifier(host)

    def drop_report(self, host: dict) -> None:
        """Empty the grade's partitions of the reports queue (its report and its containers'
        starts), whatever is left in them."""
        if not host.get("report_key"):
            return
        for partition in [*self.output_keys(host), starts_partition(host["report_key"])]:
            try:
                self.reports.clear(partition=partition)
            except Exception as error:  # noqa: BLE001  Modal clears it within a day anyway
                print(f"a report's partition was not cleared: {type(error).__name__}", flush=True)

    def drop_verifier(self, host: dict) -> None:
        """Empty every partition the grade's verifier folder can have been left in."""
        from arx.judge.grading import VERIFIER_PARTITIONS, verifier_partition

        if not host.get("report_key"):
            return
        for key in self.output_keys(host):
            for index in range(VERIFIER_PARTITIONS):
                try:
                    self.reports.clear(partition=verifier_partition(key, index))
                except Exception as error:  # noqa: BLE001  Modal clears it within a day anyway
                    name = type(error).__name__
                    print(f"a verifier partition was not cleared: {name}", flush=True)

    def cancel(self, record_dir: Path, handle: str) -> None:
        """Cancel the grade's call, which ends its container, and drop its copy of the snapshot
        and whatever report and verifier folder it had already left."""
        host = self.current(record_dir, handle)
        try:
            modal.FunctionCall.from_id(host["call"]).cancel()
        finally:
            remove(self.grading_copy(record_dir))
            self.drop_report(host)
            self.drop_verifier(host)


@app.function(
    image=web_image,
    volumes={"/state": state_volume},
    secrets=[modal.Secret.from_name(SETTINGS["ARX_JUDGE_SECRET"])],
    cpu=1,
    memory=1024,
    timeout=600,
    max_containers=1,
    scaledown_window=600,
)
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def judge() -> FastAPI:
    from arx.judge.server import JudgeSettings, create_app

    settings = JudgeSettings.from_env()
    grader = ModalGrader(settings.state_dir, state_volume.commit, reports_queue)

    # One container serves every run of the judge (max_containers=1), so a stuck one is an outage:
    # the watchdog ends it and Modal starts a fresh one, which picks up from the volume.
    return create_app(
        settings,
        grader,
        persist=state_volume.commit,
        watchdog_seconds=JUDGE_WATCHDOG_SECONDS,
    )


@app.function(
    image=web_image,
    volumes={"/state": state_volume},
    schedule=modal.Period(minutes=SWEEP_MINUTES),
    cpu=0.25,
    memory=256,
    timeout=120,
)
def sweep() -> None:
    """While work is pending, wake the judge (its own URL), whose loop records finished grades
    and starts queued ones. It only reads the records: the judge stays their one writer."""
    import urllib.request

    from arx.judge.server import RecordStore

    state_volume.reload()
    if not RecordStore(Path("/state")).pending():
        return
    url = modal.Function.from_name(APP_NAME, "judge").get_web_url()
    with urllib.request.urlopen(f"{url}/health", timeout=100) as response:
        print(f"judge woken: {response.status}", flush=True)
