"""Judges, from the laptop's side: deploy a Modal judge, list them, take them down, read records.

A Modal judge is one app per task version, named `arx-judge-<task>-<hash>`; the hash covers the
tests, the environment when the verifier runs in it, the [judge] settings and the judge code, so a
change to any of them deploys a new app and an unchanged task reuses the one that is up. Its tokens
live in a Modal secret of the same name and in ~/.config/arx/judges/<app>.json. Deploying one
holds a lock on that record, so two runs started together deploy it once.

A box judge lives inside a run (see compose.py); its records are files in the run directory.
"""

from __future__ import annotations

import itertools
import json
import random
import secrets
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from arx.box import Box
from arx.judge.grading import artifact_paths
from arx.models import (
    MODAL_BUILD_SECRET,
    MODAL_MOUNT,
    MODAL_VOLUME,
    build_token,
    container_env,
    ensure_modal_models,
    modal_folders,
)
from arx.settings import Settings, load_record, modal_env, record_lock, save_record
from arx.task import Task, hash_directory, hash_text, json_for_env, tools_json

JUDGE_CODE_DIR = Path(__file__).parent / "judge"

# The judge server also reads the result rules (which submissions can be chosen), and those read
# the judge settings in task.py.
RESULTS_PATH = Path(__file__).parent / "results.py"
TASK_PATH = Path(__file__).parent / "task.py"
APP_PREFIX = "arx-judge-"


def judge_code_hash() -> str:
    """Changes whenever code the deployed judge runs changes, so a new version is deployed."""
    sources = hash_directory(JUDGE_CODE_DIR) + RESULTS_PATH.read_text() + TASK_PATH.read_text()
    return hash_text(sources)


def modal_app_name(task: Task) -> str:
    # Settings added after a judge was named count only when set, so existing judges keep names.
    # Metrics (for the viewers) and the baseline (for the agent's instruction) never reach the
    # judge, so changing either must not redeploy it.
    # The checkpoint settings act on the agent's side (submit, the supervisor, the instruction);
    # only the size limit reaches the judge, and it counts only when it is not the default.
    # final_grades is read on the laptop alone (`arx regrade`, arx.results).
    client_only = ("agent_submits", "submit_at_end", "compress", "final_grades")
    judge_fields = {
        key: value
        for key, value in task.judge.__dict__.items()
        if key not in ("metrics", "baseline", *client_only)
        and (key not in ("shown_keys", "shown_file", "max_total", "region", "cpu_flags") or value)
        and (key != "max_submission_gb" or value != 1.0)
        and (key != "queue" or not value)
    }
    judge_settings = json.dumps(judge_fields, sort_keys=True)
    verifier = json.dumps([task.verifier_resources.__dict__, task.verifier_env], sort_keys=True)

    # Only a task with models (or tools) hashes them, so the judges of tasks without any keep
    # their names.
    models = json.dumps([model.__dict__ for model in task.models]) if task.models else ""
    tools = tools_json(task) if task.tools else ""
    version = hash_text(
        task.tests_hash + judge_settings + verifier + models + tools + judge_code_hash(),
    )[:8]
    return f"{APP_PREFIX}{task.name[:36]}-{version}"


def _modal(settings: Settings, *args: str, extra_env: dict[str, str] | None = None) -> str:
    """Run the modal CLI with this machine's Modal credentials and return its output; a failure
    raises with the end of its error output, which is where Modal says why."""
    result = subprocess.run(
        [sys.executable, "-m", "modal", *args],
        capture_output=True,
        text=True,
        env=modal_env(settings, extra_env),
    )
    if result.returncode != 0:
        raise RuntimeError(f"modal {' '.join(args[:2])} failed:\n{result.stderr[-3000:]}")
    return result.stdout


def deployed_apps(settings: Settings) -> list[dict]:
    """Deployed arx judge apps on Modal: name, state, and when they were created."""
    apps = json.loads(_modal(settings, "app", "list", "--json"))
    return [
        app
        for app in apps
        if app.get("description", "").startswith(APP_PREFIX) and app.get("state") == "deployed"
    ]


def ensure_modal_judge(task: Task, settings: Settings) -> dict:
    """The judge for this task version, deployed first if it is not up. The task's models are
    fetched into the shared Modal volume first. The grading function mounts the folder of the
    task's repository there, not the volume, which holds every task's models. With several
    repositories it has to mount the volume (see judge/modal_app.py), and the deploy says so.

    One deploy of an app at a time on this machine. Two runs of one task started together would
    each make tokens and write them to the app's secret, the second over the first, and the judge
    that came up could hold tokens that the saved record does not: every call to it is then
    refused. The second run waits here and finds the first one's record and its app up."""
    ensure_modal_models(task, settings)
    app_name = modal_app_name(task)
    with record_lock("judges", app_name):
        return _deployed_judge(task, settings, app_name)


def _deployed_judge(task: Task, settings: Settings, app_name: str) -> dict:
    """The record of this app, deployed first if it is not up. Called with the app's lock held."""
    record = load_record("judges", app_name)
    up = {app["description"] for app in deployed_apps(settings)}
    if record and app_name in up:
        return record

    record = record or {
        "app": app_name,
        "task": task.name,
        "submit_token": secrets.token_urlsafe(24),
        "admin_token": secrets.token_urlsafe(24),
    }
    _modal(
        settings,
        "secret",
        "create",
        app_name,
        f"ARX_JUDGE_SUBMIT_TOKEN={record['submit_token']}",
        f"ARX_JUDGE_ADMIN_TOKEN={record['admin_token']}",
        "--force",
    )

    resources = task.verifier_resources
    gpu_type = resources.gpu_type or "L40S"
    if gpu_type == "H100":
        # Modal may serve a plain "H100" on an H200. Pinned, every grade runs on the GPU the
        # task's numbers were measured on.
        gpu_type = "H100!"
    gpu = f"{gpu_type}:{resources.gpus}" if resources.gpus else ""
    deploy_env = {
        "ARX_TASK_DIR": str(task.directory),
        "ARX_JUDGE_APP": app_name,
        "ARX_JUDGE_SECRET": app_name,
        "ARX_JUDGE_PUBLIC_KEY": task.judge.public_key,
        "ARX_JUDGE_SCORED": "0" if task.judge.final == "none" else "1",
        "ARX_JUDGE_SHOWN_KEYS": json.dumps(list(task.judge.shown_keys)),
        "ARX_JUDGE_MAX_PARALLEL": str(task.judge.max_parallel),
        "ARX_JUDGE_MAX_TOTAL": str(task.judge.max_total),
        "ARX_JUDGE_MAX_GRADES": str(task.judge.max_grades),
        "ARX_JUDGE_SHOWN_FILE": task.judge.shown_file,
        "ARX_GRADE_TIMEOUT_SEC": str(int(task.verifier_timeout_sec)),
        "ARX_GRADER_GPU": gpu,
        "ARX_GRADER_CPUS": str(resources.cpus or 2),
        "ARX_GRADER_MEMORY_MB": str(resources.memory_mb or 8192),
        "ARX_GRADER_REGION": task.judge.region,
        "ARX_GRADER_CPU_FLAGS": " ".join(task.judge.cpu_flags),
        "ARX_TESTS_OWN_IMAGE": "1" if task.tests_have_own_image else "0",
        "ARX_VERIFIER_ENV": json_for_env(task.verifier_env),
        "ARX_VERIFIER_USER": task.verifier_user or "",
        "ARX_ARTIFACT_PATHS": artifact_paths(task.artifacts),
        "ARX_JUDGE_TOOLS": tools_json(task),
        "ARX_JUDGE_MAX_SUBMISSION_GB": str(task.judge.max_submission_gb),
    }
    if not task.judge.queue:
        deploy_env["ARX_JUDGE_QUEUE"] = "0"
    if task.models:
        folders = modal_folders(task.models)
        deploy_env["ARX_MODELS_VOLUME"] = MODAL_VOLUME
        deploy_env["ARX_MODELS_MOUNT"] = MODAL_MOUNT
        deploy_env["ARX_MODELS_FOLDERS"] = json_for_env(folders)
        deploy_env["ARX_MODELS_ENV"] = json.dumps(container_env())
        if len(folders) > 1:
            print(
                f"note: {task.name} declares {len(folders)} model repositories, and Modal mounts "
                f"a volume at one place in a function, so its grades see the whole volume "
                f"{MODAL_VOLUME} (every task's models), not these repositories alone"
            )
    dockerfile_dir = task.tests_dir if task.tests_have_own_image else task.environment_dir
    token = build_token(dockerfile_dir / "Dockerfile")
    if token:
        store_build_secret(settings, token)
        deploy_env["ARX_BUILD_SECRET"] = MODAL_BUILD_SECRET
    print(f"deploying judge {app_name} on Modal (builds the grading image the first time)")
    _modal(settings, "deploy", "-m", "arx.judge.modal_app", extra_env=deploy_env)

    record["url"] = _web_url(app_name, settings)
    record["deployed_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    save_record("judges", app_name, record)
    return record


def store_build_secret(settings: Settings, token: str) -> None:
    """The named Modal secret a grading image that asks for the build secret hf_token is built
    with, created or updated from this machine's token. An update keeps the secret's id, so the
    image is not built again; the token goes through a file only this user can read."""
    with tempfile.TemporaryDirectory() as temporary:
        contents = Path(temporary) / "secret.json"
        contents.write_text(json.dumps({"HF_TOKEN": token}))
        arguments = ("create", MODAL_BUILD_SECRET, "--from-json", str(contents), "--force")
        _modal(settings, "secret", *arguments)


def _web_url(app_name: str, settings: Settings) -> str:
    code = "import modal, sys; print(modal.Function.from_name(sys.argv[1], 'judge').get_web_url())"
    result = subprocess.run(
        [sys.executable, "-c", code, app_name],
        capture_output=True,
        text=True,
        env=modal_env(settings),
        check=True,
    )
    return result.stdout.strip()


def stop_modal_judge(app_name: str, settings: Settings) -> None:
    """Stop the app. Its records stay on the volume `<app>-state`. Its reports queue goes: it
    only ever holds the reports of grades in flight, which end with the app."""
    _modal(settings, "app", "stop", app_name, "--yes")
    try:
        _modal(settings, "queue", "delete", f"{app_name}-reports", "--yes")
    except RuntimeError:
        # A judge that never graded, or one from before reports were kept, has no queue.
        pass


# Modal errors after which the same fetch can work if tried again later: its rate limit ("...
# rate limit exceeded. Please wait and retry.") and the service or the connection failing for a
# moment. Matched in lower case anywhere in the error.
PASSING_MODAL_ERRORS = (
    "rate limit",
    "please wait and retry",
    "resource_exhausted",
    "too many requests",
    "unavailable",
    "deadline",
    "timeout",
    "timed out",
    "connection",
    "internal server error",
    "bad gateway",
)

# How a fetch that hit a passing error is tried again: after a wait that doubles from
# FETCH_RETRY_FIRST_SECONDS up to FETCH_RETRY_MOST_SECONDS, each wait a random 50 to 100% of that
# (so pulls that hit the limit together do not come back together), and not once
# FETCH_RETRY_TOTAL_SECONDS have passed since the first try.
FETCH_RETRY_FIRST_SECONDS = 2.0
FETCH_RETRY_MOST_SECONDS = 60.0
FETCH_RETRY_TOTAL_SECONDS = 600.0


@dataclass(frozen=True)
class VolumeFile:
    """One thing to fetch from a Modal volume: a file, or a folder and everything in it."""

    remote: str
    local: Path
    folder: bool = False


def state_volume(judge: dict) -> str:
    """The Modal volume a judge keeps its records, reports, snapshots and verifier folders on."""
    return f"{judge['app']}-state"


def record_folder(record: dict) -> str:
    """Where a graded record's files are on its judge's state volume."""
    return f"/{record['run']}/{record['agent']}/{record['id']}"


def passing_modal_error(error: str) -> bool:
    """Whether a fetch's error is one that passes (PASSING_MODAL_ERRORS). A file not on the volume
    never is, whatever words its path holds."""
    if missing_on_volume(error):
        return False
    lowered = error.lower()
    return any(words in lowered for words in PASSING_MODAL_ERRORS)


def missing_on_volume(error: str) -> bool:
    """Whether a fetch failed because the file is not on the volume at all."""
    return error.startswith("FileNotFoundError")


def retry_wait(attempt: int) -> float:
    """The wait before try `attempt` + 1 of a fetch that hit a passing error (attempt counts from
    1), with jitter."""
    ceiling = min(FETCH_RETRY_MOST_SECONDS, FETCH_RETRY_FIRST_SECONDS * 2 ** (attempt - 1))
    return ceiling * random.uniform(0.5, 1.0)


def fetch_volume_pass(volume: str, wanted: list[VolumeFile], settings: Settings) -> dict[str, str]:
    """One try at every item, in one `python -m arx.volume_fetch` process (see there for why not
    `modal volume get`). Returns each item's error by remote path, "" for one fetched; when the
    process itself fails (Modal unreachable, its credentials refused) every item has its error."""
    request = {
        "volume": volume,
        "items": [
            {"remote": item.remote, "local": str(item.local), "folder": item.folder}
            for item in wanted
        ],
    }
    result = subprocess.run(
        [sys.executable, "-m", "arx.volume_fetch"],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        env=modal_env(settings),
    )
    if result.returncode != 0:
        error = result.stderr.strip()[-3000:] or f"the fetch exited {result.returncode}"
        return {item.remote: error for item in wanted}
    return json.loads(result.stdout)


def fetch_volume_files(
    volume: str,
    wanted: list[VolumeFile],
    settings: Settings,
) -> dict[str, str]:
    """Fetch every item from a Modal volume, trying again the ones that hit a passing error (see
    PASSING_MODAL_ERRORS) with growing waits, until FETCH_RETRY_TOTAL_SECONDS have passed.
    Returns the last error of each item not fetched, by remote path: empty when all were."""
    errors: dict[str, str] = {}
    pending = list(wanted)
    deadline = time.monotonic() + FETCH_RETRY_TOTAL_SECONDS
    for attempt in itertools.count(1):
        results = fetch_volume_pass(volume, pending, settings)
        failed = {item.remote: results.get(item.remote, "not fetched") for item in pending}
        failed = {remote: error for remote, error in failed.items() if error}
        errors.update(failed)
        pending = [item for item in pending if passing_modal_error(failed.get(item.remote, ""))]
        if not pending:
            break

        wait = retry_wait(attempt)
        if time.monotonic() + wait > deadline:
            break
        sample = failed[pending[0].remote].strip().splitlines()[-1][:200]
        print(
            f"{len(pending)} of {len(wanted)} fetches from {volume} hit a passing Modal error "
            f"({sample}); trying them again in {wait:.0f}s"
        )
        time.sleep(wait)

        for item in pending:
            del errors[item.remote]
    return errors


def modal_records(judge: dict, run: str, timeout: float = 120, key: str = "records") -> list[dict]:
    """The run's submissions, or with key="calls" its tool calls and with key="regrades" the extra
    grades of its submissions (an older judge has neither)."""
    return modal_payload(judge, run, timeout).get(key, [])


def modal_payload(judge: dict, run: str, timeout: float = 120) -> dict:
    """Everything the judge's /records returns for the run, from one request: its submissions,
    tool calls and extra grades."""
    request = urllib.request.Request(
        f"{judge['url']}/records?run={run}",
        headers={"Authorization": f"Bearer {judge['admin_token']}"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def request_regrades(judge: dict, submission: dict, times: int, timeout: float = 120) -> list[dict]:
    """Ask the judge to grade a stored submission `times` more times, each an extra grade of its
    own (judge/server.py, /regrade). Returns the new records. A judge deployed before the route
    existed answers 404 with FastAPI's own detail, which is said plainly."""
    parameters = {"run": submission["run"], "agent": submission["agent"], "times": times}
    query = urllib.parse.urlencode(parameters)
    request = urllib.request.Request(
        f"{judge['url']}/submissions/{submission['id']}/regrade?{query}",
        method="POST",
        headers={"Authorization": f"Bearer {judge['admin_token']}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())["regrades"]
    except urllib.error.HTTPError as error:
        body = error.read()
        try:
            detail = str(json.loads(body).get("detail", ""))
        except (ValueError, AttributeError):
            # Not the judge's JSON: Modal's own answer for an app that is stopped, say.
            detail = body.decode(errors="replace")[:300]
        if error.code == 404 and detail == "Not Found":
            raise RuntimeError(
                f"judge {judge['app']} was deployed before extra grades existed and cannot make "
                "them; a judge deployed from this arx can"
            ) from None
        raise RuntimeError(f"judge {judge['app']} refused: {error.code} {detail}") from None


def box_records(
    box: Box,
    run_dir: str,
    timeout: float | None = None,
    prefix: str = "s",
) -> list[dict]:
    """The run's submissions, or with prefix="t" its tool calls."""
    command = f"cat {run_dir}/judge/state/*/*/{prefix}*/record.json 2>/dev/null"
    output = box.run(command, check=False, timeout=timeout)
    return _parse_records(output.stdout)


def _parse_records(output: str) -> list[dict]:
    """Records printed back to back, each a pretty-printed JSON object."""
    decoder = json.JSONDecoder()
    records = []
    position = 0
    text = output.strip()
    while position < len(text):
        record, end = decoder.raw_decode(text, position)
        records.append(record)
        position = end
        while position < len(text) and text[position].isspace():
            position += 1
    return records
