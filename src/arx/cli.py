"""arx: run research agents on Harbor-style tasks, on boxes you own (EC2, or Compute Engine for
TPUs).

arx run <task> --model claude-opus-5-5     start a run (a box is found or launched for it)
arx ls                                     boxes, runs and judges that are up
arx status <run>                           a run's budget, submissions and result
arx logs <run> [-f]                        the agent's transcript, readable
arx attach <run>                           a shell in the agent's container
arx prompt <run>                           the prompt the agent was given
arx pause <run> | resume <run>             stop and restart a run; its clock stops too
arx stop <run>                             end a run (its files stay on the box)
arx pull <run> [--snapshots]               copy a run's files, results (and submissions) here
arx archive <run> s3://bucket/prefix       a Modal run that is over, from its snapshot to S3
arx regrade <run> [--times N] [--wait]     grade the final submission again; median result
arx chat <run> [--name q1]                 talk with a pulled run's agent (words only, no tools)
arx login <agent> [name]                   sign in to Antigravity, Codex, Grok or Muse
arx box ls|ssh|stop|start|rm               boxes are only ever terminated by `box rm`
arx judge ls|down                          Modal judges
arx tui                                    a terminal UI: runs, scores, transcripts, logs
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from botocore.exceptions import ClientError

from arx import clouds
from arx.agents import ORACLE, agent_names, load_agent, transcript_format
from arx.agents.credentials import LOGIN_READERS, account_credential, account_home
from arx.agents.local import run_script
from arx.agents.transcripts import reader_for
from arx.box import connect_box
from arx.chat import open_chat, prepare_chat
from arx.instances import EC2, SPOT
from arx.judges import stop_modal_judge
from arx.listing import format_duration, format_table, gather
from arx.logs import format_line
from arx.results import choice_history
from arx.runs import (
    BOX_AUTO,
    BOX_WORDS,
    OVER,
    RunRequest,
    attach_command,
    log_command,
    pause_run,
    pull_run,
    read_prompt,
    regrade_run,
    resume_run,
    run_status,
    start_runs,
    stop_run,
)
from arx.settings import Settings, apply_modal_profile, load_record, load_settings, modal_env


def run_request(args: argparse.Namespace, rollouts: int) -> RunRequest:
    """The request the run options (`add_run_arguments`) describe."""
    return RunRequest(
        task_dir=Path(args.task),
        agent_kind=args.agent,
        model=args.model,
        hours=args.hours,
        box=args.box,
        instance_type=args.instance,
        spot=args.spot,
        rollouts=rollouts,
        env_file=Path(args.env_file) if args.env_file else None,
        account=args.account,
        host_class=args.host_class,
        build_box=args.build_box,
        dry_run=args.dry_run,
    )


def command_run(args: argparse.Namespace, settings: Settings) -> None:
    request = run_request(args, args.rollouts)
    run_ids = start_runs(request, settings)
    if request.dry_run:
        print(f"dry run: {', '.join(run_ids)} gated and prepared, no agent started")
        return
    for run in run_ids:
        print(f"started {run}")
    print(f"follow with: arx logs {run_ids[0]} -f")
    if args.follow:
        follow_logs(run_ids[0], settings, "agent", follow=True, raw=False)


def command_ls(args: argparse.Namespace, settings: Settings) -> None:
    state = gather(settings)
    for row in state["runs"]:
        row["time"] = (
            f"{format_duration(row['used_seconds'])} / {format_duration(row['budget_seconds'])}"
        )
    print("BOXES")
    print(format_table(state["boxes"], ["box", "type", "state", "active_runs", "up", "address"]))
    print("RUNS")
    print(format_table(state["runs"], ["run", "task", "agent", "box", "status", "time"]))
    print("JUDGES")
    print(format_table(state["judges"], ["app", "task", "active_runs", "created"]))


def command_status(args: argparse.Namespace, settings: Settings) -> None:
    status = run_status(args.run, settings)
    record = status["record"]
    public_key, private_key = status["public_key"], status["private_key"]
    up = "up" if status["container_up"] else "not running"
    used = format_duration(status["used_seconds"])
    budget = format_duration(record["budget_seconds"])
    print(f"run       {record['run']}")
    print(f"task      {record['task']}")
    print(f"agent     {record.get('model') or record['agent_kind']} on box {record['box']}")
    print(f"status    {status['status']} (container {up}), {used} of {budget} used")
    print(f"judge     {record['judge']['location']} {record['judge'].get('app') or ''}")
    if record.get("backend") == "modal":
        from arx.modal_runs import describe

        print(f"modal     {describe(record)}")

    summary = status["summary"]
    rows = []
    for item in status["records"]:
        reward = item.get("reward") or {}
        mark = "*" if item["id"] == summary["chosen_id"] else ""
        rows.append(
            {
                "id": mark + item["id"],
                "label": item.get("label"),
                "status": item["status"],
                public_key: reward.get(public_key),
                private_key: reward.get(private_key),
                "submitted": item["submitted_at"],
                "error": (item.get("error") or "")[:60] or None,
            }
        )
    print("submissions")
    print(
        format_table(rows, ["id", "label", "status", public_key, private_key, "submitted", "error"])
    )
    if summary["chosen_id"]:
        history = choice_history(status["records"])
        print(f"chosen    {summary['chosen_id']} (*), after {len(history)} choices")
        for entry in history[-5:]:
            note = f"  {entry['note']}" if entry["note"] else ""
            print(f"          {entry['at']}  {entry['id']}{note}")
    if summary["final_id"]:
        print(final_line(summary, public_key, private_key))


def final_line(summary: dict, public_key: str, private_key: str) -> str:
    """The run's result as `arx status` and `arx regrade` print it. With extra grades of the final
    submission (`arx regrade`), the private score is their median, given with how many grades it
    was read from, their spread, and the extra grades that failed and were left out."""
    line = (
        f"final     {summary['final_id']}: {public_key} {summary['final_public']}, "
        f"{private_key} {summary['final_private']}"
    )
    if "final_grades" not in summary:
        return line
    grades = (
        f"median of {summary['final_grades']} grades, "
        f"{summary['final_private_min']} to {summary['final_private_max']}"
    )
    if summary["final_grades_invalid"]:
        grades += f", {summary['final_grades_invalid']} that did not pass counted as the worst"
    if summary["final_grades_failed"]:
        grades += f", {summary['final_grades_failed']} failed, not counted"
    if summary["final_grades_pending"]:
        grades += f"; {summary['final_grades_pending']} more still grading"
    return f"{line} ({grades})"


def follow_logs(run: str, settings: Settings, kind: str, follow: bool, raw: bool) -> None:
    """Print one of a run's logs (or follow it), the agent's transcript made readable with its
    agent's reader unless `raw` asks for the lines as written."""
    argv = log_command(run, settings, kind, follow)
    record = load_record("runs", run) or {}
    transcript_kind = transcript_format(record.get("agent_kind", "claude-code"))
    read = reader_for(transcript_kind)
    process = subprocess.Popen(argv, stdout=subprocess.PIPE, text=True)
    try:
        for line in process.stdout:
            if raw or kind != "agent":
                print(line, end="")
                continue
            for text in format_line(line, read=read):
                if text:
                    print(text, flush=True)
    except KeyboardInterrupt:
        process.terminate()


def command_prompt(args: argparse.Namespace, settings: Settings) -> None:
    """The run's prompt on stdout; where it came from on stderr when it is not the box's copy,
    so `arx prompt <run> > prompt.md` still captures only the prompt."""
    record = load_record("runs", args.run)
    if record is None:
        raise LookupError(f"no run {args.run!r} launched from this machine (see `arx ls`)")
    try:
        box = connect_box(settings, record["box"])
    except Exception as error:  # noqa: BLE001  any failure to reach the box means a local copy
        print(f"arx: {error}; showing a copy from this machine", file=sys.stderr)
        box = None
    prompt = read_prompt(record, box)
    notes = {
        "cache": "the box could not be read; this is the copy cached on this machine",
        "task": "the box could not be read; this is the task's instruction.md on this machine",
    }
    if prompt.source in notes:
        print(f"arx: {notes[prompt.source]}", file=sys.stderr)
    print(prompt.text, end="" if prompt.text.endswith("\n") else "\n")


def command_logs(args: argparse.Namespace, settings: Settings) -> None:
    follow_logs(args.run, settings, args.kind, args.follow, args.raw)


def command_attach(args: argparse.Namespace, settings: Settings) -> None:
    argv = attach_command(args.run, settings)
    os.execvpe(argv[0], argv, modal_env(settings))


def command_pull(args: argparse.Namespace, settings: Settings) -> None:
    max_file_bytes = int(args.max_file_mb * 1024 * 1024) if args.max_file_mb else None
    local = pull_run(
        args.run,
        settings,
        Path(args.to),
        snapshots=args.snapshots,
        artifacts=not args.no_artifacts,
        max_file_bytes=max_file_bytes,
    )
    print(f"pulled into {local}")


def command_archive(args: argparse.Namespace, settings: Settings) -> None:
    from arx.modal_runs import archive_run

    where = archive_run(args.run, settings, args.destination, workdir=not args.no_workdir)
    print(f"archived into {where}")


def command_regrade(args: argparse.Namespace, settings: Settings) -> None:
    try:
        result = regrade_run(args.run, settings, times=args.times, wait=args.wait)
    except KeyboardInterrupt:
        # Only the waiting stops: the judge grades on, and `arx status` shows where they are.
        print("\nstopped waiting; the extra grades go on (`arx status` shows them)")
        return
    if result is not None:
        print(final_line(result["summary"], result["public_key"], result["private_key"]))


def command_login(args: argparse.Namespace, settings: Settings) -> None:
    """Sign in to an agent's vendor with its own CLI, into an arx account (a folder of its own),
    then show how long the sign-in is good for."""
    agent = load_agent(args.agent)
    if agent.credential == "claude":
        print(
            "Claude signs in with a subscription token: run `claude setup-token` and give runs "
            "CLAUDE_CODE_OAUTH_TOKEN (in the shell or --env-file)."
        )
        return
    if agent.script("login") is None:
        sys.exit(f"{agent.title} has no sign-in of its own; give runs an API key with --env-file")

    account = account_home(agent, args.name)
    account.mkdir(parents=True, exist_ok=True)
    account.chmod(0o700)
    print(f"signing in to {agent.title} as account {args.name!r}, kept in {account}")
    result = run_script(agent, "login", account, tty=True)
    if result.returncode != 0:
        sys.exit(f"{agent.title} sign-in failed (exit {result.returncode})")
    good_for = ""
    credential = None
    if agent.credential in LOGIN_READERS:
        credential = account_credential(agent, args.name, 0)
    if credential is not None and credential.expires_at is not None:
        hours = (credential.expires_at - time.time()) / 3600
        good_for = f"; its access token is good for {hours:.1f} h"
    print(f"signed in{good_for}. Runs use it with `--agent {agent.name}`.")


def command_chat(args: argparse.Namespace, settings: Settings) -> None:
    chat = prepare_chat(args.run, args.name, Path(args.runs), settings)
    state = "new chat" if chat.new else "continuing"
    signed_in = f", signed in as {chat.credential.label}" if chat.credential else ""
    print(f"{state} {args.name} with the {chat.agent.title} agent of {args.run}{signed_in}")
    print(f"tools are off; saved in {chat.home}")
    sys.exit(open_chat(chat))


def command_box(args: argparse.Namespace, settings: Settings) -> None:
    if args.action == "ls":
        boxes = gather(settings)["boxes"]
        columns = ["box", "cloud", "region", "type", "market", "state", "active_runs", "up"]
        print(format_table(boxes, [*columns, "address"]))
        return
    if not args.name:
        sys.exit(f"arx box {args.action} needs a box name")

    info = clouds.find_box(settings, args.name)
    if args.action == "ssh":
        argv = connect_box(settings, args.name).command_argv("exec bash -l", tty=True)
        os.execvp(argv[0], argv)
    elif args.action == "stop":
        try:
            clouds.stop_box(settings, info)
        except RuntimeError as error:
            sys.exit(f"{args.name}: {error}")
        print(f"stopping {args.name}; its disk and every run on it are kept")
    elif args.action == "start":
        if info.cloud == EC2 and info.market == SPOT:
            print(f"starting spot box {args.name} (waits for its spot request to settle)")
        try:
            clouds.start_box(settings, info)
        except RuntimeError as error:
            sys.exit(f"{args.name}: {error}")
        clouds.wait_until_running(settings, info)
        print(f"{args.name} is running; its runs resume on their own")
    elif args.action == "rm":
        answer = input(f"terminate {args.name} ({info.instance_type})? its disk is deleted [y/N] ")
        if answer.strip().lower() == "y":
            clouds.terminate_box(settings, info)
            print(f"terminating {args.name}")


def command_tui(args: argparse.Namespace, settings: Settings) -> None:
    # Imported here so the other commands do not pay for loading Textual.
    from arx.tui.launch import run_tui

    run_tui(open_run=args.run, theme=args.theme, screenshot=args.screenshot)


def command_judge(args: argparse.Namespace, settings: Settings) -> None:
    state = gather(settings)
    if args.action == "ls":
        print(format_table(state["judges"], ["app", "task", "active_runs", "created"]))
        return
    if not args.app:
        sys.exit("arx judge down needs an app name (see `arx judge ls`)")
    active = [
        run for run in state["runs"] if run["judge_app"] == args.app and run["status"] not in OVER
    ]
    if active and not args.force:
        names = ", ".join(run["run"] for run in active)
        sys.exit(f"{args.app} is used by active runs ({names}); pass --force to stop it anyway")
    stop_modal_judge(args.app, settings)
    print(f"stopped {args.app}; its records stay on the volume {args.app}-state")


def add_run_arguments(run: argparse.ArgumentParser) -> None:
    """The options that say what a run is: its task, agent, model, budget, box and sign-ins."""
    run.add_argument("task", help="the task directory")
    run.add_argument("--model", "-m", help="e.g. claude-opus-5-5")
    run.add_argument(
        "--agent",
        "-a",
        default="claude-code",
        help=f"one of {', '.join([*agent_names(), ORACLE])}",
    )
    run.add_argument("--hours", type=float, help="time budget; default the task's agent timeout")
    box_words = "; ".join(f"`{word}`, {meaning}" for word, meaning in BOX_WORDS.items())
    run.add_argument(
        "--box",
        default=BOX_AUTO,
        metavar="WHERE",
        help=f"where the run goes: {box_words}; or the name of a box",
    )
    run.add_argument(
        "--instance",
        help="machine type of a box this run launches (with --box auto or new): an EC2 instance "
        "type, or a Compute Engine machine type, which puts the box there. A task that asks for "
        "a TPU slice gets the machine that is one without it",
    )
    run.add_argument(
        "--spot",
        action="store_true",
        help="launch that box as a spot box (with --box auto or new): much cheaper, but its "
        "cloud may take it back. AWS stops an EC2 box with two minutes' notice and starts it "
        "again when capacity returns, and its runs resume with the budget they had left; "
        "Google stops a Compute Engine box and leaves it so, and `arx box start` starts it again "
        "once its zone has a machine for it",
    )
    run.add_argument("--env-file", help="KEY=VALUE lines passed to the agent, as in Harbor")
    run.add_argument(
        "--account",
        help="the `arx login` account the agent signs in with (default: its only account, unless "
        "--env-file gives an API key)",
    )
    run.add_argument(
        "--host-class",
        help="with --box modal: the host class to gate sandboxes on (default: the task's GPU's, "
        "or cpu-milan for a task with no GPU)",
    )
    run.add_argument(
        "--build-box",
        help='with --box modal and [modal] image_source = "registry": the box that builds and '
        "pushes the task's image when the registry does not have it yet (default: [modal] "
        'build_box in config.toml). With image_source "build" (the default) Modal builds it',
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="with --box modal: gate and prepare each sandbox, then end it before its agent starts",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arx",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="start a run")
    add_run_arguments(run)
    run.add_argument("--rollouts", type=int, default=1, help="independent runs side by side")
    run.add_argument("--follow", "-f", action="store_true", help="then follow the first run's log")
    run.set_defaults(handler=command_run)

    commands.add_parser("ls", help="boxes, runs and judges").set_defaults(handler=command_ls)

    for name, handler, help_text in (
        ("status", command_status, "a run's budget, submissions and result"),
        ("attach", command_attach, "a shell in the agent's container"),
        ("prompt", command_prompt, "the prompt the agent was given (its instruction.md)"),
        ("pause", lambda args, settings: pause_run(args.run, settings), "stop a run for now"),
        ("resume", lambda args, settings: resume_run(args.run, settings), "restart a paused run"),
        ("stop", lambda args, settings: stop_run(args.run, settings), "end a run"),
    ):
        subparser = commands.add_parser(name, help=help_text)
        subparser.add_argument("run")
        subparser.set_defaults(handler=handler)

    logs = commands.add_parser("logs", help="a run's transcript or other logs")
    logs.add_argument("run")
    logs.add_argument("--follow", "-f", action="store_true")
    logs.add_argument("--kind", default="agent", choices=["agent", "stderr", "oracle", "proxy"])
    logs.add_argument("--raw", action="store_true", help="the transcript as written, unformatted")
    logs.set_defaults(handler=command_logs)

    pull = commands.add_parser("pull", help="copy a run's files and results here")
    pull.add_argument("run")
    pull.add_argument("--to", default="runs", help="destination directory (default ./runs)")
    pull.add_argument(
        "--snapshots",
        action="store_true",
        help="also every submission and tool call as it was sent, unpacked, to grade again later",
    )
    pull.add_argument(
        "--no-artifacts",
        action="store_true",
        help="leave out the run's artifacts (a checkpoint can be many GB)",
    )
    pull.add_argument(
        "--max-file-mb",
        type=float,
        help="leave out every file of the run directory larger than this",
    )
    pull.set_defaults(handler=command_pull)

    archive = commands.add_parser(
        "archive",
        help="write a Modal run that is over to S3, from its exit snapshot",
    )
    archive.add_argument("run")
    archive.add_argument("destination", help="s3://bucket/prefix; the run goes in <prefix>/<run>/")
    archive.add_argument(
        "--no-workdir",
        action="store_true",
        help="leave out app.tar, the agent's work folder (the task's workdir, /app in most)",
    )
    archive.set_defaults(handler=command_archive)

    regrade = commands.add_parser(
        "regrade",
        help="grade a finished run's final submission again; its result is then the median",
    )
    regrade.add_argument("run")
    regrade.add_argument(
        "--times",
        type=int,
        help="this many more grades (default: what the task's [judge] final_grades still lacks)",
    )
    regrade.add_argument(
        "--wait",
        action="store_true",
        help="wait until every extra grade has answered, then print the result",
    )
    regrade.set_defaults(handler=command_regrade)

    login = commands.add_parser("login", help="sign in to an agent's vendor, into an arx account")
    login.add_argument("agent", help=f"one of {', '.join(agent_names())}")
    login.add_argument("name", nargs="?", default="main", help="the account's name (default main)")
    login.set_defaults(handler=command_login)

    chat = commands.add_parser("chat", help="talk with a pulled run's agent, words only")
    chat.add_argument("run")
    chat.add_argument("--name", default="chat", help="the chat; an existing one is continued")
    chat.add_argument("--runs", default="runs", help="where the run was pulled (default ./runs)")
    chat.set_defaults(handler=command_chat)

    box = commands.add_parser("box", help="list, reach, stop, start or terminate boxes")
    box.add_argument("action", choices=["ls", "ssh", "stop", "start", "rm"])
    box.add_argument("name", nargs="?")
    box.set_defaults(handler=command_box)

    judge = commands.add_parser("judge", help="list or stop Modal judges")
    judge.add_argument("action", choices=["ls", "down"])
    judge.add_argument("app", nargs="?")
    judge.add_argument("--force", action="store_true")
    judge.set_defaults(handler=command_judge)

    tui = commands.add_parser("tui", help="a terminal UI: runs, scores, transcripts, logs")
    tui.add_argument("--run", default="", help="open this run once the listing arrives")
    tui.add_argument("--theme", choices=["night", "day"], help="the starting theme")
    tui.add_argument(
        "--screenshot",
        type=Path,
        help="wait for the runs page to fill, save it as SVG to this path, and exit",
    )
    tui.set_defaults(handler=command_tui)
    return parser


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(line_buffering=True)
    args = build_parser().parse_args(argv)
    settings = load_settings()
    apply_modal_profile(settings)
    try:
        args.handler(args, settings)
    except (LookupError, ValueError, RuntimeError, FileNotFoundError, ClientError) as error:
        sys.exit(f"arx: {error}")
    except BrokenPipeError:
        # The reader went away (`arx logs <run> | head`): not an error.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        sys.exit(0)


if __name__ == "__main__":
    main()
