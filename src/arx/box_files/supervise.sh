#!/usr/bin/env bash
# Keeps the agent working until its time budget is spent.
#
# This is PID 1 of the run's main container and runs as root. The agent runs as the task's user, so
# it can neither stop this loop nor change its clock. Time is counted only while this container is
# up, so a run on a box that was stopped or rebooted resumes with the budget it had left.
#
# The agent is whatever CLI the run's adapter drives (arx/agents): this loop only runs the
# adapter's `session start` and `session continue`, and hands it the run's credential through
# `credential`.
#
# /arx/state     budget_seconds (written at launch), used_seconds, status, started, workdir
# /arx/logs      agent.jsonl (the CLI's transcript plus arx events), agent.stderr.log, oracle.log
# /arx/home      the agent's HOME, where the CLI keeps its sessions (so a continue survives
#                restarts); `finish` leaves its request in .arx/finish there
# /arx/secrets   credential and label: the run's credential, one line, and its name (root only)
# /arx/bin/agent the adapter's scripts; /arx/tools the CLI its `install` put there
set -uo pipefail

# The image's environment is the agent's, and this script runs as root. Its own commands use a
# fixed system PATH and none of the variables that make a program load code from elsewhere, so a
# folder the agent can write (a venv's bin early on PATH, its source tree on PYTHONPATH) never puts
# the agent's code in root's hands. as_agent gives the agent the image's values again.
AGENT_ENV=("PATH=$PATH")
for name in PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE LD_PRELOAD LD_LIBRARY_PATH \
  BASH_ENV ENV; do
  if [ -n "${!name+set}" ]; then
    AGENT_ENV+=("$name=${!name}")
    unset "$name"
  fi
done
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

STATE=/arx/state
LOGS=/arx/logs
TRANSCRIPT="$LOGS/agent.jsonl"

# How often the clock ticks, and the least time left worth a new session (one started with less
# cannot do useful work, and resuming a long session costs a full context reload, so the run
# finishes instead). The environment overrides them only for tests.
TICK_SECONDS="${ARX_TICK_SECONDS:-15}"
MAX_TICK_GAP_SECONDS="${ARX_MAX_TICK_GAP_SECONDS:-900}"
MIN_SESSION_SECONDS="${ARX_MIN_SESSION_SECONDS:-120}"
SUBMIT_RETRY_SECONDS="${ARX_SUBMIT_RETRY_SECONDS:-60}"
# How long a session that is still up after its agent ran `finish` (a scheduled wakeup, a
# background job the CLI waits on) keeps running before it is ended, so the CLI can write its last
# lines. Without it a session could go on working after the run was meant to be over.
FINISH_GRACE_SECONDS="${ARX_FINISH_GRACE_SECONDS:-30}"
FINISH_REQUEST=/arx/home/.arx/finish
# How much of the agent's `finish` note is logged: room for a paragraph or two, while a request
# the agent filled with something else stays a line of the transcript.
FINISH_NOTE_BYTES=4000
SESSION=/arx/bin/agent/session
CREDENTIAL=/arx/bin/agent/credential

# What `session continue` exits with when there is no session to continue (arx.agents).
NO_SESSION_EXIT=79

used_seconds() { cat "$STATE/used_seconds" 2>/dev/null || echo 0; }
remaining_seconds() { echo $(( $(cat "$STATE/budget_seconds") - $(used_seconds) )); }
write_state() {
  # Replaces a state file whole or not at all: a write that fails (a full disk) leaves an empty
  # .tmp, which is removed, and the file keeps its old value rather than being emptied.
  local file="$STATE/$1"
  if echo "$2" > "$file.tmp" && [ -s "$file.tmp" ]; then
    mv "$file.tmp" "$file"
  else
    rm -f "$file.tmp"
    return 1
  fi
}
set_status() { write_state status "$1"; }
current_status() { cat "$STATE/status" 2>/dev/null || echo starting; }

log_event() {
  # An optional third argument is recorded as "message": the text the supervisor sent the agent.
  local event="$1" detail="${2:-}" message="${3:-}" extra=""
  [ -n "$message" ] && extra=",\"message\":\"$(json_text "$message")\""
  printf '{"type":"arx","event":"%s","at":"%s","used_seconds":%s,"detail":"%s"%s}\n' \
    "$event" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(used_seconds)" "$detail" "$extra" >> "$TRANSCRIPT"
}

json_text() {
  # $1 escaped for the inside of a JSON string: backslashes, quotes, newlines and tabs.
  local text="${1//\\/\\\\}"
  text="${text//\"/\\\"}"
  text="${text//$'\n'/\\n}"
  printf '%s' "${text//$'\t'/\\t}"
}

count_time() {
  # Adds to the used time while the agent is working; waiting out an API outage does not count.
  # Each tick adds the wall time since the last one, not TICK_SECONDS: a container under heavy load
  # can stall for a minute at a time (a gVisor sandbox running dozens of the agent's processes), and
  # that time is the agent's. A gap that is negative or over MAX_TICK_GAP_SECONDS is a clock jump,
  # not work, and adds one tick. A stopped or rebooted container starts this loop afresh, so the
  # time it was down never counts. The count is kept here and written out each tick, so a tick
  # whose write fails (a full disk) is written with the next one that succeeds.
  local last now gap used
  used=$(used_seconds)
  used=${used:-0}
  last=$(date +%s)
  while sleep "$TICK_SECONDS"; do
    now=$(date +%s)
    gap=$(( now - last ))
    last=$now
    [ "$(current_status)" = "running" ] || continue
    if [ "$gap" -lt 0 ] || [ "$gap" -gt "$MAX_TICK_GAP_SECONDS" ]; then
      gap=$TICK_SECONDS
    fi
    used=$(( used + gap ))
    write_state used_seconds "$used"
  done
}

setup() {
  # The launcher wrote these files as the box user, which can share the agent's uid: make them
  # root's, so the agent can read its clock but not change it.
  touch "$TRANSCRIPT"
  [ -f "$STATE/used_seconds" ] || echo 0 > "$STATE/used_seconds"
  chown -R root:root "$STATE" "$LOGS"
  chmod -R go-w "$STATE" "$LOGS"
  mkdir -p /arx/secrets
  chown -R root:root /arx/secrets
  chmod 700 /arx/secrets

  AGENT_USER="${ARX_AGENT_USER:-root}"
  AGENT_UID=$(id -u "$AGENT_USER")
  AGENT_GID=$(id -g "$AGENT_USER")
  mkdir -p /arx/home
  chown "$AGENT_UID:$AGENT_GID" /arx/home
  cd "${ARX_WORKDIR:-$PWD}" || exit 1

  # Where the agent works: CLIs file their sessions under it, so `arx chat` reopens them there.
  pwd > "$STATE/workdir"
}

as_agent() {
  setpriv --reuid="$AGENT_UID" --regid="$AGENT_GID" --init-groups \
    env "${AGENT_ENV[@]}" HOME=/arx/home USER="$AGENT_USER" "$@"
}

# The run's credential, one line in /arx/secrets/credential (its name in /arx/secrets/label), is
# read at the start of each session: the adapter's `credential` script puts it where its CLI reads
# it. With none, the keys in the run's environment are used.
CREDENTIAL_FILE=/arx/secrets/credential
LABEL_FILE=/arx/secrets/label

current_label() { cat "$LABEL_FILE" 2>/dev/null; }

install_credential() {
  # Hand the credential to the adapter, as the agent.
  [ -x "$CREDENTIAL" ] && [ -s "$CREDENTIAL_FILE" ] || return 0
  if ! head -n 1 "$CREDENTIAL_FILE" \
    | as_agent timeout 120 "$CREDENTIAL" >> "$LOGS/agent.stderr.log" 2>&1; then
    log_event credential "the adapter could not install $(current_label)"
  fi
}

continue_message() {
  # No word of `finish` here: the instruction documents it, and naming it at every resume read
  # to some agents as an invitation to stop hours early.
  echo "Your session ended, but your time is not up ($(/arx/bin/clock))." \
    "Continue working from where you left off."
}

agent_finished() {
  # The agent ran `finish`: record its note and take the request out of its reach. The note is
  # read as the agent, so a request that links elsewhere cannot show root's files in the log.
  [ -e "$FINISH_REQUEST" ] || [ -L "$FINISH_REQUEST" ] || return 1
  local note
  note=$(setpriv --reuid="$AGENT_UID" --regid="$AGENT_GID" --init-groups \
    head -c "$FINISH_NOTE_BYTES" "$FINISH_REQUEST" 2>/dev/null)
  log_event finish "$(json_text "$note")"
  mv "$FINISH_REQUEST" "$STATE/finish_request"
}

run_session() {
  # One session of the agent's CLI, in the background so a stop signal reaches this script at once.
  # It is told the seconds left (ARX_SECONDS_LEFT), the most it can run before the budget ends it.
  local mode="$1" message="${2:-}" limit
  limit=$(remaining_seconds)
  if [ "$mode" = "start" ]; then
    as_agent ARX_SECONDS_LEFT="$limit" timeout --kill-after=30 "$limit" "$SESSION" start \
      < /arx/bin/instruction.md >> "$TRANSCRIPT" 2>> "$LOGS/agent.stderr.log" &
  else
    printf '%s\n' "$message" \
      | as_agent ARX_SECONDS_LEFT="$limit" timeout --kill-after=30 "$limit" "$SESSION" continue \
      >> "$TRANSCRIPT" 2>> "$LOGS/agent.stderr.log" &
  fi
  local session=$! finished_at=""
  # Wait for the session, in short sleeps so a stop signal still reaches this script at once, and
  # end it FINISH_GRACE_SECONDS after a `finish` request if it has not ended by itself.
  while kill -0 "$session" 2>/dev/null; do
    if [ -z "$finished_at" ] && { [ -e "$FINISH_REQUEST" ] || [ -L "$FINISH_REQUEST" ]; }; then
      finished_at=$(date +%s)
    fi
    if [ -n "$finished_at" ] && [ $(( $(date +%s) - finished_at )) -ge "$FINISH_GRACE_SECONDS" ]; then
      log_event finish_ended "the session was still up ${FINISH_GRACE_SECONDS} s after finish"
      signal_tree TERM "$session"
      local waited
      for waited in $(seq 30); do
        kill -0 "$session" 2>/dev/null || break
        sleep 1
      done
      kill -0 "$session" 2>/dev/null && signal_tree KILL "$session"
      break
    fi
    sleep 1 &
    wait $!
  done
  wait "$session"
}

signal_tree() {
  # Send a signal to a process and everything under it, children first. The session runs in the
  # background as a function, so its pid is a shell above the CLI, and the agent may run as root,
  # where `kill -1` would reach this script too. Built-ins and /proc only: many task images have no
  # pkill.
  local signal="$1" target="$2" stat line pid
  for stat in /proc/[0-9]*/stat; do
    read -r line < "$stat" 2>/dev/null || continue
    line=${line##*) }
    set -- $line
    if [ "${2:-}" = "$target" ]; then
      pid=${stat#/proc/}
      signal_tree "$signal" "${pid%/stat}"
    fi
  done
  kill "-$signal" "$target" 2>/dev/null
}

run_oracle() {
  log_event start oracle
  as_agent timeout "$(remaining_seconds)" bash /solution/solve.sh >> "$LOGS/oracle.log" 2>&1 &
  wait $!
  log_event exit "$?"
}

finish() {
  # Background jobs the agent left behind stop with the run: `kill -1` as the agent reaches every
  # process it owns. (Built-ins only: many task images, the slim Python ones among them, have no
  # pkill.)
  if [ "$AGENT_UID" != "0" ]; then
    setpriv --reuid="$AGENT_UID" --regid="$AGENT_GID" --clear-groups \
      bash -c 'kill -KILL -1' 2>/dev/null || true
  fi

  # A task graded once at the end (a model checkpoint): send the artifacts as the run left them,
  # now that nothing of the agent's is still writing to them. When the agent never submits, the
  # judge token is only in root's secrets, read here. A send that fails (the judge unreachable for
  # a while) is tried again, and the judge matches a repeat of one that did arrive. Its log is in
  # /arx/logs.
  if [ "${ARX_SUBMIT_AT_END:-0}" = "1" ]; then
    set_status submitting
    log_event submit_at_end
    local token="${ARX_JUDGE_TOKEN:-}" attempt code=1
    [ -z "$token" ] && token=$(cat /arx/secrets/judge_token 2>/dev/null)
    for attempt in 1 2 3; do
      ARX_JUDGE_TOKEN="$token" python3 -I /arx/bin/submit --name final --missing-ok \
        --notes "the artifacts as the run ended" --no-wait >> "$LOGS/submit_at_end.log" 2>&1
      code=$?
      [ "$code" -eq 0 ] && break
      [ "$attempt" -lt 3 ] && sleep "$SUBMIT_RETRY_SECONDS"
    done
    log_event submitted "$code"
  fi
  set_status finished
  log_event finished
  idle
}

idle() {
  # A run that is over leaves its container up on EC2, to attach to and pull from. In a Modal
  # sandbox (ARX_EXIT_WHEN_OVER=1) this script ends instead: the sandbox ends with it, its billing
  # stops, and its exit snapshot keeps the run's files to read.
  if [ "${ARX_EXIT_WHEN_OVER:-0}" = "1" ]; then
    exit 0
  fi
  sleep infinity &
  wait $!
}

on_stop() {
  # `arx pause`, a box stop or a reboot: end the agent's processes; the run resumes on restart.
  log_event paused
  local jobs
  jobs=$(jobs -p)
  [ -n "$jobs" ] && kill -TERM $jobs 2>/dev/null
  exit 0
}

main() {
  setup
  trap on_stop TERM INT
  count_time &

  # A finished or stopped run only idles if its container is started again (to attach to it).
  case "$(current_status)" in
    finished | stopped) idle ;;
  esac

  if [ "${ARX_AGENT_KIND:-claude-code}" = "oracle" ]; then
    set_status running
    run_oracle
    finish
  fi

  local quick_exits=0 mode started_at code failed
  while [ "$(remaining_seconds)" -gt "$MIN_SESSION_SECONDS" ]; do
    agent_finished && break
    set_status running
    if [ -f "$STATE/started" ]; then
      mode=continue
    else
      mode=start
      touch "$STATE/started"
    fi

    install_credential
    local message=""
    [ "$mode" = "continue" ] && message=$(continue_message)
    log_event "$mode" "$(current_label)" "$message"
    started_at=$(date +%s)
    run_session "$mode" "$message"
    code=$?
    log_event exit "$code"
    agent_finished && break

    if [ "$mode" = "continue" ] && [ "$code" -eq "$NO_SESSION_EXIT" ]; then
      # The session is gone (its files were deleted): start again from the instruction. The
      # workspace is as the agent left it; only its memory of the session is lost.
      rm -f "$STATE/started"
      log_event fresh "no session to continue; starting again from the instruction"
      continue
    fi

    # Only sessions that fail within a minute count as quick exits (an outage, a rate limit). A
    # clean exit is the agent choosing to stop: it is resumed at once and its time counts. A
    # session cut off by the budget (timeout exits 124, or 137 after --kill-after) is not a failure.
    failed=$(( code != 0 && code != 124 && code != 137 ))
    if [ "$failed" -eq 1 ] && [ $(( $(date +%s) - started_at )) -lt 60 ]; then
      quick_exits=$(( quick_exits + 1 ))
    else
      quick_exits=0
    fi

    if [ "$quick_exits" -ge 3 ]; then
      # Several sessions in a row died at once, usually an API outage or a rate limit: wait
      # without spending budget.
      set_status waiting
      log_event waiting "$quick_exits quick exits"
      sleep $(( quick_exits >= 6 ? 300 : 60 ))
    else
      sleep 5
    fi
  done

  finish
}

main
