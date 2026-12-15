#!/usr/bin/env bash
# The task's memory limit in a Modal sandbox, kept as Docker's limit keeps it on EC2.
#
# Modal ends the whole sandbox when it reaches its memory (the supervisor and the run with it), and
# gVisor gives no cgroup of our own to put the agent in. So the sandbox gets headroom above the
# task's limit (modal_runs.MEMORY_HEADROOM_MB), and this loop, as root, kills the agent's largest
# process when the sandbox's usage passes the task's limit, as the kernel's OOM killer would in
# the run's container on EC2: that process dies, and the run goes on.
#
#   memory_watch.sh <limit bytes> <agent uid>
set -uo pipefail

LIMIT="$1"
AGENT_UID="$2"

# The sandbox's memory use as Modal counts it (gVisor's cgroup v1); tests point it elsewhere.
USAGE="${ARX_MEMORY_USAGE_FILE:-/sys/fs/cgroup/memory/memory.usage_in_bytes}"
TICK="${ARX_MEMORY_TICK_SECONDS:-0.5}"
TRANSCRIPT=/arx/logs/agent.jsonl

usage() { cat "$USAGE" 2>/dev/null || echo 0; }

largest_agent_process() {
  # The pid and resident kB of the agent's largest process, from /proc (no ps in many images).
  local best="" best_kb=0 status uid kb pid
  for status in /proc/[0-9]*/status; do
    pid="${status#/proc/}"
    pid="${pid%/status}"
    uid=$(awk '/^Uid:/ {print $2}' "$status" 2>/dev/null)
    [ "$uid" = "$AGENT_UID" ] || continue
    kb=$(awk '/^VmRSS:/ {print $2}' "$status" 2>/dev/null)
    if [ -n "$kb" ] && [ "$kb" -gt "$best_kb" ]; then
      best="$pid"
      best_kb="$kb"
    fi
  done
  echo "$best $best_kb"
}

log_kill() {
  local used_seconds
  used_seconds=$(cat /arx/state/used_seconds 2>/dev/null || echo 0)
  printf '{"type":"arx","event":"memory_kill","at":"%s","used_seconds":%s,"detail":"%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$used_seconds" "$1" >> "$TRANSCRIPT"
}

while sleep "$TICK"; do
  used=$(usage)
  [ "$used" -gt "$LIMIT" ] || continue
  read -r pid kb < <(largest_agent_process)
  [ -n "$pid" ] || continue
  name=$(tr -d '\0' < "/proc/$pid/comm" 2>/dev/null)
  kill -KILL "$pid" 2>/dev/null || continue
  log_kill "killed $name (pid $pid, $((kb / 1024)) MiB resident): the run used $((used / 1048576)) MiB of its $((LIMIT / 1048576)) MiB"

  # Give the memory time to come back before reading the usage again.
  sleep 2
done
