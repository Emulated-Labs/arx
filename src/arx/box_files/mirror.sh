#!/usr/bin/env bash
# Copies a Modal run's logs, state and the agent's session transcripts to the run's folder of the
# mirror volume (mounted at /arx-mirror, root's), so they never exist only in the sandbox: a
# sandbox that is lost without an exit snapshot leaves them there, and `arx status`, `logs` and
# `pull` read them from it (modal_runs.reader_box). The agent's credential files are never copied:
# none is among the paths it is given, and one that sits inside such a path (Codex's auth.json in
# .codex) is named after "--" and left out.
#
#   mirror.sh loop <seconds> <path under /arx/home>... [-- <path to leave out>...]   every <seconds>
#   mirror.sh once 0 <path under /arx/home>... [-- <path to leave out>...]           copy once
#
# Both run as root.
set -uo pipefail

MIRROR=/arx-mirror
mode="$1"
seconds="$2"
shift 2
paths=()
# Exact member names, not patterns: a path is left out with everything under it.
left_out=(--anchored --no-wildcards)
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
  paths+=("$1")
  shift
done
[ "$#" -gt 0 ] && shift
for path in "$@"; do
  left_out+=("--exclude=$path")
done

copy() {
  [ -d "$MIRROR" ] || return 0
  mkdir -p "$MIRROR/bin" "$MIRROR/home"
  cp -f /arx/run.json "$MIRROR/" 2>/dev/null
  cp -f /arx/bin/instruction.md "$MIRROR/bin/" 2>/dev/null
  cp -R --preserve=mode,timestamps /arx/logs /arx/state "$MIRROR/" 2>/dev/null
  local path
  for path in ${paths[@]+"${paths[@]}"}; do
    [ -e "/arx/home/$path" ] || continue
    # tar, for its --exclude: modes and times are kept as `cp --preserve=mode,timestamps` kept
    # them, and the copy is root's. A file the agent writes while it is read is copied as read.
    tar -C /arx/home -cf - "${left_out[@]}" "$path" 2>/dev/null \
      | tar -C "$MIRROR/home" -xpf - --no-same-owner 2>/dev/null
  done
  sync
  echo "mirrored at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
}

if [ "$mode" = "once" ]; then
  copy
  exit 0
fi
while sleep "$seconds"; do
  copy
done
