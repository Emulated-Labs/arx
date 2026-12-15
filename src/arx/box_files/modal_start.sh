#!/usr/bin/env bash
# A run's supervisor in a Modal sandbox, with the environment its main container has on EC2.
#
# Modal adds variables of its own to a sandbox (PYTHONPATH, PYTHONHASHSEED, PIP_ and UV_ settings
# among them), so nothing is taken from this script's environment. The supervisor gets, in
# Compose's order of precedence: the image's own ENV (/arx/image.env), the run's secrets
# (/arx/secrets.env), then arx's settings for the run (/arx/run.env), one KEY=VALUE a line.
#
# Beside it, as root: memory_watch.sh keeps the task's memory limit (Modal would end the whole
# sandbox), and mirror.sh copies the run's logs, state and transcripts to a volume every few
# minutes and once more when the supervisor ends, so they never exist only in the sandbox.
#
#   modal_start.sh                 the supervisor, as root (the sandbox's entrypoint starts it)
#   modal_start.sh attach <user>   a shell as <user> in the agent's environment (`arx attach`)
set -uo pipefail

mapfile -t image_env < /arx/image.env
mapfile -t secret_env < /arx/secrets.env
mapfile -t run_env < /arx/run.env
environment=("${image_env[@]}" "${secret_env[@]}" "${run_env[@]}")

if [ "${1:-}" = "attach" ]; then
  user="$2"
  cd "$(cat /arx/state/workdir 2>/dev/null || pwd)" || exit 1
  exec setpriv --reuid="$(id -u "$user")" --regid="$(id -g "$user")" --init-groups \
    env -i "${environment[@]}" HOME=/arx/home USER="$user" bash
fi

# memory_limit_bytes, agent_user, mirror_seconds, mirror_paths and mirror_secrets, written by arx.
source /arx/sandbox.conf
# What the mirror copies, then "--", then the credential paths inside it that it leaves out.
mirrored=("${mirror_paths[@]}" -- ${mirror_secrets[@]+"${mirror_secrets[@]}"})
mkdir -p /arx/logs
bash /arx/bin/memory_watch.sh "$memory_limit_bytes" "$(id -u "$agent_user")" \
  >> /arx/logs/memory_watch.log 2>&1 &
bash /arx/bin/mirror.sh loop "$mirror_seconds" "${mirrored[@]}" \
  >> /arx/logs/mirror.log 2>&1 &

# HOME first, as Docker sets it: the image's or the run's own value wins. The supervisor is a
# child, not this process, so the run's files are mirrored once more after it ends; `arx stop`
# signals the supervisor itself (its pid in /arx/supervisor.pid).
env -i HOME=/root "${environment[@]}" bash /arx/bin/supervise.sh &
supervisor=$!
echo "$supervisor" > /arx/supervisor.pid
trap 'kill -TERM "$supervisor" 2> /dev/null' TERM INT

# A signal ends `wait` early, while the supervisor is still stopping: wait again until it is gone.
while true; do
  wait "$supervisor"
  code=$?
  kill -0 "$supervisor" 2> /dev/null || break
done

bash /arx/bin/mirror.sh once 0 "${mirrored[@]}" >> /arx/logs/mirror.log 2>&1
exit "$code"
