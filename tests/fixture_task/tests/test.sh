#!/usr/bin/env bash
# Public score: closeness of the answer to TARGET. Private score: the same, halved for a wrong answer.
set -uo pipefail
mkdir -p /logs/verifier
answer=$(tr -dc '0-9-' < /app/work/answer.txt 2>/dev/null || true)
python3 - "${answer:-}" "$TARGET" <<'PY'
import json, sys
answer, target = sys.argv[1], int(sys.argv[2])
if not answer.lstrip("-").isdigit():
    reward = {"valid": 0}
else:
    closeness = max(0.0, 1.0 - abs(int(answer) - target) / target)
    private = closeness if int(answer) == target else closeness / 2
    reward = {"reward": private, "public": closeness, "private": private, "valid": 1}
open("/logs/verifier/reward.json", "w").write(json.dumps(reward))
print(json.dumps(reward))
PY
