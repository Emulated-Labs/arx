#!/usr/bin/env bash
set -euo pipefail
echo 40 > /app/work/answer.txt
submit --name close
echo 42 > /app/work/answer.txt
submit --name exact
submit --list
clock
