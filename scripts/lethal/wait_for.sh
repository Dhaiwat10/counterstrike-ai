#!/bin/bash
# usage: wait_for.sh N_RESULTS MAX_SECONDS -- returns when scratch/lethal/results.jsonl has >= N lines, the supervisor
# has exited, or MAX_SECONDS passed; then prints the training trend and the newest exam summary.
cd "$(dirname "$0")/../.."
N=$1; MAX=${2:-5400}; T0=$(date +%s)
while true; do
  L=$(wc -l < scratch/lethal/results.jsonl 2>/dev/null || echo 0)
  [ "$L" -ge "$N" ] && break
  pgrep -f "scripts/lethal/supervisor.py" > /dev/null || { echo "supervisor not running"; break; }
  [ $(( $(date +%s) - T0 )) -ge "$MAX" ] && { echo "timeout"; break; }
  sleep 20
done
date
tail -4 scratch/lethal/supervisor.out | cut -c1-900
.venv/bin/python scripts/lethal/trend.py
