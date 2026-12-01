#!/bin/bash
# usage: wait_box.sh N_RESULTS MAX_SECONDS -- returns when the box's scratch/lethal/results.jsonl has >= N lines (or the
# supervisor there has stopped, or MAX_SECONDS passed), then prints the exam summaries and the training trend.
cd "$(dirname "$0")/../.."
export PATH="$PWD/scratch/lethal_box/bin:$PATH"
N=$1; MAX=${2:-5400}; T0=$(date +%s)
while true; do
  OUT=$(ssh -o ConnectTimeout=20 cs16box 'cd cs2-ai; wc -l < scratch/lethal/results.jsonl; pgrep -f "[s]cripts/lethal/supervisor.py|[b]ox_run" >/dev/null && echo up || echo down' 2>/dev/null | tail -2 | tr '\n' ' ')
  L=$(echo $OUT | cut -d' ' -f1); UP=$(echo $OUT | cut -d' ' -f2)
  [ -n "$L" ] && [ "$L" -ge "$N" ] 2>/dev/null && break
  [ "$UP" = "down" ] && { echo "box supervisor not running"; break; }
  [ $(( $(date +%s) - T0 )) -ge "$MAX" ] && { echo "timeout"; break; }
  sleep 30
done
date
ssh -o ConnectTimeout=20 cs16box 'cd cs2-ai; python3 - <<PY
import json
for l in open("scratch/lethal/results.jsonl"):
    r=json.loads(l); s=r["summary"]; rows=r["rows"]
    print(r["tag"], " ".join(f"{k}={v}" for k,v in s.items()))
    print("    steps_T:", {k:rows.get("steps_T",{}).get(k) for k in ("win_rate","no_contact","timeout_contact")}, "hold0_CT:", rows.get("hold0_CT",{}).get("win_rate"), "jig2_T:", {k:rows.get("jig2_T",{}).get(k) for k in ("win_rate","t_kill_s")}, "bot4 hits/shot:", rows.get("bot4_T",{}).get("hit_steps_per_fire_step"))
PY
grep "\"event\": \"update\"" checkpoints/lethal_box1/log.jsonl | tail -1 | python3 -c "
import json,sys
for l in sys.stdin:
    r=json.loads(l); print({k:(round(r[k],2) if isinstance(r.get(k),float) else r.get(k)) for k in [\"update\",\"sps\",\"kill_rate\",\"kill_strafer\",\"strafer_kill_s\",\"duel_win\",\"duel_CT_win\",\"vel_seen_err\",\"vel_seen_abs\",\"duel_timeout\"]})"
tail -2 scratch_supervisor.out | cut -c1-160' 2>&1 | grep -v "vast.ai\|Have fun"
tail -2 scratch/lethal_box/watchdog.log
