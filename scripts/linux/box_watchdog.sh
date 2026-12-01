#!/bin/bash
# Run ON THE MAC while a rented box trains: every INTERVAL seconds copy the box's checkpoints and exam results here,
# and end the rental cleanly before the prepaid credit runs out.
#
#   scripts/linux/box_watchdog.sh SSH_HOST INSTANCE_ID RUN [MIN_CREDIT=0.90] [INTERVAL=300] [MIN_BATTERY=20]
#
# Backed up into this checkout (never deletes anything here):
#   checkpoints/RUN/last.pt, checkpoints/RUN/snapshots/, checkpoints/RUN_exam/   <- the box's same paths
#   scratch/lethal_box/                                                           <- the box's scratch/lethal/
# The rental ends (training stopped gracefully, final copy, copy verified, instance destroyed) when
#   - the account's credit falls below MIN_CREDIT dollars, or
#   - this Mac runs on battery and is at or below MIN_BATTERY percent (the unspent credit stays on the account), or
#   - the box's supervisor has finished on its own, or
#   - a file scratch/lethal_box/END_RENTAL exists here.
# If the final copy cannot be verified the instance is NOT destroyed (it stops by itself when the credit is gone).
# SSH_HOST is whatever `ssh` understands (the session's ssh wrapper adds the port); vastai must be on PATH.
set -u
HOST=$1; INST=$2; RUN=$3; MIN=${4:-0.90}; INTERVAL=${5:-300}; BATT_MIN=${6:-20}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
LOG=scratch/lethal_box/watchdog.log
mkdir -p scratch/lethal_box "checkpoints/$RUN/snapshots" "checkpoints/${RUN}_exam"
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

backup() {  # returns 0 if every rsync succeeded
  local ok=0
  rsync -a --timeout=120 "$HOST:cs2-ai/checkpoints/${RUN}_exam/" "checkpoints/${RUN}_exam/" || ok=1
  rsync -a --timeout=120 "$HOST:cs2-ai/checkpoints/$RUN/last.pt" "checkpoints/$RUN/last.pt" || ok=1
  rsync -a --timeout=120 "$HOST:cs2-ai/checkpoints/$RUN/snapshots/" "checkpoints/$RUN/snapshots/" || ok=1
  rsync -a --timeout=120 "$HOST:cs2-ai/checkpoints/$RUN/log.jsonl" "checkpoints/$RUN/log.jsonl" || ok=1
  rsync -a --timeout=120 --exclude 'exams/*/*.log' "$HOST:cs2-ai/scratch/lethal/" scratch/lethal_box/ || ok=1
  return $ok
}

battery() {  # "PCT on_battery(0/1)"
  local b; b=$(pmset -g batt 2>/dev/null)
  echo "$(echo "$b" | grep -o '[0-9]*%' | head -1 | tr -d '%') $(echo "$b" | grep -q "Battery Power" && echo 1 || echo 0)"
}

credit() { vastai show user --raw 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin).get("credit", ""))' 2>/dev/null; }

say "watchdog started: host $HOST, instance $INST, run $RUN, ends below \$$MIN credit, backup every ${INTERVAL}s"
while true; do
  if backup; then
    say "backup ok: $(ls "checkpoints/${RUN}_exam" 2>/dev/null | wc -l | tr -d ' ') examined checkpoints, last.pt $(stat -f %Sm -t %H:%M "checkpoints/$RUN/last.pt" 2>/dev/null)"
  else
    say "backup had errors (box unreachable?)"
  fi
  C=$(credit)
  read -r BPCT BON <<<"$(battery)"
  # heartbeat for the box's dead-man switch (scratch/lethal/heartbeat: stale for 40 min = this Mac is gone)
  ssh -o ConnectTimeout=20 "$HOST" 'date +%s > cs2-ai/scratch/lethal/heartbeat' 2>/dev/null
  say "credit \$$C, battery ${BPCT}%$([ "$BON" = 1 ] && echo ' (on battery)')"
  SUP=$(ssh -o ConnectTimeout=20 "$HOST" 'pgrep -f "[s]cripts/lethal/supervisor.py|[b]ox_run" >/dev/null && echo up || echo down' 2>/dev/null | tail -1)
  WHY=""
  [ -n "$C" ] && python3 -c "import sys; sys.exit(0 if float('$C') < float('$MIN') else 1)" && WHY="credit \$$C below \$$MIN"
  [ "$BON" = 1 ] && [ -n "$BPCT" ] && [ "$BPCT" -le "$BATT_MIN" ] && WHY="this Mac is on battery at ${BPCT}%"
  [ "$SUP" = "down" ] && WHY="the box's supervisor has finished"
  [ -e scratch/lethal_box/END_RENTAL ] && WHY="END_RENTAL file"
  if [ -n "$WHY" ]; then
    say "ending the rental: $WHY (credit \$$C)"
    ssh -o ConnectTimeout=20 "$HOST" 'pkill -f "[b]ox_run.sh"; pkill -TERM -f "[s]cripts/lethal/supervisor.py"; for i in $(seq 1 40); do pgrep -f "[t]rain.ppo" >/dev/null || break; sleep 5; done; pkill -f "[x]ash3d -game"; true' 2>/dev/null
    backup; backup
    # verify: a checksum dry run must list no file that still differs
    DIFF=$( { rsync -anc --timeout=300 --out-format='%n' "$HOST:cs2-ai/checkpoints/${RUN}_exam/" "checkpoints/${RUN}_exam/"; \
              rsync -anc --timeout=300 --out-format='%n' "$HOST:cs2-ai/checkpoints/$RUN/last.pt" "checkpoints/$RUN/last.pt"; } 2>&1 | grep -v '/$' | grep -v -e '^Welcome to vast.ai' -e '^Have fun' | grep -c . )  # the host's login banner is not a file
    if [ "$DIFF" = "0" ] && [ -s "checkpoints/$RUN/last.pt" ]; then
      say "final copy verified (checksums match); destroying instance $INST"
      vastai destroy instance "$INST" -y 2>&1 | tee -a "$LOG"  # -y: without it the CLI waits for a typed confirmation
      say "done. credit left: \$$(credit)"
    else
      say "final copy NOT verified ($DIFF files differ or last.pt missing): instance left running; it stops when the credit is gone"
    fi
    exit 0
  fi
  sleep "$INTERVAL"
done
