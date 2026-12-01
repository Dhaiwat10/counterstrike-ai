#!/bin/bash
# usage: tripwire.sh MINUTES [MIN_KILL=0.75] [MAX_FIRE=0.18] -- watch the box's training log; exit early (and say so) if
# the training kill rate falls below MIN_KILL or the share of firing steps rises above MAX_FIRE.
cd "$(dirname "$0")/../.."
export PATH="$PWD/scratch/lethal_box/bin:$PATH"
MIN=${1:-20}; MK=${2:-0.75}; MF=${3:-0.18}; T0=$(date +%s)
while [ $(( $(date +%s) - T0 )) -lt $(( MIN * 60 )) ]; do
  sleep 120
  OUT=$(ssh -o ConnectTimeout=20 cs16box 'cd cs2-ai; grep "\"event\": \"update\"" checkpoints/lethal_box1/log.jsonl | tail -4' 2>/dev/null | python3 -c "
import json,sys
rows=[json.loads(l) for l in sys.stdin if l.startswith('{')]
rows=[r for r in rows if not r.get('warmup')]
if rows:
    r=rows[-1]; kr=sum(x['kill_rate'] for x in rows)/len(rows); ff=sum(x['fire_frac'] for x in rows)/len(rows)
    print(f\"{r['update']} kill={kr:.3f} fire_frac={ff:.3f} ent_attack={r.get('ent_attack',0):.3f} kl={r.get('kl',0):.3f} clip={r.get('clipfrac',0):.2f} kl_stopped={r.get('kl_stopped',0)} sps={r.get('sps',0):.0f} strafer={r.get('kill_strafer',0):.2f} duel={r.get('duel_win',0):.2f}/{r.get('duel_CT_win',0):.2f} trip={'YES' if (kr < $MK or ff > $MF or ff < 0.03) else 'no'}\")
")
  echo "$(date +%H:%M) $OUT"
  case "$OUT" in *trip=YES*) echo "TRIPWIRE: training degraded"; exit 1;; esac
done
echo "tripwire window passed"
