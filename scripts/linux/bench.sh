#!/usr/bin/env bash
# Measure the real speed-up on the rented box BEFORE paying for long runs: agent steps/s for 1, 8, 16, 32, 64 game
# instances with a random policy, and (with CKPT) real PPO training throughput from a checkpoint on the GPU.
#
#   source scripts/linux/env.sh
#   scripts/linux/bench.sh                                     # random policy only
#   CKPT=checkpoints/lethal_l1/last.pt TRAIN_CMD=scripts/lethal/train_cmd.sh scripts/linux/bench.sh
#
# Knobs (environment): COUNTS ("1 8 16 32 64"), SECONDS_PER_RUN (60), SCENARIO (duel_aimmap), RES (320x240),
# CKPT (checkpoint to resume; empty = skip the PPO rows), TRAIN_CMD (recipe script, see bench_ppo.py), PPO_ARGS
# (extra train.ppo args when TRAIN_CMD is empty), PPO_UPDATES (8), CS16_HEADLESS (mode, from env.sh).
# Output: one table on stdout, raw JSON lines + the table in results/linux_bench/<timestamp>/.
# Mac reference (12 instances, 12 cores, the lethal recipe): about 95 agent steps/s in training.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
PY=${PY:-$REPO/.venv/bin/python}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
COUNTS=${COUNTS:-"1 8 16 32 64"}
SECS=${SECONDS_PER_RUN:-60}
SCENARIO=${SCENARIO:-duel_aimmap}
RES=${RES:-320x240}
CKPT=${CKPT:-}
TRAIN_CMD=${TRAIN_CMD:-}
OUT=results/linux_bench/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"

{
  echo "host: $(hostname)  $(uname -srm)  cpus=$(nproc)  mem=$(free -g 2>/dev/null | awk '/Mem:/{print $2"G"}')"
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  echo "headless mode: ${CS16_HEADLESS:-<native window>}  scenario: $SCENARIO  res: $RES"
} | tee "$OUT/host.txt"

jget() { "$PY" -c 'import json,sys; r=json.loads(sys.argv[1]); print(r.get(sys.argv[2], ""))' "$1" "$2" 2>/dev/null; }

declare -A RAND PPO
for n in $COUNTS; do
  echo "-- random policy, $n instances" >&2
  line=$("$PY" scripts/linux/bench_envs.py --envs "$n" --seconds "$SECS" --scenario "$SCENARIO" --res "$RES" | tail -1)
  echo "$line" >>"$OUT/random.jsonl"
  RAND[$n]="$(jget "$line" agent_steps_per_s)|$(jget "$line" per_instance)|$(jget "$line" game_speed_x)|$(jget "$line" ok_instances)"
  [ -z "$(jget "$line" agent_steps_per_s)" ] && echo "   failed: $line" >&2
  if [ -n "$CKPT" ]; then
    echo "-- PPO from $CKPT, $n instances" >&2
    if [ -n "$TRAIN_CMD" ]; then
      line=$("$PY" scripts/linux/bench_ppo.py --envs "$n" --resume "$CKPT" --train-cmd "$TRAIN_CMD" --updates "${PPO_UPDATES:-8}" | tail -1)
    else
      # shellcheck disable=SC2086
      line=$("$PY" scripts/linux/bench_ppo.py --envs "$n" --resume "$CKPT" --updates "${PPO_UPDATES:-8}" -- ${PPO_ARGS:-} | tail -1)
    fi
    echo "$line" >>"$OUT/ppo.jsonl"
    PPO[$n]="$(jget "$line" steps_per_s)|$(jget "$line" roll_s)|$(jget "$line" upd_s)"
    [ -z "$(jget "$line" steps_per_s)" ] && echo "   failed: $line" >&2
  fi
done

{
  echo
  printf '| instances | random: agent steps/s | per instance | game speed | ok |'
  [ -n "$CKPT" ] && printf ' PPO train steps/s | rollout s | update s | vs Mac 95/s |'
  echo
  printf '|---|---|---|---|---|'; [ -n "$CKPT" ] && printf '%s' '---|---|---|---|'; echo
  for n in $COUNTS; do
    IFS='|' read -r s per gs ok <<<"${RAND[$n]}"
    printf '| %s | %s | %s | %s | %s |' "$n" "${s:--}" "${per:--}" "${gs:+${gs}x}" "${ok:--}"
    if [ -n "$CKPT" ]; then
      IFS='|' read -r ps rs us <<<"${PPO[$n]}"
      x=""; [ -n "$ps" ] && x=$(awk -v a="$ps" 'BEGIN{printf "%.1fx", a/95}')
      printf ' %s | %s | %s | %s |' "${ps:--}" "${rs:--}" "${us:--}" "${x:--}"
    fi
    echo
  done
} | tee "$OUT/table.md"
echo "raw results: $OUT" >&2
