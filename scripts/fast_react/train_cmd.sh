#!/bin/bash
# usage: train_cmd.sh RUN RESUME ENVS [extra args...]
# Fast-reaction 160 ms training: ex_interp 0.01 (100 Hz), LoS-anchored acquire + first-hit bonus,
# zero-init movement history, training-only 16-d Privileged Critic, harder opponent mix (YaPB 0,2,3,4
# + 35% roaming + sharper peekers/holders), and gradual teacher decay so PPO can surpass the teacher.
set -euo pipefail
cd "$(dirname "$0")/../.."
P="$PWD/.venv/bin/python"
export PYTHONPATH="$PWD"
RUN=$1; RES=$2; ENVS=$3; shift 3
exec "$P" -m train.ppo \
  --run "$RUN" \
  --scenario duel_aimmap,duel_aimmap,aim_aimmap \
  --sides T,CT \
  --resume "$RES" \
  --resume-warmup 15 \
  --no-delay --stage0 12 \
  --envs "$ENVS" --minibatches 3 \
  --lr 3e-5 \
  --round-delays 0.16 \
  --ex-interp 0.01 \
  --act-hist 8 --move-hist --hist-lr-mult 5 \
  --priv-critic --priv-lr-mult 3 \
  --kl-prior checkpoints/bc_fov80/best.pt --kl-coef 0.01 --kl-min 0.005 \
  --rand-delay 0 --rehearsal 0 --no-contest 0.5 --leash 150 --leash-frac 0.8 --min-vis 0.75 --max-dist 1800 \
  --passive-frac 0.1 \
  --offtarget-cost 0.0015 --acquire-bonus 0.35 --acquire-from-los \
  --first-hit-bonus 0.35 --first-hit-window 1.0 --los-move-cost 0.015 --bullet-cost 0 \
  --teacher-coef 0.02 --teacher-min 0.002 --teacher-decay-steps 4e6 \
  --teacher-soft --teacher-aim-only --teacher-near-mult 50 --teacher-near-deg 2 --teacher-pitch-deadband 0.4 \
  --teacher-present --aux-now 0.5 \
  --heads yaw,pitch,attack,fwd,side --ent-attack-mult -12 --ent-attack-ramp 200 --snapshot-every 50 \
  --nav-coef 0.6 --nav-coef-min 0.05 --nav-decay-steps 4e6 \
  --nav-look-deadband 2 --nav-look-follow 100 --nav-goal home --nav-engage-look \
  --selfloc 1.0 --startend 0.5 \
  --duel-random-spawn --duel-gates 0.6,1.1,1.1 --duel-spawn-adapt 4 --search-flip-cost 0.005 \
  --skin-change 0.25 --skin-adapt 4 --arena-wall-frac 0.4 \
  --duel-camp-frac 0 --duel-stage0 2 \
  --duel-diff-mix 0,1,2,4 --duel-roam-frac 0.35 --duel-hold-frac 0.55 \
  --hold-fixed-frac 0.5 --hold-raised-mult 3 --hold-steps-frac 0.30 --hold-hidden-frac 0.15 --arena-hold-frac 0.5 \
  --time-penalty-round 1.0 --duel-timeout-penalty 1.0 \
  --open-switch --open-switch-frac 0.75 --go-look-after 15 --cur-down 0 \
  "$@"
