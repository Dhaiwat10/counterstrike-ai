#!/bin/bash
# usage: train_cmd.sh RUN RESUME HOURS [extra args...]
# "Lethal" 160 ms training (2026-11-30): the fast-reaction Phase 2 recipe plus
#   - a teacher that LEADS moving targets (aims where the enemy will be, --teacher-lead 1) and aims 7 units above the
#     chest point (--teacher-dz 7: more head hits), with corrections of 2-12 degrees weighted up (--teacher-mid-*);
#   - aim-arena rounds against the scripted STRAFING SHOOTER (strafes, stops, taps back: --strafe-frac) and more rounds
#     against the passive strafer (--passive-frac), peekers that jiggle while out (--peek-jiggle);
#   - a bonus for killing fast after first sight (--kill-speed-bonus) and a doubled off-target cost.
# Later arguments override earlier ones (argparse), so the supervisor appends its changes after "$@".
set -euo pipefail
cd "$(dirname "$0")/../.."
P="$PWD/.venv/bin/python"
export PYTHONPATH="$PWD"
RUN=$1; RES=$2; HOURS=$3; shift 3
exec "$P" -m train.ppo \
  --run "$RUN" \
  --scenario duel_aimmap,aim_aimmap \
  --sides T,CT \
  --resume "$RES" \
  --resume-warmup 10 \
  --hours "$HOURS" \
  --no-delay --stage0 12 \
  --envs 12 --minibatches 3 \
  --lr 3e-5 \
  --round-delays 0.16 \
  --ex-interp 0.01 \
  --act-hist 8 --move-hist --hist-lr-mult 5 \
  --priv-critic --priv-lr-mult 3 \
  --kl-prior checkpoints/bc_fov80/best.pt --kl-coef 0.005 --kl-min 0.005 \
  --rand-delay 0 --rehearsal 0 --no-contest 0.5 --leash 150 --leash-frac 0.8 --min-vis 0.75 --max-dist 1800 \
  --passive-frac 0.15 --strafe-frac 0.5 --strafe-diffs 0,0,1,1,2 \
  --offtarget-cost 0.003 --acquire-bonus 0.40 --acquire-from-los \
  --first-hit-bonus 0.40 --first-hit-window 2.0 --los-move-cost 0.02 --bullet-cost 0 \
  --first-shot-bonus 0.45 --first-shot-window 0.80 --first-shot-deg 3.0 --first-shot-speed 100.0 \
  --kill-speed-bonus 0.5 --kill-speed-window 2.5 \
  --teacher-coef 0.03 --teacher-min 0.03 --teacher-decay-steps 4e6 \
  --teacher-soft --teacher-aim-only --teacher-near-mult 50 --teacher-near-deg 2 --teacher-pitch-deadband 0.4 \
  --teacher-mid-mult 6 --teacher-mid-deg 12 \
  --teacher-present --teacher-lead 1 --teacher-dz 7 --aux-now 0.5 \
  --heads yaw,pitch,attack,fwd,side --ent-attack-mult -4 --ent-attack-ramp 0 --snapshot-every 50 \
  --nav-coef 0.2 --nav-coef-min 0.2 --nav-decay-steps 4e6 \
  --nav-look-deadband 2 --nav-look-follow 100 --nav-goal home --nav-engage-look \
  --selfloc 1.0 --startend 0.5 \
  --duel-random-spawn --duel-gates 0.6,1.1,1.1 --duel-spawn-adapt 4 --search-flip-cost 0.005 \
  --skin-change 0.25 --skin-adapt 4 --arena-wall-frac 0.4 \
  --duel-camp-frac 0 --duel-stage0 2 \
  --duel-diff-mix 0,2,4 --duel-roam-frac 0.40 --duel-hold-frac 0.45 --peek-jiggle 0.5 \
  --hold-fixed-frac 0.5 --hold-raised-mult 3 --hold-steps-frac 0.30 --hold-hidden-frac 0.15 --arena-hold-frac 0.5 \
  --time-penalty-round 1.0 --duel-timeout-penalty 1.0 \
  --open-switch --open-switch-frac 0.75 --go-look-after 15 --cur-down 0 \
  "$@"
