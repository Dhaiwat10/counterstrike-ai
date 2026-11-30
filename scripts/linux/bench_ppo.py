#!/usr/bin/env python3
"""Steady-state training throughput of train.ppo from a real checkpoint (games on CPU, learner on the GPU).

    PYTHONPATH=$PWD python scripts/linux/bench_ppo.py --envs 32 --resume checkpoints/lethal_l1/last.pt \\
        [--train-cmd scripts/lethal/train_cmd.sh] [--updates 8] [-- extra train.ppo args]

With --train-cmd (a script called as `CMD RUN RESUME HOURS [args...]`, like scripts/lethal/train_cmd.sh) the run uses
exactly that recipe; otherwise `python -m train.ppo --run RUN --resume RESUME` plus the extra args, which must match
the checkpoint's architecture flags (e.g. --act-hist 8 --move-hist --priv-critic for the lethal runs). --envs and
--max-steps are appended last, so they win. The trainer's per-update JSON lines are timestamped as they arrive;
steps/s is measured between the first update after --skip and the last one, so engine boot and the first slow updates
are excluded. The bench run's directory checkpoints/RUN is deleted afterwards unless --keep.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envs", type=int, required=True)
    ap.add_argument("--resume", required=True)
    ap.add_argument("--train-cmd", default="")
    ap.add_argument("--updates", type=int, default=8, help="stop after this many update records")
    ap.add_argument("--skip", type=int, default=2, help="updates to ignore at the start")
    ap.add_argument("--rollout", type=int, default=128, help="train.ppo --rollout (only used to size --max-steps)")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--run", default="")
    ap.add_argument("--keep", action="store_true")
    a, extra = ap.parse_known_args()
    extra = [x for x in extra if x != "--"]
    run = a.run or f"bench_ppo_{a.envs}_{int(time.time())}"
    max_steps = a.envs * a.rollout * (a.updates + 2)
    tail = [*extra, "--envs", str(a.envs), "--max-steps", str(max_steps)]
    if a.train_cmd:
        cmd = [a.train_cmd, run, a.resume, "1.0", *tail]
    else:
        cmd = [sys.executable, "-m", "train.ppo", "--run", run, "--resume", a.resume, "--hours", "1.0", *tail]
    env = dict(os.environ, PYTHONPATH=str(REPO) + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                         start_new_session=True)
    recs, tail_lines, gpu = [], [], None
    try:
        for line in p.stdout:
            tail_lines = (tail_lines + [line.rstrip()])[-30:]
            if time.time() - t0 > a.timeout:
                break
            if not line.startswith("{"):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("event") == "start" and "device" in r:
                gpu = r["device"]
            if r.get("event") == "update":
                recs.append((time.time(), r["steps"], r))
                if len(recs) >= a.updates:
                    break
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
        if not a.keep:
            shutil.rmtree(REPO / "checkpoints" / run, ignore_errors=True)
    out = dict(envs=a.envs, updates=len(recs), cmd=" ".join(cmd[:6]) + " ...", device=gpu,
               wall_total_s=round(time.time() - t0, 1))
    use = recs[a.skip:]
    if len(use) >= 2:
        (ta, sa, _), (tb, sb, last) = use[0], use[-1]
        out.update(steps_per_s=round((sb - sa) / (tb - ta), 1), roll_s=last.get("roll_s"), upd_s=last.get("upd_s"),
                   trainer_sps_cumulative=round(last.get("sps", 0.0), 1))
        print(json.dumps(out), flush=True)
        return 0
    out["error"] = "too few update records"
    out["log_tail"] = tail_lines[-15:]
    print(json.dumps(out), flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
