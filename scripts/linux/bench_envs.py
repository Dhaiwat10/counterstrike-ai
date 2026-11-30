#!/usr/bin/env python3
"""Aggregate throughput of N game instances driven by a random policy (no learning, no GPU).

    PYTHONPATH=$PWD python scripts/linux/bench_envs.py --envs 32 [--seconds 60] [--scenario duel_aimmap] [--res 320x240]

Each instance is one process running CS16Env (one engine, one bridge) with random actions. All instances boot, run a
warm-up, wait at a barrier, then count steps for --seconds; the result is one JSON line with the summed agent steps/s
(one agent step = action_repeat engine ticks + one captured frame, as in training). Run from the repo root (scenarios
read data/arena/ relative to it).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def worker(i, a, barrier, out_q):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from cs16env import CS16Env
    w, h = (int(x) for x in a.res.lower().split("x"))
    try:
        env = CS16Env(a.scenario, width=w, height=h)
        env.action_space.seed(1000 + i)
        env.reset(seed=1000 + i)
        t_end = time.time() + a.warmup
        while time.time() < t_end:
            _, _, term, trunc, _ = env.step(env.action_space.sample())
            if term or trunc:
                env.reset()
    except Exception as e:  # noqa: BLE001 - report every failure kind back to the parent
        barrier.abort()
        out_q.put(dict(i=i, error=f"{type(e).__name__}: {e}"))
        return
    try:
        barrier.wait(timeout=a.boot_timeout)
    except Exception:  # noqa: BLE001
        out_q.put(dict(i=i, error="barrier broken (another instance failed or booted too slowly)"))
        env.close()
        return
    n = resets = 0
    t0 = time.time()
    t_end = t0 + a.seconds
    try:
        while time.time() < t_end:
            _, _, term, trunc, _ = env.step(env.action_space.sample())
            n += 1
            if term or trunc:
                env.reset()
                resets += 1
        out_q.put(dict(i=i, steps=n, resets=resets, wall=time.time() - t0, repeat=env.repeat, tick=env.tick))
    except Exception as e:  # noqa: BLE001
        out_q.put(dict(i=i, error=f"{type(e).__name__}: {e}", steps=n))
    finally:
        env.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--warmup", type=float, default=15.0)
    ap.add_argument("--scenario", default="duel_aimmap")
    ap.add_argument("--res", default="320x240")
    ap.add_argument("--boot-timeout", type=float, default=900.0)
    a = ap.parse_args()
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(a.envs)
    q = ctx.Queue()
    t0 = time.time()
    procs = [ctx.Process(target=worker, args=(i, a, barrier, q), daemon=True) for i in range(a.envs)]
    for p in procs:
        p.start()
    res = []
    deadline = time.time() + a.boot_timeout + a.warmup + a.seconds + 120
    while len(res) < a.envs and time.time() < deadline:
        try:
            res.append(q.get(timeout=5))
        except Exception:  # noqa: BLE001 - queue.Empty
            if not any(p.is_alive() for p in procs) and q.empty():
                break
    for p in procs:
        p.join(timeout=30)
        if p.is_alive():
            p.kill()
    ok = [r for r in res if "error" not in r]
    errs = [r for r in res if "error" in r]
    rec = dict(envs=a.envs, scenario=a.scenario, res=a.res, seconds=a.seconds, ok_instances=len(ok),
               errors=[r["error"] for r in errs][:5], wall_total_s=round(time.time() - t0, 1),
               headless=os.environ.get("CS16_HEADLESS", ""))
    if ok:
        sps = sum(r["steps"] / r["wall"] for r in ok)
        rec.update(agent_steps_per_s=round(sps, 1), per_instance=round(sps / len(ok), 1),
                   game_speed_x=round(sps * ok[0]["repeat"] * ok[0]["tick"], 1),
                   resets=sum(r["resets"] for r in ok))
    print(json.dumps(rec), flush=True)
    return 0 if ok and not errs else 1


if __name__ == "__main__":
    sys.exit(main())
