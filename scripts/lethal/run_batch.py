"""Run many diag_engage.py jobs with a bounded number of engines at once.

    echo '[["name", ["--agent", "...", "--mode", "strafe"]], ...]' | python scripts/lethal/run_batch.py OUTDIR [PAR]
Prints one summary line per job (name + the key numbers) when all are done.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEYS = ("win_rate", "loss_rate", "t_acquire_s", "t_first_shot_s", "t_first_hit_s", "t_kill_s", "t_kill_mean_s", "t_hit_to_kill_s",
        "dmg_per_fire_step", "fire_steps_per_round", "fire_run_mean", "pause_med", "fire_when_on_target", "fire_err_med_deg",
        "track_err_moving_deg", "track_lag_deg", "flick_gain_mean")


def main():
    out = Path(sys.argv[1])
    par = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    jobs = json.load(sys.stdin)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    running, todo = [], list(jobs)
    while todo or running:
        while todo and len(running) < par:
            name, args = todo.pop(0)
            if (out / f"{name}.json").exists():
                continue
            lg = open(out / f"{name}.log", "w")
            p = subprocess.Popen([str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/lethal/diag_engage.py"), *args,
                                  "--out", str(out / f"{name}.json")], stdout=lg, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            running.append((name, p, lg))
        time.sleep(1.0)
        for r in list(running):
            if r[1].poll() is not None:
                r[2].close()
                running.remove(r)
    for name, _ in jobs:
        p = out / f"{name}.json"
        if not p.exists():
            print(f"{name}: FAILED (see {out / (name + '.log')})")
            continue
        d = json.loads(p.read_text())
        print(name + ": " + " ".join(f"{k.replace('_s', '').replace('t_', '')}={d[k]}" for k in KEYS if d.get(k) is not None))


if __name__ == "__main__":
    main()
