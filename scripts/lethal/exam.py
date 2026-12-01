"""One exam of a checkpoint for the lethal phase: lethality rows (strafing shooter, passive strafer, aim arena) and
real-duel regression rows, all through scripts/lethal/diag_engage.py at 160 ms. Appends one JSON line to
scratch/lethal/results.jsonl and prints a table.

    PYTHONPATH=$PWD .venv/bin/python scripts/lethal/exam.py CKPT TAG [--size quick|full] [--par 10]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "scratch/lethal"

# (row name, mode, side, rounds quick, rounds full, seed)
ROWS = [
    ("shooter_T", "shooter", "T", 80, 200, 7101), ("shooter_CT", "shooter", "CT", 80, 200, 7102),
    ("strafe_T", "strafe", "T", 60, 120, 7103), ("strafe_CT", "strafe", "CT", 0, 120, 7113),
    ("arena_T", "arena", "T", 100, 300, 7104), ("arena_CT", "arena", "CT", 100, 300, 7105),
    ("bot4_T", "bot4", "T", 80, 300, 7106), ("bot4_CT", "bot4", "CT", 80, 300, 7107),
    ("bot2_T", "bot2", "T", 0, 200, 7114), ("bot2_CT", "bot2", "CT", 0, 200, 7115),
    ("bot0_T", "bot0", "T", 0, 200, 7116), ("bot0_CT", "bot0", "CT", 40, 200, 7108),
    ("peek0_T", "peek0", "T", 40, 200, 7109), ("peek0_CT", "peek0", "CT", 0, 200, 7117),
    ("peek2_T", "peek2", "T", 0, 100, 7118), ("peek2_CT", "peek2", "CT", 40, 100, 7110),
    ("jig2_T", "jig2", "T", 40, 100, 7119), ("jig2_CT", "jig2", "CT", 0, 100, 7120),
    ("hold0_T", "hold0", "T", 0, 200, 7121), ("hold0_CT", "hold0", "CT", 40, 200, 7111),
    ("steps_T", "steps", "T", 40, 200, 7112), ("steps_CT", "steps", "CT", 0, 200, 7122),
]
# size "final": every row from both ends, rounds by opponent kind (about half of "full": fits the end of a rental)
FINAL = {"shooter": 120, "strafe": 60, "arena": 150, "bot4": 150, "bot2": 80, "bot0": 80, "peek0": 80, "peek2": 60,
         "jig2": 60, "hold0": 100, "steps": 100}
COLS = ("win_rate", "loss_rate", "t_first_shot_s", "t_first_hit_s", "t_kill_s", "t_kill_mean_s", "track_lag_deg",
        "fire_err_med_deg", "dmg_per_fire_step", "opening_past", "no_contact")


def eval_device():
    """Where the exam's agents run. On the Mac: the GPU (mps). On a Linux box: the CPU with 2 threads per agent: a
    dozen single-frame agents sharing one CUDA GPU time-slice it badly (the box's first exam took longer than the
    Mac's), while the box has cores to spare. CS16_EVAL_DEVICE overrides."""
    import platform
    return os.environ.get("CS16_EVAL_DEVICE") or ("cpu" if platform.system() == "Linux" else "mps")


def run_exam(ckpt, tag, size="quick", par=10, delay=0.16, fire_p=None):
    d = OUT / "exams" / tag
    d.mkdir(parents=True, exist_ok=True)
    dev = eval_device()
    env = dict(os.environ, PYTHONPATH=str(ROOT), **({"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"} if dev == "cpu" else {}))
    def rounds_of(m, rq, rf):
        return rq if size == "quick" else FINAL[m] if size == "final" else rf
    todo = [(n, m, sd, rounds_of(m, rq, rf), seed) for n, m, sd, rq, rf, seed in ROWS if rounds_of(m, rq, rf) > 0]
    todo.sort(key=lambda r: -r[3] * (3 if r[1][:3] in ("bot", "pee", "hol", "ste", "jig") else 1))  # longest first
    running, t0 = [], time.time()
    queue = list(todo)
    while queue or running:
        while queue and len(running) < par:
            n, m, sd, rounds, seed = queue.pop(0)
            if (d / f"{n}.json").exists():
                continue
            lg = open(d / f"{n}.log", "w")
            p = subprocess.Popen([str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/lethal/diag_engage.py"), "--agent", ckpt,
                                  "--mode", m, "--side", sd, "--rounds", str(rounds), "--seed", str(seed), "--delay", str(delay), "--device", dev,
                                  *(["--fire-p", str(fire_p)] if fire_p is not None else []),
                                  "--out", str(d / f"{n}.json")], stdout=lg, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            running.append((n, p, lg, 1))
            time.sleep(2.0)
        time.sleep(1.0)
        for r in list(running):
            if r[1].poll() is not None:
                r[2].close()
                running.remove(r)
    rows = {}
    for n, m, sd, rounds, seed in todo:
        p = d / f"{n}.json"
        if p.exists():
            rows[n] = json.loads(p.read_text())
    rec = dict(t=time.strftime("%Y-%m-%dT%H:%M:%S"), tag=tag, ckpt=ckpt, size=size, delay_ms=int(delay * 1000), fire_p=fire_p,
               wall_s=round(time.time() - t0), rows={n: {k: v for k, v in r.items() if k not in ("agent",)} for n, r in rows.items()})
    rec["summary"] = summary(rows)
    with open(OUT / ("results.jsonl" if size == "quick" else f"results_{size}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def _avg(rows, names, key):
    v = [rows[n][key] for n in names if n in rows and rows[n].get(key) is not None]
    return round(sum(v) / len(v), 3) if v else None


def summary(rows):
    sh, ar, b4 = ("shooter_T", "shooter_CT"), ("arena_T", "arena_CT"), ("bot4_T", "bot4_CT")
    reg = [n for n in rows if n.split("_")[0] in ("bot0", "bot2", "peek0", "peek2", "hold0", "steps", "jig2")]
    return dict(
        shooter_win=_avg(rows, sh, "win_rate"), shooter_kill_s=_avg(rows, sh, "t_kill_s"), shooter_lag=_avg(rows, sh, "track_lag_deg"),
        strafe_kill_s=_avg(rows, ("strafe_T", "strafe_CT"), "t_kill_s"), strafe_kill_mean_s=_avg(rows, ("strafe_T", "strafe_CT"), "t_kill_mean_s"),
        strafe_win=_avg(rows, ("strafe_T", "strafe_CT"), "win_rate"), strafe_lag=_avg(rows, ("strafe_T", "strafe_CT"), "track_lag_deg"),
        arena_win=_avg(rows, ar, "win_rate"), arena_kill_s=_avg(rows, ar, "t_kill_s"),
        bot4_win=_avg(rows, b4, "win_rate"), bot4_shot_s=_avg(rows, b4, "t_first_shot_s"), bot4_hit_s=_avg(rows, b4, "t_first_hit_s"),
        bot4_kill_s=_avg(rows, b4, "t_kill_s"),
        reg_win=_avg(rows, reg, "win_rate"), reg_min_win=min((rows[n]["win_rate"] for n in reg), default=None),
        reg_kill_s=_avg(rows, reg, "t_kill_s"),
        opening_past=max((rows[n].get("opening_past") or 0.0 for n in rows if "_" in n and n.split("_")[0] not in ("shooter", "strafe", "arena")), default=None),
    )


def table(rec):
    out = [f"== {rec['tag']} ({rec['size']}, {rec['wall_s']} s)  " + " ".join(f"{k}={v}" for k, v in rec["summary"].items())]
    for n, r in rec["rows"].items():
        out.append(f"  {n:11s} n={r['n']:<4d} " + " ".join(f"{k.replace('t_', '').replace('_s', '')}={r.get(k)}" for k in COLS if r.get(k) is not None))
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("tag")
    ap.add_argument("--size", default="quick", choices=("quick", "full", "final"))
    ap.add_argument("--par", type=int, default=10)
    ap.add_argument("--fire-p", default=None, help="greedy fire rule passed to the agents (threshold on P(fire); default argmax)")
    a = ap.parse_args()
    print(table(run_exam(a.ckpt, a.tag, a.size, a.par, fire_p=a.fire_p)), flush=True)
