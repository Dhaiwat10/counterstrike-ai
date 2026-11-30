"""Unattended train -> exam loop for the lethal phase (one machine).

    nohup caffeinate -is .venv/bin/python scripts/lethal/supervisor.py --run lethal_l1 \
        --start checkpoints/fast_react_best/p2_best_u31800.pt --cycles 8 --hours 1.0 > scratch/lethal/supervisor.out 2>&1 &

Each cycle: train `--hours` from the run's last.pt (the first cycle from --start), then a quick exam
(scripts/lethal/exam.py) of the newest snapshot; one line per exam in scratch/lethal/results.jsonl, notes in
scratch/lethal/log.md. Extra trainer arguments for the NEXT cycle can be put in scratch/lethal/extra_args.txt (one
line, re-read every cycle). A file scratch/lethal/STOP ends the loop after the current step.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
D = ROOT / "scratch/lethal"
PY = str(ROOT / ".venv/bin/python")
child = None


def log(msg):
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(D / "log.md", "a") as f:
        f.write(f"\n## {stamp} {msg}\n")
    print(f"[{stamp}] {msg}", flush=True)


def stop_child(*_):
    if child is not None and child.poll() is None:
        try:
            os.killpg(os.getpgid(child.pid), signal.SIGINT)
        except ProcessLookupError:
            pass
    (D / "STOP").write_text("signal\n")


def kill_orphans():
    out = subprocess.run(["pgrep", "-f", "xash3d -game"], capture_output=True, text=True).stdout.split()
    for pid in out:
        pp = subprocess.run(["ps", "-o", "ppid=", "-p", pid], capture_output=True, text=True).stdout.strip()
        if pp == "1":
            try:
                os.kill(int(pid), signal.SIGKILL)
            except (ProcessLookupError, ValueError):
                pass


def newest_snapshot(run):
    snaps = sorted((ROOT / "checkpoints" / run / "snapshots").glob("update_*.pt"))
    return snaps[-1] if snaps else None


def main():
    global child
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--cycles", type=int, default=8)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--par", type=int, default=12)
    ap.add_argument("--keep", type=int, default=6, help="snapshots kept in the run folder (examined ones are copied)")
    a = ap.parse_args()
    D.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, stop_child)
    signal.signal(signal.SIGINT, stop_child)
    (D / "STOP").unlink(missing_ok=True)
    from scripts.lethal.exam import run_exam, table
    keep_dir = ROOT / "checkpoints" / f"{a.run}_exam"
    keep_dir.mkdir(parents=True, exist_ok=True)
    log(f"Supervisor started: run {a.run}, {a.cycles} cycles of {a.hours} h, start {a.start}")
    for cyc in range(1, a.cycles + 1):
        if (D / "STOP").exists():
            break
        last = ROOT / "checkpoints" / a.run / "last.pt"
        resume = str(last) if last.exists() else a.start
        extra = shlex.split((D / "extra_args.txt").read_text()) if (D / "extra_args.txt").exists() else []
        if last.exists():
            extra = ["--resume-warmup", "2"] + extra
        kill_orphans()
        log(f"Cycle {cyc}: training {a.hours} h from {resume} (extra: {' '.join(extra) or '-'})")
        with open(D / f"train_{a.run}.log", "a") as lg:
            child = subprocess.Popen([str(ROOT / "scripts/lethal/train_cmd.sh"), a.run, resume, str(a.hours), *extra],
                                     stdout=lg, stderr=subprocess.STDOUT, start_new_session=True)
            rc = child.wait()
        child = None
        kill_orphans()
        snap = newest_snapshot(a.run)
        if rc != 0 and snap is None:
            log(f"Cycle {cyc}: trainer failed (rc={rc}) with no snapshot; stopping. See scratch/lethal/train_{a.run}.log")
            break
        if rc != 0:
            log(f"Cycle {cyc}: trainer exited rc={rc}; examining the newest snapshot anyway")
        if (D / "STOP").exists():
            break
        u = int(snap.stem.split("_")[1])
        kept = keep_dir / f"u{u}.pt"
        shutil.copy2(snap, kept)
        for old in sorted((ROOT / "checkpoints" / a.run / "snapshots").glob("update_*.pt"))[:-a.keep]:
            old.unlink(missing_ok=True)
        log(f"Cycle {cyc}: exam of update {u}")
        try:
            rec = run_exam(str(kept.relative_to(ROOT)), f"{a.run}_u{u}", "quick", a.par)
            log("Exam " + rec["tag"] + ": " + json.dumps(rec["summary"]))
            print(table(rec), flush=True)
        except Exception as e:  # noqa: BLE001 -- an exam failure must not end the night's training
            log(f"Cycle {cyc}: exam failed: {e!r}")
        kill_orphans()
    log("Supervisor finished.")


if __name__ == "__main__":
    main()
