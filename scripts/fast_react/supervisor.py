"""Self-driving fast-reaction 160 ms training supervisor for the MacBook.

Runs standalone on the MacBook and writes dashboard-compatible files to scratch/fast_react/
(status.json, results.jsonl, progress.jsonl, log.md) so dashboard/delay_server.py can monitor it live:

    # On MacBook:
    cd ~/code/cs2-ai && nohup caffeinate -i .venv/bin/python scripts/fast_react/supervisor.py \
        > scratch/fast_react/supervisor.out 2>&1 &

    # On viewer machine:
    DELAY_HOST=user@host DELAY_DIR=~/code/cs2-ai/scratch/fast_react \
        .venv/bin/python dashboard/delay_server.py

Lifecycle:
  1. Zero-training baseline exam of delay160_passed_update29800.pt at 160 ms + ex_interp 0.01.
  2. Phase 1 (fast_react_p1, up to 3000 updates): Privileged Critic + LoS speed rewards + harder mix
     + teacher decay (nav 0.6->0.05, teacher 0.02->0.002). Quick exam every 400 updates.
  3. Phase 2 (fast_react_p2, up to 2500 updates): Near-pure RL fine-tune from best Phase 1 checkpoint
     (nav 0.05->0.0, teacher 0.002->0.0, lr 1.5e-5). Quick exam every 400 updates.
  4. Full 300-round final exam on the best overall checkpoint -> checkpoints/fast_react_best/fast_react_final.pt.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)

PY = str(ROOT / ".venv/bin/python")
D = ROOT / "scratch/fast_react"
EXAMS_DIR = D / "exams"
LOGS_DIR = D / "logs"
STATE_PATH = D / "sup_state.json"
LOG_PATH = D / "log.md"
BEST_DIR = ROOT / "checkpoints/fast_react_best"

START_CKPT = "checkpoints/delay_best/delay160_passed_update29800.pt"
DELAY_MS = 160
DELAY_S = 0.16
EX_INTERP = 0.01
MAX_ENGINES = 12
TRAIN_ENVS = 12
LAUNCH_GAP_S = 15
POLL_S = 30
EXAM_EVERY_UPDATES = 400
P1_MAX_UPDATES = 3000
P2_MAX_UPDATES = 2500
KEEP_SNAPSHOTS = 4

# Safety limits
BATTERY_MIN = 40
AC_OFF_MAX_S = 600
DISK_MIN_GB = 10.0

# Original 160 ms regression marks + fast-reaction targets
ARENA_MARK = {"T": 0.926, "CT": 0.902}
TARGET_BOT4_WIN = 0.75
TARGET_SHOT_S = 0.35
P1_EARLY_BOT4 = 0.62
P1_EARLY_SHOT_S = 0.38

OPP_LABEL = {
    "peek0": "scripted peeker, difficulty 0",
    "hold0": "holder, difficulty 0",
    "steps": "holder on the stone steps (4 outfits)",
    "bot0": "roaming bot 0",
    "bot2": "roaming bot 2 (normal)",
    "bot3": "roaming bot 3 (hard)",
    "bot4": "roaming bot 4 (expert)",
    "peek2": "scripted peeker, difficulty 2",
    "arena": "aim arena bot",
}


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def append_atomic(path: Path, line: str) -> None:
    old = path.read_text() if path.exists() else ""
    write_atomic(path, old + line + "\n")


def log(msg: str) -> None:
    stamp = datetime.datetime.now().strftime("%H:%M")
    append_atomic(LOG_PATH, f"\n## {datetime.date.today()} {stamp} {msg}")
    print(f"[{stamp}] {msg}", flush=True)


def machine_stats() -> dict:
    eng = int(subprocess.run("pgrep -f 'xash3d -game' | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 0)
    try:
        b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    except FileNotFoundError:  # no pmset (Linux box): no battery
        b = "AC Power"
    m = re.search(r"(\d+)%", b)
    return dict(engines=eng, battery_pct=int(m.group(1)) if m else None, on_ac="AC Power" in b,
                free_gb=round(shutil.disk_usage(ROOT).free / 1e9, 1))


def write_status(state: str, message: str, **extra) -> None:
    p = D / "status.json"
    st = json.loads(p.read_text()) if p.exists() else dict(
        target_ms=DELAY_MS, stages_ms=[DELAY_MS], stage_ms=DELAY_MS,
        run=None, update=None, start_update=29800, updates_per_hour=None,
        started=now_iso(), best={},
    )
    st.update(state=state, message=message, updated=now_iso(), **machine_stats(), **extra)
    write_atomic(p, json.dumps(st, indent=1))


def kill_orphan_engines() -> int:
    out = subprocess.run(["pgrep", "-f", "xash3d -game"], capture_output=True, text=True).stdout.split()
    n = 0
    for pid_s in out:
        try:
            pid = int(pid_s)
            ppid = int(subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True).stdout.strip() or 0)
            if ppid == 1:
                os.kill(pid, signal.SIGKILL)
                n += 1
        except (ValueError, ProcessLookupError):
            pass
    return n


def alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(st) and not st.startswith("Z")


def stop_proc(proc: subprocess.Popen | None, timeout: float = 45.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    except ProcessLookupError:
        return
    t0 = time.time()
    while proc.poll() is None and time.time() - t0 < timeout:
        time.sleep(0.5)
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def prune_snapshots(run_name: str) -> None:
    snap_dir = ROOT / "checkpoints" / run_name / "snapshots"
    if not snap_dir.is_dir():
        return
    snaps = sorted(snap_dir.glob("update_*.pt"))
    for old in snaps[:-KEEP_SNAPSHOTS]:
        try:
            old.unlink()
        except OSError:
            pass


def read_latest_log(run_name: str) -> tuple[dict | None, list[dict]]:
    p = ROOT / "checkpoints" / run_name / "log.jsonl"
    if not p.exists():
        return None, []
    rows = []
    for line in p.read_text(errors="replace").splitlines()[-200:]:
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            if r.get("event") == "update":
                rows.append(r)
        except Exception:
            pass
    return (rows[-1] if rows else None), rows


def latest_snapshot(run_name: str) -> tuple[str, int] | None:
    snap_dir = ROOT / "checkpoints" / run_name / "snapshots"
    if snap_dir.is_dir():
        snaps = sorted(snap_dir.glob("update_*.pt"))
        if snaps:
            p = snaps[-1]
            m = re.search(r"update_(\d+)\.pt$", p.name)
            return str(p.relative_to(ROOT)), int(m.group(1)) if m else 0
    last_p = ROOT / "checkpoints" / run_name / "last.pt"
    if last_p.exists():
        import torch
        u = int(torch.load(last_p, map_location="cpu").get("update", 0))
        return str(last_p.relative_to(ROOT)), u
    return None


class ExamPart:
    def __init__(self, name: str, opp: str, side: str, argv: list[str], out_path: Path):
        self.name, self.opp, self.side = name, opp, side
        self.argv, self.out_path = argv, out_path
        self.log_path = LOGS_DIR / f"{name}.log"
        self.proc: subprocess.Popen | None = None
        self.tries = 0
        self.done = False
        self.t0 = 0.0

    def start(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.out_path.exists():
            self.out_path.unlink()
        self.tries += 1
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        self.proc = subprocess.Popen(
            self.argv, stdout=open(self.log_path, "w"), stderr=subprocess.STDOUT,
            cwd=ROOT, env=env, start_new_session=True,
        )
        self.t0 = time.time()

    def kill(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait(timeout=5)


def build_exam_parts(ckpt: str, tag: str, opps: tuple[str, ...], seeds: tuple[int, ...],
                     arena_seeds: tuple[int, ...], rounds: int = 100) -> list[ExamPart]:
    parts: list[ExamPart] = []
    base = [PY, "scripts/fast_react/eval_react.py", "--ckpt", ckpt,
            "--delay", f"{DELAY_S:g}", "--ex-interp", f"{EX_INTERP:g}"]
    for seed in seeds:
        for opp in opps:
            for side in ("T", "CT"):
                if opp == "steps":
                    for skin in (1, 2, 3, 4):
                        name = f"{tag}_steps_{side}_{seed}_o{skin}"
                        out_p = EXAMS_DIR / f"{name}.json"
                        argv = base + ["--opp", "steps", "--model-side", side, "--rounds", str(max(1, rounds // 4)),
                                       "--seed", str(seed + skin), "--enemy-skin", str(skin), "--out", str(out_p)]
                        parts.append(ExamPart(name, "steps", side, argv, out_p))
                else:
                    name = f"{tag}_{opp}_{side}_{seed}"
                    out_p = EXAMS_DIR / f"{name}.json"
                    argv = base + ["--opp", opp, "--model-side", side, "--rounds", str(rounds),
                                   "--seed", str(seed), "--out", str(out_p)]
                    parts.append(ExamPart(name, opp, side, argv, out_p))
    for sa in arena_seeds:
        for side in ("T", "CT"):
            name = f"{tag}_arena_{side}_{sa}"
            out_p = EXAMS_DIR / f"{name}.json"
            argv = base + ["--opp", "arena", "--model-side", side, "--rounds", "300",
                           "--seed", str(sa), "--out", str(out_p)]
            parts.append(ExamPart(name, "arena", side, argv, out_p))
    return parts


def run_exam(ckpt: str, tag: str, kind: str, size_label: str, update: int,
             opps: tuple[str, ...], seeds: tuple[int, ...], arena_seeds: tuple[int, ...],
             rounds: int = 100) -> dict:
    kill_orphan_engines()
    parts = build_exam_parts(ckpt, tag, opps, seeds, arena_seeds, rounds=rounds)
    last_launch = 0.0
    total = len(parts)
    log(f"Starting {size_label} ({tag}) on {ckpt} (u={update}): {total} parts @ {DELAY_MS} ms, ex_interp {EX_INTERP}")
    while not all(p.done for p in parts):
        running = [p for p in parts if p.proc is not None and not p.done]
        for p in running:
            rc = p.proc.poll()
            if rc is not None:
                if rc == 0 and p.out_path.exists():
                    p.done = True
                elif p.tries < 3:
                    log(f"Retrying failed exam part {p.name} (rc={rc}, try {p.tries})")
                    p.proc = None
                else:
                    raise RuntimeError(f"Exam part {p.name} failed 3 times (rc={rc})")
            elif time.time() - p.t0 > 3 * 3600:
                p.kill()
                p.proc = None
                if p.tries >= 3:
                    raise RuntimeError(f"Exam part {p.name} timed out 3 times")
        running = [p for p in parts if p.proc is not None and not p.done]
        todo = [p for p in parts if p.proc is None and not p.done]
        if todo and len(running) < MAX_ENGINES and time.time() - last_launch >= LAUNCH_GAP_S:
            todo[0].start()
            last_launch = time.time()
        done_n = sum(p.done for p in parts)
        write_status("exam", f"Exam running: {size_label} at {DELAY_MS} ms on update {update}, {done_n} of {total} parts done; training paused.")
        time.sleep(5)

    return aggregate_exam(parts, tag, kind, size_label, ckpt, update)


def _wmean(items: list[tuple[float | None, int]]) -> float | None:
    valid = [(v, w) for v, w in items if v is not None and w > 0]
    if not valid:
        return None
    tw = sum(w for _, w in valid)
    return round(sum(v * w for v, w in valid) / tw, 4)


def aggregate_exam(parts: list[ExamPart], tag: str, kind: str, size_label: str, ckpt: str, update: int) -> dict:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for p in parts:
        data = json.loads(p.out_path.read_text())
        grouped.setdefault((p.side, p.opp), []).append(data)

    out_parts = []
    by_side_opp: dict[tuple[str, str], dict] = {}
    for side in ("T", "CT"):
        for opp in ("peek0", "hold0", "steps", "bot0", "bot2", "bot3", "bot4", "peek2", "arena"):
            rows = grouped.get((side, opp))
            if not rows:
                continue
            r_tot = sum(r["rounds"] for r in rows)
            won = sum(r["won"] for r in rows)
            lost = sum(r["lost"] for r in rows)
            nc = sum(r["no_contact"] for r in rows)
            tc = sum(r["timeout_contact"] for r in rows)
            past = _wmean([(r.get("opening_past"), r["rounds"]) for r in rows])
            fs = _wmean([(r.get("first_shot_s"), r.get("n_shots", r["rounds"])) for r in rows])
            fs_on = _wmean([(r.get("first_shot_on_angle_s"), r.get("n_shots_on_angle", 1)) for r in rows])
            fs_mov = _wmean([(r.get("first_shot_moving_s"), r.get("n_shots_moving", 1)) for r in rows])
            fs_stop = _wmean([(r.get("first_shot_stopped_s"), r.get("n_shots_stopped", 1)) for r in rows])
            t_stop = _wmean([(r.get("t_to_stop_s"), r.get("n_stops", 1)) for r in rows])
            fhit = _wmean([(r.get("first_hit_s"), r.get("n_hits", 1)) for r in rows])
            rec = dict(
                side=side, opp=opp, opponent=OPP_LABEL.get(opp, opp), rounds=r_tot,
                won=won, lost=lost, no_contact=nc, timeout_contact=tc,
                win_rate=round(won / max(1, r_tot), 4), opening_past=past,
                first_shot_s=fs, first_shot_on_angle_s=fs_on,
                first_shot_moving_s=fs_mov, first_shot_stopped_s=fs_stop,
                t_to_stop_s=t_stop, first_hit_s=fhit,
            )
            out_parts.append(rec)
            by_side_opp[(side, opp)] = rec

    marks = []
    reg_passed = True
    for side in ("T", "CT"):
        duel_rows = [by_side_opp[(side, o)] for o in ("peek0", "hold0", "steps", "bot0") if (side, o) in by_side_opp]
        if duel_rows:
            past_max = max(r["opening_past"] or 0.0 for r in duel_rows)
            ok = past_max <= 0.10
            reg_passed &= ok
            marks.append(dict(name=f"{side} end: opening past own line", value=round(past_max, 4), pass_at=0.10, higher_is_better=False, passed=ok))
        for opp, label, thr in (("peek0", "wins vs peeker 0", 0.80), ("hold0", "wins vs holder", 0.80),
                                ("steps", "wins vs holder on the steps", 0.75), ("bot0", "wins vs roaming bot 0", 0.85)):
            r = by_side_opp.get((side, opp))
            if r is not None:
                ok = r["win_rate"] >= thr
                reg_passed &= ok
                marks.append(dict(name=f"{side} end: {label}", value=r["win_rate"], pass_at=thr, higher_is_better=True, passed=ok))
        ar = by_side_opp.get((side, "arena"))
        if ar is not None:
            thr = ARENA_MARK[side]
            ok = ar["win_rate"] >= thr
            reg_passed &= ok
            marks.append(dict(name=f"{side} end: aim arena kill rate", value=ar["win_rate"], pass_at=thr, higher_is_better=True, passed=ok))
        if duel_rows:
            nc_max = max(r["no_contact"] / max(1, r["rounds"]) for r in duel_rows)
            ok = nc_max <= 0.10
            reg_passed &= ok
            marks.append(dict(name=f"{side} end: no-contact rounds (worst opponent)", value=round(nc_max, 4), pass_at=0.10, higher_is_better=False, passed=ok))

    # Fast-reaction target marks (bot4 pooled win rate & bot4 pooled sight->shot median)
    b4 = [by_side_opp[(s, "bot4")] for s in ("T", "CT") if (s, "bot4") in by_side_opp]
    bot4_win = round(sum(r["won"] for r in b4) / max(1, sum(r["rounds"] for r in b4)), 4) if b4 else None
    bot4_shot = _wmean([(r["first_shot_s"], r["rounds"]) for r in b4]) if b4 else None
    bot4_shot_on = _wmean([(r["first_shot_on_angle_s"], r["rounds"]) for r in b4]) if b4 else None
    bot4_stop = _wmean([(r["t_to_stop_s"], r["rounds"]) for r in b4]) if b4 else None
    bot4_hit = _wmean([(r["first_hit_s"], r["rounds"]) for r in b4]) if b4 else None

    target_passed = reg_passed
    if bot4_win is not None:
        ok = bot4_win >= TARGET_BOT4_WIN
        target_passed &= ok
        marks.append(dict(name="Pooled: wins vs Expert YaPB (bot4)", value=bot4_win, pass_at=TARGET_BOT4_WIN, higher_is_better=True, passed=ok))
    if bot4_shot is not None:
        ok = bot4_shot <= TARGET_SHOT_S
        target_passed &= ok
        marks.append(dict(name="Pooled: bot4 sight -> shot median (s)", value=bot4_shot, pass_at=TARGET_SHOT_S, higher_is_better=False, passed=ok))

    # Composite ranking score (higher is better; strongly rewards fast shots + bot4 wins + passing regression marks)
    shortfall = sum(max(0.0, (m["pass_at"] - m["value"]) if m["higher_is_better"] else (m["value"] - m["pass_at"]))
                    for m in marks[:14])
    score = (bot4_win or 0.0) - 0.8 * (bot4_shot or 1.0) - 3.0 * shortfall

    row = dict(
        t=now_iso(), tag=tag, kind=kind, size=size_label, delay_ms=DELAY_MS, ex_interp=EX_INTERP,
        update=int(update), checkpoint=ckpt, trained_with_delay=True,
        passed=bool(target_passed), reg_passed=bool(reg_passed),
        bot4_win=bot4_win, bot4_shot_s=bot4_shot, bot4_shot_on_angle_s=bot4_shot_on,
        bot4_t_to_stop_s=bot4_stop, bot4_first_hit_s=bot4_hit,
        shortfall=round(shortfall, 4), score=round(score, 4),
        marks=marks, parts=out_parts,
    )
    append_atomic(D / "results.jsonl", json.dumps(row))
    log(f"Finished {tag} (u={update}): bot4={bot4_win} shot={bot4_shot}s (on-ang={bot4_shot_on}s, stop={bot4_stop}s, hit={bot4_hit}s) "
        f"reg_ok={reg_passed} target_ok={target_passed} shortfall={shortfall:.3f}")
    return row


class FastReactSupervisor:
    def __init__(self):
        D.mkdir(parents=True, exist_ok=True)
        EXAMS_DIR.mkdir(parents=True, exist_ok=True)
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        BEST_DIR.mkdir(parents=True, exist_ok=True)
        self.state = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else dict(
            phase="baseline",
            baseline_done=False,
            p1_start_u=29800,
            p1_last_exam_u=29800,
            p1_best_ckpt=START_CKPT,
            p1_best_score=-999.0,
            p2_start_u=None,
            p2_last_exam_u=None,
            best_ckpt=START_CKPT,
            best_update=29800,
            best_score=-999.0,
            done=False,
        )
        self.train_proc: subprocess.Popen | None = None
        self.ac_off_since: float | None = None
        self.stop_req = False
        signal.signal(signal.SIGINT, self._on_sig)
        signal.signal(signal.SIGTERM, self._on_sig)

    def _on_sig(self, signum, _frame):
        self.stop_req = True
        log(f"Signal {signum} received; stopping cleanly...")
        stop_proc(self.train_proc)
        sys.exit(0)

    def save(self) -> None:
        write_atomic(STATE_PATH, json.dumps(self.state, indent=2))

    def safety_ok(self) -> tuple[bool, str]:
        m = machine_stats()
        if m["free_gb"] < DISK_MIN_GB:
            return False, f"Disk free {m['free_gb']} GiB < {DISK_MIN_GB} GiB limit"
        if m["battery_pct"] is not None and m["battery_pct"] < BATTERY_MIN and not m["on_ac"]:
            return False, f"Battery {m['battery_pct']}% < {BATTERY_MIN}% and off AC"
        if not m["on_ac"]:
            if self.ac_off_since is None:
                self.ac_off_since = time.time()
            elif time.time() - self.ac_off_since > AC_OFF_MAX_S:
                return False, f"AC power disconnected for >{AC_OFF_MAX_S // 60} min"
        else:
            self.ac_off_since = None
        return True, ""

    def launch_train(self, run_name: str, resume_ckpt: str, extra_args: list[str]) -> subprocess.Popen:
        kill_orphan_engines()
        log_fp = open(LOGS_DIR / f"{run_name}.out", "a")
        argv = ["bash", "scripts/fast_react/train_cmd.sh", run_name, resume_ckpt, str(TRAIN_ENVS), *extra_args]
        log(f"Launching {run_name} from {resume_ckpt} ({' '.join(extra_args) or 'default Phase 1 args'})")
        return subprocess.Popen(argv, stdout=log_fp, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)

    def record_progress(self, run_name: str, row: dict, rows: list[dict]) -> float | None:
        uph = None
        if len(rows) >= 2:
            du = rows[-1]["update"] - rows[0]["update"]
            dt_s = max(1.0, (rows[-1]["steps"] - rows[0]["steps"]) / max(1.0, rows[-1].get("sps", 1.0)))
            if du > 0:
                uph = round(du / (dt_s / 3600.0), 1)
        win_160 = row.get("duel_win_160ms")
        arena_160 = row.get("arena_kill_160ms")
        prog = dict(
            t=now_iso(), run=run_name, stage_ms=DELAY_MS, update=row.get("update"), steps=row.get("steps"),
            train_win_rate=win_160, updates_per_hour=uph,
            expl_var=row.get("expl_var"), first_hit_s=row.get("duel_first_hit_s"),
            nav_coef=row.get("nav_coef"), teacher_coef=row.get("teacher_coef"),
            win_by_delay_ms={"160": win_160} if win_160 is not None else {},
            rounds_by_delay_ms={"160": row.get("duel_n_160ms")} if row.get("duel_n_160ms") is not None else {},
            arena_kill_by_delay_ms={"160": arena_160} if arena_160 is not None else {},
        )
        append_atomic(D / "progress.jsonl", json.dumps(prog))
        return uph

    def update_best(self, res: dict, prefix: str) -> None:
        ckpt = res["checkpoint"]
        u = int(res["update"])
        sc = float(res["score"])
        if prefix == "p1" and sc > float(self.state["p1_best_score"]):
            dst = BEST_DIR / f"p1_u{u}.pt"
            shutil.copy2(ROOT / ckpt, dst)
            self.state["p1_best_score"] = sc
            self.state["p1_best_ckpt"] = str(dst.relative_to(ROOT))
        if sc > float(self.state["best_score"]):
            dst = BEST_DIR / f"{prefix}_best_u{u}.pt"
            shutil.copy2(ROOT / ckpt, dst)
            self.state["best_score"] = sc
            self.state["best_ckpt"] = str(dst.relative_to(ROOT))
            self.state["best_update"] = u
            log(f"New overall best: {dst.name} (score={sc:.3f}, bot4={res['bot4_win']}, shot={res['bot4_shot_s']}s)")
        self.save()

    def run_phase(self, phase: str, run_name: str, resume_start: str, max_updates: int, extra_args: list[str]) -> None:
        start_key = f"{phase}_start_u"
        exam_key = f"{phase}_last_exam_u"
        if self.state.get(start_key) is None:
            import torch
            u0 = int(torch.load(ROOT / resume_start, map_location="cpu").get("update", 0))
            self.state[start_key] = u0
            self.state[exam_key] = u0
            self.save()

        u_start = int(self.state[start_key])
        target_u = u_start + max_updates
        last_prog_u = -1

        while not self.stop_req:
            ok, why = self.safety_ok()
            if not ok:
                stop_proc(self.train_proc)
                self.train_proc = None
                write_status("paused", f"Safety pause: {why}", run=run_name)
                log(f"Safety pause: {why}")
                time.sleep(120)
                continue

            if self.train_proc is None or self.train_proc.poll() is not None:
                last_pt = ROOT / "checkpoints" / run_name / "last.pt"
                res_ckpt = str(last_pt.relative_to(ROOT)) if last_pt.exists() else resume_start
                launch_args = list(extra_args)
                # Keep teacher/nav linear decay continuous across 400-update exam restarts (and skip full 15-upd warmup on resume)
                if last_pt.exists():
                    import torch
                    cur_u = int(torch.load(last_pt, map_location="cpu").get("update", u_start))
                    done_steps = max(0, cur_u - u_start) * TRAIN_ENVS * 128
                    if phase == "p1":
                        nav0, nav_min, tch0, tch_min, dec = 0.6, 0.05, 0.02, 0.002, 4e6
                    else:
                        nav0, nav_min, tch0, tch_min, dec = 0.25, 0.18, 0.015, 0.012, 2e6
                    frac = min(1.0, done_steps / dec)
                    nav_now = max(nav_min, nav0 - (nav0 - nav_min) * frac)
                    tch_now = max(tch_min, tch0 - (tch0 - tch_min) * frac)
                    rem_dec = max(1e5, dec - done_steps)
                    launch_args += [
                        "--resume-warmup", "2",
                        "--ent-attack-ramp", "0",
                        "--nav-coef", f"{nav_now:.5f}", "--nav-coef-min", f"{nav_min:g}", "--nav-decay-steps", f"{rem_dec:.0f}",
                        "--teacher-coef", f"{tch_now:.6f}", "--teacher-min", f"{tch_min:g}", "--teacher-decay-steps", f"{rem_dec:.0f}",
                    ]
                self.train_proc = self.launch_train(run_name, res_ckpt, launch_args)

            time.sleep(POLL_S)
            prune_snapshots(run_name)
            row, rows = read_latest_log(run_name)
            if row is None:
                write_status("training", f"{phase.upper()} booting ({run_name})...", run=run_name)
                continue

            u = int(row["update"])
            uph = self.record_progress(run_name, row, rows) if u != last_prog_u else None
            last_prog_u = u
            ev = row.get("expl_var")
            fh = row.get("duel_first_hit_s")
            fs = row.get("duel_first_shot_s")
            w160 = row.get("duel_win_160ms")
            msg = (f"{phase.upper()} ({run_name}): update {u}/{target_u}"
                   + (f", duel_win={w160*100:.1f}%" if w160 is not None else "")
                   + (f", expl_var={ev:.2f}" if ev is not None else "")
                   + (f", first_shot={fs:.2f}s" if fs is not None else "")
                   + (f", first_hit={fh:.2f}s" if fh is not None else ""))
            write_status("training", msg, run=run_name, update=u, updates_per_hour=uph)

            due_exam = (u - int(self.state[exam_key]) >= EXAM_EVERY_UPDATES) or (u >= target_u)
            if due_exam:
                stop_proc(self.train_proc)
                self.train_proc = None
                prune_snapshots(run_name)
                snap = latest_snapshot(run_name)
                if snap is not None:
                    ck_path, ck_u = snap
                    res = run_exam(
                        ck_path, f"Q_{run_name}_u{ck_u}", "gate", "quick (100 rounds/row)", ck_u,
                        opps=("peek0", "hold0", "steps", "bot0", "bot4", "peek2"),
                        seeds=(9100,), arena_seeds=(9001,), rounds=100,
                    )
                    self.state[exam_key] = u
                    self.update_best(res, phase)
                    # Early transition / completion checks
                    if phase == "p1" and res["reg_passed"] and (res["bot4_win"] or 0) >= P1_EARLY_BOT4 and (res["bot4_shot_s"] or 9) <= P1_EARLY_SHOT_S and (u - u_start) >= 1200:
                        log(f"Phase 1 cleared early gate at u={ck_u}; moving to Phase 2.")
                        break
                    if phase == "p2" and res["passed"] and (u - u_start) >= 800:
                        log(f"Phase 2 hit full target at u={ck_u}; moving to final 300-round exam.")
                        break
                if u >= target_u:
                    log(f"{phase.upper()} reached {max_updates} updates (u={u}).")
                    break

    def run(self) -> None:
        log("Fast-reaction 160 ms supervisor started.")
        if not self.state["baseline_done"]:
            write_status("baseline", "Running zero-training baseline exam at 160 ms + ex_interp 0.01...", run="baseline")
            res = run_exam(
                START_CKPT, "BASE_u29800_interp001", "baseline", "baseline (100 rounds/row, ex_interp 0.01)", 29800,
                opps=("peek0", "hold0", "steps", "bot0", "bot2", "bot3", "bot4", "peek2"),
                seeds=(9100,), arena_seeds=(9001,), rounds=100,
            )
            self.state["baseline_done"] = True
            self.state["phase"] = "p1"
            self.state["best_score"] = res["score"]
            self.state["p1_best_score"] = res["score"]
            self.save()

        if self.state["phase"] == "p1":
            self.run_phase("p1", "fast_react_p1", START_CKPT, P1_MAX_UPDATES, [])
            self.state["phase"] = "p2"
            self.save()

        if self.state["phase"] == "p2":
            p2_resume = self.state.get("p1_best_ckpt") or START_CKPT
            p2_args = [
                "--lr", "2e-5",
                "--resume-warmup", "10",
                "--ent-attack-mult", "-4", "--ent-attack-ramp", "50",
                "--first-shot-bonus", "0.45", "--first-shot-window", "0.80",
                "--first-shot-deg", "3.0", "--first-shot-speed", "100.0",
                "--first-hit-bonus", "0.40", "--first-hit-window", "2.0",
                "--acquire-bonus", "0.40", "--los-move-cost", "0.02",
                "--nav-coef", "0.25", "--nav-coef-min", "0.18", "--nav-decay-steps", "2e6",
                "--teacher-coef", "0.015", "--teacher-min", "0.012", "--teacher-decay-steps", "2e6",
                "--duel-roam-frac", "0.40", "--duel-hold-frac", "0.45",
            ]
            self.run_phase("p2", "fast_react_p2", p2_resume, P2_MAX_UPDATES, p2_args)
            self.state["phase"] = "final"
            self.save()

        if self.state["phase"] == "final" and not self.state["done"]:
            best_ck = self.state["best_ckpt"]
            best_u = int(self.state["best_update"])
            res = run_exam(
                best_ck, f"FINAL_u{best_u}", "final", "full (300 rounds/row, 3 seeds)", best_u,
                opps=("peek0", "hold0", "steps", "bot0", "bot2", "bot3", "bot4", "peek2"),
                seeds=(9100, 9200, 9300), arena_seeds=(9001, 4242, 777), rounds=100,
            )
            dst = BEST_DIR / f"fast_react_final_u{best_u}.pt"
            shutil.copy2(ROOT / best_ck, dst)
            self.state["done"] = True
            self.state["final_ckpt"] = str(dst.relative_to(ROOT))
            self.save()
            write_status("done", f"Done! Final exam u={best_u}: bot4={res['bot4_win']}, shot={res['bot4_shot_s']}s, passed={res['passed']}",
                         run="fast_react_final", update=best_u,
                         best={str(DELAY_MS): dict(checkpoint=str(dst.relative_to(ROOT)), update=best_u,
                                                   bot4_win=res["bot4_win"], bot4_shot_s=res["bot4_shot_s"])})
            log(f"ALL DONE. Final checkpoint saved to {dst}")


if __name__ == "__main__":
    try:
        FastReactSupervisor().run()
    except Exception:
        tb = traceback.format_exc()
        log(f"CRASH:\n```\n{tb}\n```")
        write_status("crashed", f"Supervisor crashed: {tb.splitlines()[-1]}")
        raise
