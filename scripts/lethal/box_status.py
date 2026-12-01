"""Compact status of a lethal training run as one JSON line (run on the machine that trains; read by the dashboard).

    python scripts/lethal/box_status.py [RUN]
"""
import glob
import json
import os
import subprocess
import sys
import time

run = sys.argv[1] if len(sys.argv) > 1 else "lethal_box1"
KEYS = ("update", "sps", "roll_s", "upd_s", "kill_rate", "kill_strafer", "strafer_kill_s", "kill_passive", "passive_kill_s",
        "duel_win", "duel_CT_win", "duel_first_hit_s", "duel_timeout", "vel_seen_err", "vel_seen_abs", "teacher_yaw_err",
        "arena_kill_s", "fire_frac")


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


out = dict(t=time.time(), run=run)
rows = []
p = f"checkpoints/{run}/log.jsonl"
if os.path.exists(p):
    out["log_mtime"] = os.path.getmtime(p)
    for line in open(p):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("event") == "update" and not r.get("warmup"):
            rows.append({k: r.get(k) for k in KEYS})
step = max(1, len(rows) // 240)
out["train"] = rows[::step] + (rows[-1:] if rows and (len(rows) - 1) % step else [])
out["last"] = rows[-1] if rows else None
exams = []
if os.path.exists("scratch/lethal/results.jsonl"):
    for line in open("scratch/lethal/results.jsonl"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        exams.append(dict(tag=r["tag"], t=r["t"], wall_s=r.get("wall_s"), summary=r["summary"],
                          rows={n: {k: v.get(k) for k in ("n", "win_rate", "t_kill_s", "t_first_hit_s", "t_first_shot_s",
                                                         "track_lag_deg", "no_contact", "opening_past")}
                                for n, v in r["rows"].items()}))
out["exams"] = exams
out["log"] = sh("grep '^## ' scratch/lethal/log.md | tail -40").splitlines()
out["trainer_up"] = bool(sh("pgrep -f '[t]rain.ppo' | head -1"))
out["exam_up"] = bool(sh("pgrep -f '[d]iag_engage' | head -1"))
out["supervisor_up"] = bool(sh("pgrep -f '[s]cripts/lethal/supervisor.py|[b]ox_run.sh' | head -1"))
out["engines"] = int(sh("pgrep -f '[x]ash3d -game' | wc -l") or 0)
out["gpu"] = sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits")
out["load"] = sh("cut -d' ' -f1 /proc/loadavg")
out["snapshots"] = sorted(os.path.basename(x) for x in glob.glob(f"checkpoints/{run}_exam/*.pt"))
print(json.dumps(out))
