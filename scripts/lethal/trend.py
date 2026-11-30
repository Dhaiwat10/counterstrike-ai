"""Training trend of the newest lethal run (every ~40th update) + all exam summaries so far."""
import glob
import json
import os
import sys

run = sys.argv[1] if len(sys.argv) > 1 else None
logs = sorted(glob.glob("checkpoints/lethal_*/log.jsonl"), key=os.path.getmtime)
if run:
    logs = [f"checkpoints/{run}/log.jsonl"]
if logs:
    rows = []
    for line in open(logs[-1]):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("event") == "update":
            rows.append(r)
    keys = ["update", "sps", "kill_rate", "arena_kill_s", "kill_strafer", "strafer_kill_s", "kill_passive", "passive_kill_s",
            "duel_win", "duel_CT_win", "duel_first_hit_s", "duel_timeout", "teacher", "teacher_yaw_err", "aux_now",
            "vel_err_moving", "vel_abs_moving", "vel_seen_err", "vel_seen_abs", "fire_frac"]
    print(logs[-1], len(rows), "logged updates")
    print(" ".join(k[:14] for k in keys))
    rows = rows[-int(sys.argv[2]):] if len(sys.argv) > 2 else rows
    step = max(1, len(rows) // 12)
    for r in rows[::step] + rows[-1:]:
        print(" ".join((f"{r.get(k):.3g}" if isinstance(r.get(k), (int, float)) else "-") for k in keys))
if os.path.exists("scratch/lethal/results.jsonl"):
    print("exams:")
    for line in open("scratch/lethal/results.jsonl"):
        r = json.loads(line)
        s = r["summary"]
        print(f"  {r['tag']:22s} " + " ".join(f"{k}={v}" for k, v in s.items()))
