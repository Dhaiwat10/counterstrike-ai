#!/usr/bin/env python3
"""Boot ONE engine through the bridge, load a map, save one rendered frame, time a short burst of steps.

    PYTHONPATH=$PWD python scripts/linux/smoke_frame.py [--mode egl|llvmpipe|soft|x11|native] [--map de_dust2]
                                                        [--res 640x480] [--out smoke.png] [--game-dir DIR]

--mode defaults to $CS16_HEADLESS (empty = native window, the macOS default). Prints one JSON line and exits 0 when a
non-blank frame came back, 1 otherwise. Set CS16_ENGINE_LOG_DIR=/some/dir to keep the engine's console output.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from cs16env.bridge import (DEFAULT_GAME_DIR, BridgeError, EngineBridge, EngineConfig,  # noqa: E402
                            check_game_dir, platform_layout)
from cs16env.scenarios import _DM_BASE  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default=None, help="headless mode (default: $CS16_HEADLESS); 'native' = a window")
    ap.add_argument("--map", default="de_dust2")
    ap.add_argument("--res", default="640x480")
    ap.add_argument("--out", default="smoke.png")
    ap.add_argument("--game-dir", default=str(DEFAULT_GAME_DIR))
    ap.add_argument("--steps", type=int, default=400, help="timed steps after the frame (capture every 4th, like the env)")
    ap.add_argument("--timeout", type=float, default=120.0, help="seconds to wait for the engine to connect")
    a = ap.parse_args()
    w, h = (int(x) for x in a.res.lower().split("x"))
    mode = None if a.mode is None else ("" if a.mode == "native" else a.mode)
    gd = Path(a.game_dir)
    missing = check_game_dir(gd)
    if missing:
        print(json.dumps(dict(ok=False, error="game dir incomplete", game_dir=str(gd), missing=missing)))
        return 1

    rec = dict(platform=f"{platform.system()}-{platform_layout().arch}", game_dir=str(gd), map=a.map, res=a.res,
               mode=os.environ.get("CS16_HEADLESS", "") if mode is None else mode)
    t0 = time.time()
    try:
        b = EngineBridge(EngineConfig(game_dir=gd, width=w, height=h, maxplayers=2, headless=mode),
                         start_timeout=a.timeout)
    except BridgeError as e:
        print(json.dumps(dict(rec, ok=False, error=str(e))))
        return 1
    try:
        rec["connect_s"] = round(time.time() - t0, 2)
        for c in [*_DM_BASE, "humans_join_team T", "yb_quota 0"]:
            b.command(c)
        b.command(f"map {a.map}")
        b.wait_until(lambda s: s.in_game and s.playernum >= 0, max_steps=200000)
        b.wait_until(lambda s: s.players[s.playernum].alive, max_steps=5000)
        rec["boot_s"] = round(time.time() - t0, 2)
        for _ in range(50):
            b.step()                                     # stand still (APPLY with zero input) and let it settle
        s = b.step(capture=True)
        img = b.frame()
        if img is None:
            print(json.dumps(dict(rec, ok=False, error="no frame (frame_valid=0)", in_game=s.in_game)))
            return 1
        from PIL import Image
        Image.fromarray(img).save(a.out)
        rec.update(frame=a.out, frame_shape=list(img.shape), frame_mean=round(float(img.mean()), 2),
                   frame_std=round(float(img.std()), 2))
        t1 = time.time()
        for i in range(a.steps):
            b.step(capture=(i % 4 == 3))
        dt = time.time() - t1
        rec.update(ticks_per_s=round(a.steps / dt, 1), agent_steps_per_s=round(a.steps / 4 / dt, 1),
                   game_speed_x=round(a.steps * 0.01 / dt, 1))
        rec["ok"] = bool(img.std() > 2.0)                # a black / single-colour frame means the renderer failed
        if not rec["ok"]:
            rec["error"] = "frame is blank"
        print(json.dumps(rec))
        return 0 if rec["ok"] else 1
    except BridgeError as e:
        print(json.dumps(dict(rec, ok=False, error=str(e))))
        return 1
    finally:
        b.close()


if __name__ == "__main__":
    sys.exit(main())
