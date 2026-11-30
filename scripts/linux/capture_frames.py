#!/usr/bin/env python3
"""Render frames at fixed poses (map, origin, view angles) through the bridge, for pixel_parity.py.

Same script on both machines:

  Mac (reference; ONE engine, run it from a shadow game dir so nothing is written into game-dev/):
    scripts/linux/mac_shadow_game.sh /tmp/cs16-shadow            # once
    nice -n 19 .venv/bin/python scripts/linux/capture_frames.py --game-dir /tmp/cs16-shadow \\
        --map de_chateau --out parity/mac_de_chateau             # writes poses.json + pose_NN.png
  Linux box (same poses; the committed Mac set is scripts/linux/parity_ref/mac_de_chateau):
    python scripts/linux/capture_frames.py --poses parity/mac_de_chateau/poses.json --out parity/linux_de_chateau
  then:
    python scripts/linux/pixel_parity.py parity/mac_de_chateau parity/linux_de_chateau --out parity/diff_de_chateau

Use a map WITHOUT random-tiling textures (names starting with '-', e.g. aim_map's -0Sand..-3Sand): the renderer picks
their variant per surface from a table seeded with time(NULL) at every start (ref/common/ref_context.c), so two captures
of such a map differ by several MAD units even on the same machine. de_chateau, de_storm, de_torn and cs_havana have
neither random nor animated textures; the script warns when the map has random-tiling textures.

Without --poses the poses are generated: the player's spawn origin (read back from the server) looking in 8 yaw
directions at pitch 0 and -15 (16 frames), and saved to OUT/poses.json so another machine can replay them exactly.
Poses are applied with the engine's `cs2ai_place` command, as cs16env/env.py does. HUD, crosshair and the weapon
model are hidden by default (--hud keeps them) so the frames compare world rendering only; no bots are added.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from cs16env.bridge import DEFAULT_GAME_DIR, EngineBridge, EngineConfig, platform_layout  # noqa: E402
from cs16env.scenarios import _DM_BASE  # noqa: E402


def random_tiling_textures(bsp: Path) -> list[str]:
    """Names of the random-tiling ('-N...') textures in a GoldSrc v30 BSP ([] if unreadable)."""
    import struct
    try:
        f = bsp.read_bytes()
        off = struct.unpack_from("<i", f, 4 + 2 * 8)[0]  # lump 2 = textures
        n = struct.unpack_from("<i", f, off)[0]
        offs = struct.unpack_from(f"<{n}i", f, off + 4)
        names = [f[off + o:off + o + 16].split(b"\0")[0].decode("latin1") for o in offs if o >= 0]
    except (OSError, struct.error):
        return []
    return sorted(x for x in names if x.startswith("-"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="de_chateau", help="ignored with --poses (the file names the map)")
    ap.add_argument("--poses", default="", help="poses.json from an earlier capture (replay exactly these)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", default="640x480")
    ap.add_argument("--renderer", default="gl", choices=("gl", "soft"))
    ap.add_argument("--mode", default=None, help="headless mode (default: $CS16_HEADLESS); 'native' = a window")
    ap.add_argument("--game-dir", default=str(DEFAULT_GAME_DIR))
    ap.add_argument("--settle", type=int, default=30, help="ticks between placing and capturing")
    ap.add_argument("--hud", action="store_true", help="keep HUD, crosshair and weapon model")
    ap.add_argument("--cmd", action="append", default=[], help="extra console command before the map loads "
                    "(repeatable), e.g. --cmd 'gl_anisotropy 16'")
    a = ap.parse_args()
    w, h = (int(x) for x in a.res.lower().split("x"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    given = json.loads(Path(a.poses).read_text()) if a.poses else None
    mapname = given["map"] if given else a.map
    mode = None if a.mode is None else ("" if a.mode == "native" else a.mode)
    cfg = EngineConfig(game_dir=Path(a.game_dir), width=w, height=h, renderer=a.renderer, maxplayers=2, headless=mode)
    rnd = random_tiling_textures(Path(a.game_dir) / "cstrike" / "maps" / f"{mapname}.bsp")
    if rnd:
        print(f"warning: {mapname} has random-tiling textures ({', '.join(rnd[:6])}): frames will not repeat exactly "
              "between runs or machines; use e.g. de_chateau for parity", file=sys.stderr)
    t0 = time.time()
    b = EngineBridge(cfg, start_timeout=120.0)
    try:
        for c in [*_DM_BASE, "humans_join_team T", "yb_quota 0", "mp_weapons_allow_map_placed 0", *a.cmd]:
            b.command(c)
        b.command(f"map {mapname}")
        b.wait_until(lambda s: s.in_game and s.playernum >= 0, max_steps=200000)
        s = b.wait_until(lambda s: s.players[s.playernum].alive, max_steps=5000)
        me = s.playernum
        if not a.hud:
            b.command("hud_draw 0; crosshair 0; r_drawviewmodel 0; cl_showfps 0; net_graph 0")
        for _ in range(a.settle):
            s = b.step()
        if given:
            poses = given["poses"]
        else:
            o = [round(float(x), 1) for x in s.players[me].origin]
            poses = [dict(origin=o, pitch=p, yaw=float(y)) for p in (0.0, -15.0) for y in range(0, 360, 45)]
        from PIL import Image
        for i, p in enumerate(poses):
            x, y, z = p["origin"]
            b.command(f"cs2ai_place {me} {x:.1f} {y:.1f} {z:.1f} {p['pitch']:.2f} {p['yaw']:.2f} 100")
            for _ in range(a.settle):
                b.step()                                   # zero input: stand still, view stays where it was put
            b.step(capture=True)
            img = b.frame()
            if img is None:
                raise RuntimeError(f"pose {i}: no frame")
            Image.fromarray(img).save(out / f"pose_{i:02d}.png")
            p["view_after"] = [round(float(v), 2) for v in b.state.viewangles]
            p["origin_after"] = [round(float(v), 3) for v in b.state.players[me].origin]
        meta = dict(map=mapname, res=a.res, renderer=a.renderer, mode=cfg.headless, hud=a.hud, cmds=a.cmd,
                    platform=f"{platform.system()}-{platform_layout().arch}", poses=poses,
                    seconds=round(time.time() - t0, 1))
        (out / "poses.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(json.dumps(dict(ok=True, out=str(out), frames=len(poses), seconds=meta["seconds"])))
        return 0
    finally:
        b.close()


if __name__ == "__main__":
    sys.exit(main())
