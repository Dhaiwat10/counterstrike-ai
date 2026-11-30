"""Pack a lean, ready-to-play aim_map asset bundle (valve/ + cstrike/) from game-dev/ for browser WASM.

Excludes demos, unrelated maps, unused WADs, native .dylib/.so binaries, and YaPB files so the
browser downloads only what is needed to render and play 1v1 aim_map identically to training.

Usage:
    PYTHONPATH=$PWD .venv/bin/python scripts/pack_web_assets.py --out /tmp/aim_map_assets.zip
"""
from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

NEEDED_VALVE_WADS = {"halflife.wad", "liquids.wad", "xeno.wad", "decals.wad", "cached.wad", "fonts.wad", "gfx.wad"}
NEEDED_CSTRIKE_WADS = {"cstrike.wad", "cs_dust.wad", "de_aztec.wad", "decals.wad", "cached.wad"}
SKIP_EXTS = {".dylib", ".so", ".dll", ".exe", ".dem", ".bsp", ".log", ".bak"}
CSTRIKE_KEEP_DIRS = {"events", "gfx", "models", "resource", "sound", "sprites", "classes"}
VALVE_KEEP_DIRS = {"events", "gfx", "models", "resource", "sound", "sprites"}


def should_include(rel_parts: tuple[str, ...], fname: str) -> bool:
    low = fname.lower()
    ext = Path(low).suffix
    root = rel_parts[0]
    sub = rel_parts[1] if len(rel_parts) > 1 else ""

    if ext in SKIP_EXTS:
        if root == "cstrike" and sub == "maps" and low == "aim_map.bsp":
            return True
        return False
    if low.startswith(".") or low == "thumbs.db":
        return False

    if len(rel_parts) == 1:
        # Top-level files inside valve/ or cstrike/
        if ext == ".wad":
            return low in (NEEDED_VALVE_WADS if root == "valve" else NEEDED_CSTRIKE_WADS)
        if low in {"liblist.gam", "delta.lst", "titles.txt", "extras.pk3", "autobuy.txt", "game.ico", "cstrike.ico", "server.cfg", "listenserver.cfg", "config.cfg", "default.cfg"}:
            return True
        return ext in {".txt", ".lst", ".cfg", ".pk3", ".sc"}

    if root == "cstrike":
        if sub == "maps":
            return low in {"aim_map.bsp", "aim_map.txt", "aim_map.res"}
        if sub == "overviews":
            return False
        if sub in {"addons", "cl_dlls", "dlls", "demos_pro", "save", "screenshots"}:
            return False
        if sub in CSTRIKE_KEEP_DIRS:
            # Skip huge ambience/radio/hostage/map-specific sound folders not used on aim_map
            if sub == "sound" and len(rel_parts) > 2 and rel_parts[2].lower() in {"ambience", "hostage", "radio", "vox", "misc"}:
                return False
            return True
        return False

    if root == "valve":
        if sub in {"maps", "dlls", "cl_dlls", "save", "media", "logos", "overviews"}:
            return False
        if sub == "sound":
            # Only keep essential player/common/weapons/items sounds from valve
            return len(rel_parts) > 2 and rel_parts[2].lower() in {"player", "common", "weapons", "items", "fvox", "debris"}
        if sub == "models":
            # Skip Half-Life singleplayer NPC/monster models; keep player/w_/v_/shell/gibs
            return len(rel_parts) == 2 and any(low.startswith(p) for p in ("player", "w_", "v_", "p_", "shell", "rshell", "pshell", "hgibs", "woodgibs", "glassgibs", "concretegibs"))
        return sub in VALVE_KEEP_DIRS

    return False


def pack(game_dir: Path, out_zip: Path) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    n_files = 0
    raw_bytes = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for base in ("valve", "cstrike"):
            bdir = game_dir / base
            if not bdir.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(bdir):
                dirnames.sort()
                filenames.sort()
                dp = Path(dirpath)
                rel_dir = dp.relative_to(game_dir)
                parts = rel_dir.parts
                for fn in filenames:
                    if not should_include(parts, fn):
                        continue
                    fp = dp / fn
                    arc = str(rel_dir / fn)
                    # Override cstrike/liblist.gam so WASM uses cs.wasm (not yapb.dylib)
                    if arc == "cstrike/liblist.gam":
                        txt = fp.read_text(errors="replace")
                        lines = [l for l in txt.splitlines() if not l.strip().lower().startswith("gamedll_")]
                        lines.append('gamedll_linux "dlls/cs.so"')
                        zf.writestr(arc, "\n".join(lines) + "\n")
                    else:
                        zf.write(fp, arc)
                    n_files += 1
                    raw_bytes += fp.stat().st_size
    zsize = out_zip.stat().st_size
    print(f"Packed {n_files} files ({raw_bytes/(1024*1024):.1f} MiB raw -> {zsize/(1024*1024):.1f} MiB zip) into {out_zip}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir", default="game-dev")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pack(Path(a.game_dir), Path(a.out))


if __name__ == "__main__":
    main()
