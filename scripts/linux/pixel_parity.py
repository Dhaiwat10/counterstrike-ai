#!/usr/bin/env python3
"""Compare two folders of frames written by capture_frames.py (same poses, e.g. Mac vs Linux).

    python scripts/linux/pixel_parity.py REF_DIR TEST_DIR [--out DIFF_DIR] [--max-mad 4.0]

Per frame: mean absolute difference over all pixels and channels (0-255 scale), the share of pixels where any channel
differs by more than 16, and the view angles each side reported. With --out, writes REF | TEST | |diff| x4 side by
side per pose plus report.json. Exit code 1 if any frame's MAD exceeds --max-mad (a loose default: driver differences
in texture filtering and gamma land well below it; a missing texture, wrong gamma or a black frame land far above).
Needs numpy + Pillow only, so it runs on either machine.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("test")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-mad", type=float, default=4.0)
    a = ap.parse_args()
    ref, test = Path(a.ref), Path(a.test)
    meta_r = json.loads((ref / "poses.json").read_text()) if (ref / "poses.json").exists() else {}
    meta_t = json.loads((test / "poses.json").read_text()) if (test / "poses.json").exists() else {}
    names = sorted(p.name for p in ref.glob("pose_*.png"))
    if not names:
        print(f"no pose_*.png in {ref}")
        return 1
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    rows, worst = [], 0.0
    print(f"ref:  {ref}  ({meta_r.get('platform', '?')}, {meta_r.get('renderer', '?')}, mode={meta_r.get('mode')!r})")
    print(f"test: {test}  ({meta_t.get('platform', '?')}, {meta_t.get('renderer', '?')}, mode={meta_t.get('mode')!r})")
    print(f"{'frame':<12} {'MAD':>7} {'>16 %':>7}  view ref -> test")
    for i, n in enumerate(names):
        if not (test / n).exists():
            print(f"{n:<12} missing in test")
            rows.append(dict(frame=n, missing=True))
            worst = float("inf")
            continue
        A = np.asarray(Image.open(ref / n).convert("RGB"), dtype=np.int16)
        B = np.asarray(Image.open(test / n).convert("RGB"), dtype=np.int16)
        if A.shape != B.shape:
            print(f"{n:<12} size differs {A.shape} vs {B.shape}")
            rows.append(dict(frame=n, size_mismatch=[list(A.shape), list(B.shape)]))
            worst = float("inf")
            continue
        D = np.abs(A - B)
        mad = float(D.mean())
        big = float((D.max(axis=2) > 16).mean() * 100)
        pr, pt = meta_r.get("poses", []), meta_t.get("poses", [])
        vr = pr[i].get("view_after") if i < len(pr) else None
        vt = pt[i].get("view_after") if i < len(pt) else None
        print(f"{n:<12} {mad:7.2f} {big:7.2f}  {vr} -> {vt}")
        rows.append(dict(frame=n, mad=round(mad, 3), pct_gt16=round(big, 3), view_ref=vr, view_test=vt))
        worst = max(worst, mad)
        if out:
            diff = np.clip(D * 4, 0, 255).astype(np.uint8)
            Image.fromarray(np.concatenate([A.astype(np.uint8), B.astype(np.uint8), diff], axis=1)).save(out / n)
    mads = [r["mad"] for r in rows if "mad" in r]
    summary = dict(frames=len(names), compared=len(mads), mean_mad=round(float(np.mean(mads)), 3) if mads else None,
                   max_mad=round(worst, 3), pass_threshold=a.max_mad, ok=worst <= a.max_mad)
    print(json.dumps(summary))
    if out:
        (out / "report.json").write_text(json.dumps(dict(summary=summary, ref=str(ref), test=str(test), rows=rows,
                                                         ref_meta={k: v for k, v in meta_r.items() if k != "poses"},
                                                         test_meta={k: v for k, v in meta_t.items() if k != "poses"}),
                                                    indent=1) + "\n")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
