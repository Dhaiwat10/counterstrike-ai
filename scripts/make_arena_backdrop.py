"""The browser arena's backdrop: the classic Counter-Strike maps drawn as one night-blue tactical chart.

    .venv/bin/python scripts/make_arena_backdrop.py
      -> web/public/backdrop.webp        2880 x 1800, the page background
         web/public/backdrop_card.jpg    1200 x 630, behind the share card
         web/public/grain.png            256 x 256 film-grain tile

Every plan is drawn from the map's own BSP (GoldSrc, version 30) in game-dev/cstrike/maps: floors by height, wall
lines, crates, and from the entity list the spawn points (pale dots: CT, gold dots: T), bomb sites and hostage rescue
zones (gold hatching) and hostages (gold diamonds). Only outlines are drawn, no textures.

The sheet is deliberately untidy, like plans thrown on a table: every map has its own size and angle, they overlap,
and they sit at three depths (far ones large, dim and out of focus; near ones crisp). Each map is drawn on its own
tile (roofs and floors, wall and ledge lines, gold marks with a bloom, its name), then turned and laid on the lit
ground; last come a slight blur towards the top and bottom edges and a vignette.
"""
import math
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

MAPS = Path("game-dev/cstrike/maps")
OUT = Path("web/public")
W, H, S = 2880, 1800, 2  # output size and supersampling
GOLD, PALE, STEEL = (236, 213, 131), (226, 236, 252), (176, 198, 236)
SERIF = "/System/Library/Fonts/Supplemental/Georgia Italic.ttf"
# (map, centre x, centre y, longest side, angle in degrees, depth) in output pixels. Depth 0 is far, 2 is near.
SHEET = [("de_inferno", 2080, 480, 1950, -14, 0), ("de_nuke", 520, 1420, 1750, 18, 0), ("cs_office", 1330, 250, 1450, 9, 0),
         ("cs_italy", 1580, 1440, 800, -23, 1), ("de_aztec", 2440, 1520, 860, 12, 1), ("de_cbble", 1230, 170, 720, 27, 1),
         ("de_dust", 300, 230, 660, -31, 1), ("de_prodigy", 2660, 310, 580, 41, 1), ("cs_militia", 930, 1640, 620, -9, 1),
         ("de_dust2", 650, 810, 1120, -6, 2), ("de_train", 2340, 900, 780, 7, 2), ("cs_assault", 2700, 1400, 540, -17, 2)]
DEPTH = {0: dict(alpha=0.30, blur=5.0), 1: dict(alpha=0.62, blur=1.3), 2: dict(alpha=1.0, blur=0.0)}
# Dust2's callouts. Spawns and bomb sites are placed from the map's own entities; the rest by position on the plan
# (fractions of its width and height from the top left).
CALLOUTS = {"de_dust2": [(0.935, 0.455, "Long A"), (0.90, 0.735, "Pit"), (0.497, 0.60, "Mid"), (0.665, 0.475, "Catwalk"),
                         (0.205, 0.545, "Tunnels")]}
SKIP = ("sky", "aaatrigger", "clip", "origin", "null", "hint", "skip", "black")
px = lambda v: max(1, round(v * S))


def load(name):
    b = (MAPS / f"{name}.bsp").read_bytes()
    assert struct.unpack_from("<i", b, 0)[0] == 30, f"{name}: not a GoldSrc BSP"
    lump = lambda i: struct.unpack_from("<ii", b, 4 + 8 * i)

    def arr(i, dtype):
        ofs, n = lump(i)
        return np.frombuffer(b, dtype=dtype, count=n // np.dtype(dtype).itemsize, offset=ofs)

    planes = arr(1, np.dtype([("n", "<f4", 3), ("d", "<f4"), ("t", "<i4")]))
    verts = arr(3, np.dtype(("<f4", 3)))
    texinfo = arr(6, np.dtype([("v", "<f4", 8), ("miptex", "<u4"), ("flags", "<u4")]))
    faces = arr(7, np.dtype([("plane", "<u2"), ("side", "<u2"), ("first", "<i4"), ("n", "<u2"), ("tex", "<u2"),
                             ("styles", "u1", 4), ("light", "<i4")]))
    edges = arr(12, np.dtype(("<u2", 2)))
    surfedges = arr(13, "<i4")
    models = arr(14, np.dtype([("mins", "<f4", 3), ("maxs", "<f4", 3), ("origin", "<f4", 3), ("head", "<i4", 4),
                               ("vis", "<i4"), ("first", "<i4"), ("n", "<i4")]))
    tofs, _ = lump(2)
    names = []
    for k in range(struct.unpack_from("<i", b, tofs)[0]):
        o = struct.unpack_from("<i", b, tofs + 4 + 4 * k)[0]
        names.append(b[tofs + o:tofs + o + 16].split(b"\0")[0].decode("latin1").lower() if o >= 0 else "")
    eofs, elen = lump(0)
    ents = []
    for block in b[eofs:eofs + elen].decode("latin1").split("}"):
        kv = block.replace("{", "").split('"')
        e = {kv[i]: kv[i + 2] for i in range(1, len(kv) - 2, 4)}
        if e:
            ents.append(e)

    solid = [0]  # the world, plus brush entities that are part of the scenery
    for e in ents:
        if e.get("classname", "").startswith(("func_wall", "func_breakable", "func_door", "func_illusionary")) and e.get("model", "").startswith("*"):
            solid.append(int(e["model"][1:]))
    tops, walls = [], []
    for mi in solid:
        m = models[mi]
        for f in faces[m["first"]:m["first"] + m["n"]]:
            tex = names[texinfo[f["tex"]]["miptex"]]
            if tex.startswith(SKIP):
                continue
            nz = float(planes[f["plane"]]["n"][2]) * (-1 if f["side"] else 1)
            idx = [edges[se][0] if se >= 0 else edges[-se][1] for se in surfedges[f["first"]:f["first"] + f["n"]]]
            p = verts[idx]
            if nz > 0.7:
                tops.append((float(p[:, 2].mean()), tex, p[:, :2].copy()))
            elif abs(nz) < 0.3 and not tex.startswith(("!", "*")):
                d = p[:, :2] - p[0, :2]
                far = int(np.argmax((d ** 2).sum(1)))
                walls.append((p[0, :2].copy(), p[far, :2].copy(), float(p[:, 2].min()), float(p[:, 2].max())))
    return dict(name=name, tops=tops, walls=walls, ents=ents, models=models)


def origin(e):
    try:
        return np.array([float(v) for v in e["origin"].split()])
    except Exception:
        return None


def draw_map(m, box, canvas):
    """Draw one map into the box (x, y, w, h in supersampled pixels) of a canvas of that size. Returns (base layer,
    gold layer, name anchor, callouts as (x, y, text))."""
    ents = m["ents"]
    spawns = [(e["classname"], origin(e)) for e in ents if e.get("classname") in ("info_player_start", "info_player_deathmatch")]
    spawns = [(c, o) for c, o in spawns if o is not None]
    zs = [o[2] for _, o in spawns] or [t[0] for t in m["tops"]]
    lo, hi = min(zs) - 430, max(zs) + 330
    floors = sorted((t for t in m["tops"] if lo <= t[0] <= hi), key=lambda t: t[0])
    roofs = [t for t in m["tops"] if t[0] > hi]
    pts = np.concatenate([t[2] for t in floors] or [t[2] for t in m["tops"]])
    (x0, y0), (x1, y1) = np.percentile(pts, 0.5, axis=0), np.percentile(pts, 99.5, axis=0)
    bx, by, bw, bh = box
    k = min(bw / (x1 - x0), bh / (y1 - y0))
    ox, oy = bx + (bw - (x1 - x0) * k) / 2, by + (bh - (y1 - y0) * k) / 2
    T = lambda p: (ox + (p[0] - x0) * k, oy + (y1 - p[1]) * k)
    poly = lambda p: [T(v) for v in p]

    base = Image.new("RGBA", canvas, (0, 0, 0, 0))
    d = ImageDraw.Draw(base, "RGBA")
    for z, tex, p in roofs:
        d.polygon(poly(p), fill=(3, 6, 13, 66))
    for z, tex, p in floors:
        if tex.startswith(("!", "*")):
            d.polygon(poly(p), fill=(4, 8, 17, 215))  # water
        else:
            q = poly(p)
            d.polygon(q, fill=(*STEEL, int(18 + 58 * (z - lo) / (hi - lo))))
            d.line(q + q[:1], fill=(*STEEL, 26), width=px(0.5))  # the survey mesh, barely there
    # ledges: the outline of every floor level (edges used by one polygon of that level only)
    levels = defaultdict(lambda: defaultdict(int))
    for z, tex, p in floors:
        q = [tuple(np.round(T(v), 0)) for v in p]
        for u, v in zip(q, q[1:] + q[:1]):
            if u != v:
                levels[round(z / 8)][(min(u, v), max(u, v))] += 1
    for seen in levels.values():
        for (u, v), c in seen.items():
            if c == 1:
                d.line([u, v], fill=(*STEEL, 150), width=px(0.8))
    for a, b_, zlo, zhi in m["walls"]:
        if zhi - zlo >= 40 and zlo < hi and zhi > lo:
            d.line([T(a), T(b_)], fill=(*PALE, 190 if zhi - zlo >= 96 else 110), width=px(0.9))

    gold = Image.new("RGBA", canvas, (0, 0, 0, 0))
    g = ImageDraw.Draw(gold, "RGBA")
    for z, tex, p in floors:
        if "crate" in tex or "crt" in tex:
            q = poly(p)
            g.polygon(q, fill=(*GOLD, 46))
            g.line(q + q[:1], fill=(*GOLD, 170), width=px(0.7))
    for e in ents:
        c = e.get("classname", "")
        if c in ("func_bomb_target", "func_hostage_rescue", "func_escapezone", "func_vip_safetyzone") and e.get("model", "").startswith("*"):
            mm = m["models"][int(e["model"][1:])]
            (ax, ay), (bx2, by2) = T(mm["mins"][:2]), T(mm["maxs"][:2])
            l, r, t, b = min(ax, bx2), max(ax, bx2), min(ay, by2), max(ay, by2)
            step = px(6)
            for off in range(int(l - (b - t)), int(r), step):  # 45 degree hatching, clipped to the rectangle
                xa, xb = max(off, l), min(off + (b - t), r)
                if xb > xa:
                    g.line([(xa, b - (xa - off)), (xb, b - (xb - off))], fill=(*GOLD, 215), width=px(0.9))
            g.rectangle((l, t, r, b), outline=(*GOLD, 240), width=px(1.3))
        elif c == "info_bomb_target" and origin(e) is not None:
            x, y = T(origin(e))
            g.ellipse((x - px(11), y - px(11), x + px(11), y + px(11)), outline=(*GOLD, 240), width=px(1.3))
        elif c in ("hostage_entity", "monster_scientist") and origin(e) is not None:
            x, y = T(origin(e))
            r = px(4.2)
            g.polygon([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], outline=(*GOLD, 245), fill=(*GOLD, 90))
    for c, o in spawns:
        x, y = T(o)
        r = px(1.9)
        if c == "info_player_start":  # counter-terrorists
            d.ellipse((x - r, y - r, x + r, y + r), fill=(*PALE, 240))
        else:
            g.ellipse((x - r, y - r, x + r, y + r), fill=(*GOLD, 250))
    notes = [(ox + u * (x1 - x0) * k, oy + v * (y1 - y0) * k, text) for u, v, text in CALLOUTS.get(m["name"], [])]
    if m["name"] in CALLOUTS:
        for cls, text in (("info_player_start", "CT Spawn"), ("info_player_deathmatch", "T Spawn")):
            o = np.mean([T(o) for c, o in spawns if c == cls], axis=0)
            notes.append((o[0], o[1] + px(50), text))
        sites = sorted((m["models"][int(e["model"][1:])] for e in ents if e.get("classname") == "func_bomb_target"),
                       key=lambda mm: -mm["maxs"][0])  # on Dust2, A is the eastern site
        for mm, text in zip(sites, ("A", "B")):
            x, y = T((mm["mins"][:2] + mm["maxs"][:2]) / 2)
            notes.append((x, y - abs(T(mm["maxs"][:2])[1] - T(mm["mins"][:2])[1]) / 2 - px(22), text))
    return base, gold, (ox + (x1 - x0) * k / 2, oy + (y1 - y0) * k), notes


# ---- lit ground: one soft lamp up and left of centre, falling off to near black
yy, xx = np.mgrid[0:H * S, 0:W * S].astype(np.float32)
r = np.hypot((xx - 0.40 * W * S) / (W * S), (yy - 0.36 * H * S) / (W * S)) / 0.62
lit = np.clip(1 - r, 0, 1) ** 1.6
lo_c, hi_c = np.array([8, 12, 23], np.float32), np.array([36, 53, 92], np.float32)
img = Image.fromarray((lo_c + (hi_c - lo_c) * lit[..., None]).astype(np.uint8), "RGB").convert("RGBA")
del yy, xx, r, lit

# a faint survey grid under everything
grid = Image.new("RGBA", img.size, (0, 0, 0, 0))
gd = ImageDraw.Draw(grid)
for x in range(0, W * S, px(120)):
    gd.line([(x, 0), (x, H * S)], fill=(*STEEL, 13), width=px(0.6))
for y in range(0, H * S, px(120)):
    gd.line([(0, y), (W * S, y)], fill=(*STEEL, 13), width=px(0.6))
img = Image.alpha_composite(img, grid)

name_font = ImageFont.truetype(SERIF, px(26))
small, big = ImageFont.truetype(SERIF, px(15)), ImageFont.truetype(SERIF, px(26))
fade = lambda im, a: Image.merge("RGBA", (*im.split()[:3], im.getchannel("A").point(lambda v: int(v * a))))


def tile(name, side):
    """One map with its marks and name on a transparent tile whose map is `side` output pixels on its longest side."""
    m = load(name)
    pad = px(70)
    canvas = (side * S + 2 * pad, side * S + 2 * pad)
    base, gold, (ax, ay), notes = draw_map(m, (pad, pad, side * S, side * S), canvas)
    gd = ImageDraw.Draw(gold)
    l, t, r_, b = gd.textbbox((0, 0), name, font=name_font)
    gd.line([(ax - px(26), ay + px(8)), (ax + px(26), ay + px(8))], fill=(*GOLD, 120), width=px(0.7))
    gd.text((ax - (r_ - l) / 2, ay + px(16) - t), name, font=name_font, fill=(*GOLD, 225))
    for x, y, text in notes:
        f = big if len(text) == 1 else small
        l, t, r_, b = gd.textbbox((0, 0), text, font=f)
        gd.text((x - (r_ - l) / 2 - l, y - (b - t) / 2 - t), text, font=f, fill=(*GOLD, 235))
    out = Image.alpha_composite(fade(base.filter(ImageFilter.GaussianBlur(px(3))), 0.5), base)  # soft halo under the lines
    out = Image.alpha_composite(out, fade(gold.filter(ImageFilter.GaussianBlur(px(9))), 0.6))
    out = Image.alpha_composite(out, fade(gold.filter(ImageFilter.GaussianBlur(px(2.2))), 0.5))
    out = Image.alpha_composite(out, gold)
    print(f"  {name}: {len(m['tops'])} floor faces, {len(m['walls'])} wall faces")
    return out.crop(out.getbbox())


for name, cx, cy, side, angle, depth in sorted(SHEET, key=lambda r: r[5]):
    t = tile(name, side).rotate(angle, resample=Image.BICUBIC, expand=True)
    if DEPTH[depth]["blur"]:
        t = t.filter(ImageFilter.GaussianBlur(px(DEPTH[depth]["blur"])))
    t = fade(t, DEPTH[depth]["alpha"])
    x, y = int(cx * S - t.width / 2), int(cy * S - t.height / 2)
    src = (max(0, -x), max(0, -y), min(t.width, W * S - x), min(t.height, H * S - y))  # the part that lands on the sheet
    if src[2] > src[0] and src[3] > src[1]:
        img.alpha_composite(t, dest=(max(0, x), max(0, y)), source=src)

# ---- down to output size, then lens: soft focus towards the top and bottom edges, and a vignette
img = img.convert("RGB").resize((W, H), Image.LANCZOS)
soft = img.filter(ImageFilter.GaussianBlur(2.6))
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
edge = np.clip((np.abs(yy / H - 0.5) - 0.34) / 0.16, 0, 1) ** 1.5
img = Image.composite(soft, img, Image.fromarray((edge * 255).astype(np.uint8), "L"))
v = np.hypot((xx / W - 0.5) * 1.1, (yy / H - 0.5) * 1.2)
vig = np.clip((v - 0.36) / 0.42, 0, 1) ** 1.7 * 0.8
arr = np.asarray(img, np.float32) * (1 - vig[..., None]) + np.array([4, 6, 12], np.float32) * vig[..., None]
img = Image.fromarray(arr.astype(np.uint8), "RGB")

OUT.mkdir(parents=True, exist_ok=True)
img.save(OUT / "backdrop.webp", quality=84, method=6)
img.resize((1200, 750), Image.LANCZOS).crop((0, 60, 1200, 690)).save(OUT / "backdrop_card.jpg", quality=84, optimize=True)
rng = np.random.default_rng(7)
Image.fromarray(np.clip(rng.normal(128, 26, (256, 256)), 0, 255).astype(np.uint8), "L").save(OUT / "grain.png", optimize=True)
for f in ("backdrop.webp", "backdrop_card.jpg", "grain.png"):
    print(f"{OUT / f}: {(OUT / f).stat().st_size / 1024:.0f} KB")
