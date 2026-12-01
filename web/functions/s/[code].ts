import { ImageResponse } from "@cloudflare/pages-plugin-vercel-og/api";

/**
 * Share links for a finished match.
 *
 *   /s/HHAHA...        the page a shared link opens: preview-card tags for Twitter and other sites, then on to the arena
 *   /s/HHAHA....png    the 1200x630 card image those tags point at
 *
 * The code is the match's 15 rounds in order (H = the player's, A = the AI's); ?n=NAME adds a name. Everything on the
 * card is drawn here from that code, so nothing is uploaded or stored. The link is not proof of a result: anyone can
 * type a code.
 */
interface Env {
  ASSETS: Fetcher;
}

const CODE = /^[HA]{15}$/;
const NAVY = "#141f35";
const PANEL = "rgba(8, 13, 25, 0.8)";
const GOLD = "#ecd583";
const STEEL = "#c9d8ee";
const CT = "#6aa9f7"; // the player (counter-terrorist blue)
const MUTED = "#7f8ea8";

const cleanName = (raw: string) => raw.replace(/[^A-Za-z0-9 _.\-]/g, "").replace(/\s+/g, " ").trim().slice(0, 16);
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

type Node = { type: string; props: { style?: Record<string, unknown>; children?: unknown } };
const el = (style: Record<string, unknown>, children?: unknown): Node => ({ type: "div", props: { style, children } });

async function asset(env: Env, base: string, path: string): Promise<ArrayBuffer | null> {
  try {
    const r = await env.ASSETS.fetch(new URL(path, base));
    return r.ok ? await r.arrayBuffer() : null;
  } catch {
    return null;
  }
}

function base64(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}

/** The card: the arena's floor plan, a dark panel on it, the result in thin gold capitals. */
async function card(env: Env, base: string, code: string, name: string): Promise<Response> {
  const h = code.split("H").length - 1;
  const a = code.length - h;
  const won = h > a;
  const who = name ? name.toUpperCase() : "";
  const headline = won ? `${who || "I"} BEAT THE AI AT COUNTER STRIKE!` : `THE AI BEAT ${who || "ME"} AT COUNTER STRIKE :(`;

  const [regular, medium, map] = await Promise.all([
    asset(env, base, "/fonts/rajdhani-500.woff"),
    asset(env, base, "/fonts/rajdhani-600.woff"),
    asset(env, base, "/backdrop_card.jpg"),
  ]);

  // every row has a fixed height and does not shrink: the layout engine otherwise squeezes rows into each other
  const row = (height: number, style: Record<string, unknown>, children?: unknown) =>
    el({ display: "flex", flexShrink: 0, height, alignItems: "center", justifyContent: "center", ...style }, children);

  const tree = el(
    { width: "100%", height: "100%", display: "flex", position: "relative", background: NAVY, color: STEEL, fontFamily: "Rajdhani" },
    [
      ...(map
        ? [
            {
              type: "img",
              props: {
                src: `data:image/jpeg;base64,${base64(map)}`,
                width: 1200,
                height: 630,
                style: { position: "absolute", left: 0, top: 0, width: 1200, height: 630, objectFit: "cover" },
              },
            },
          ]
        : []),
      el(
        {
          position: "absolute",
          left: 120,
          top: 80,
          width: 960,
          height: 470,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          background: PANEL,
          border: "1px solid rgba(201, 216, 238, 0.12)",
          borderRadius: 14,
          boxShadow: "0 40px 100px rgba(0, 0, 0, 0.55)",
        },
        [
          row(60, { fontSize: headline.length > 36 ? 30 : 38, fontWeight: 400, letterSpacing: headline.length > 36 ? 5 : 8, color: GOLD }, headline),
          row(170, { marginTop: 18, fontSize: 170, fontWeight: 500 }, [
            el({ display: "flex", color: CT }, String(h)),
            el({ display: "flex", width: 44, height: 6, margin: "0 40px", background: MUTED }),
            el({ display: "flex", color: GOLD }, String(a)),
          ]),
          row(
            12,
            { marginTop: 34 },
            code.split("").map((c, i) =>
              el({ display: "flex", width: 44, height: 12, marginLeft: i ? 10 : 0, background: c === "H" ? CT : GOLD })
            )
          ),
          row(34, { marginTop: 36, fontSize: 22, fontWeight: 400, letterSpacing: 7, color: STEEL }, `CAN YOU BEAT IT?   ${new URL(base).host.toUpperCase()}`),
        ]
      ),
    ]
  );

  const fonts = [
    ...(regular ? [{ name: "Rajdhani", data: regular, weight: 400 as const, style: "normal" as const }] : []),
    ...(medium ? [{ name: "Rajdhani", data: medium, weight: 500 as const, style: "normal" as const }] : []),
  ];
  const img = new ImageResponse(tree as any, { width: 1200, height: 630, ...(fonts.length ? { fonts } : {}) });
  const out = new Response(img.body, img);
  out.headers.set("Cache-Control", "public, max-age=31536000, immutable");
  return out;
}

function page(base: string, code: string, name: string): Response {
  const h = code.split("H").length - 1;
  const a = code.length - h;
  const won = h > a;
  const q = name ? `?n=${encodeURIComponent(name)}` : "";
  const origin = new URL(base).origin;
  const image = `${origin}/s/${code}.png${q}`;
  const self = `${origin}/s/${code}${q}`;
  const who = name || "I";
  const title = won ? `${who} beat the AI ${h}–${a} at Counter-Strike 1.6` : `The AI beat ${name || "me"} ${a}–${h} at Counter-Strike 1.6`;
  const desc = "A neural network that plays from the screen, 160 ms behind. 15 rounds. Can you beat it?";
  const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>${esc(title)}</title>
<meta name="description" content="${esc(desc)}">
<meta property="og:type" content="website">
<meta property="og:url" content="${esc(self)}">
<meta property="og:title" content="${esc(title)}">
<meta property="og:description" content="${esc(desc)}">
<meta property="og:image" content="${esc(image)}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="${esc(title)}">
<meta name="twitter:description" content="${esc(desc)}">
<meta name="twitter:image" content="${esc(image)}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>html,body{margin:0;height:100%;background:#141f35;color:#c9d8ee;font-family:Arial,sans-serif}a{color:#ecd583}main{height:100%;display:flex;align-items:center;justify-content:center}</style>
</head>
<body>
<main><a href="/">Play</a></main>
<script>location.replace("/");</script>
</body>
</html>`;
  return new Response(html, { headers: { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "public, max-age=3600" } });
}

export const onRequestGet: PagesFunction<Env> = async (context) => {
  const raw = String(context.params.code || "");
  const isImage = raw.endsWith(".png");
  const code = isImage ? raw.slice(0, -4) : raw;
  const url = new URL(context.request.url);
  if (!CODE.test(code)) return Response.redirect(`${url.origin}/`, 302);
  const name = cleanName(url.searchParams.get("n") || "");
  return isImage ? card(context.env, context.request.url, code, name) : page(context.request.url, code, name);
};
