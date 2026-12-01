// Headless check of the arena against a deployed URL: a match ends without an engine error, the engines freeze, the
// mouse is free for the page, and "Play again" resumes the same engines. Scores are not posted (the request is stubbed).
//   cd web && node tests/match_end.mjs https://PREVIEW.cs16-ai-arena.pages.dev/ [seconds to stay frozen]
import { chromium } from "playwright-core";
const URL = process.argv[2];
const PAUSE_S = Number(process.argv[3] || 8);
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
const browser = await chromium.launch({ channel: "chrome", headless: true, args: ["--enable-unsafe-webgpu", "--ignore-gpu-blocklist", "--autoplay-policy=no-user-gesture-required", ...(process.env.CHROME_ARGS ? process.env.CHROME_ARGS.split("|") : [])] });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const dialogs = [];
page.on("dialog", async (d) => { dialogs.push(d.message().slice(0, 200)); await d.dismiss(); });
page.on("pageerror", (e) => log("pageerror:", String(e).slice(0, 200)));
const posts = [];
await page.route("**/api/matches", (r) => { posts.push(r.request().postData()); return r.fulfill({ status: 200, contentType: "application/json", body: '{"ok":true}' }); });
await page.goto(URL, { waitUntil: "domcontentloaded" });
await page.waitForFunction(() => !document.getElementById("play-btn").disabled, null, { timeout: 90000 });
log("lobby ready; backend:", await page.evaluate(() => window.__arena.policy?.backend ?? "?"));
await page.click("#play-btn");
await page.waitForFunction(() => window.__arena.state.phase === "playing", null, { timeout: 180000 });
log("match 1 up");
const frames = () => page.evaluate(async () => { const s = await window.__arena.queryState(); return s ? s.time : null; });
await page.evaluate(() => window.__arena.begin());
await page.waitForTimeout(3500);
log("server time while playing:", await frames());
await page.evaluate(async () => {
  const A = window.__arena;
  for (const w of ["T", "CT", "CT", "T", "CT", "CT", "T", "CT", "T", "CT", "CT", "T", "CT", "CT", "T"]) { if (A.state.rounds.length < 15) { A.recordRoundWin(w); await new Promise((r) => setTimeout(r, 100)); } }
});
await page.waitForFunction(() => window.__arena.state.phase === "finished", null, { timeout: 15000 });
await page.waitForTimeout(1500);
const end = await page.evaluate(() => ({ score: `${window.__arena.state.humanWins}-${window.__arena.state.aiWins}`, kept: !!window.__arena.hostXash && !!window.__arena.botXash, result: !document.getElementById("result-overlay").hidden }));
log("match 1 over:", JSON.stringify(end), "dialogs:", JSON.stringify(dialogs));
await page.waitForFunction(() => document.getElementById("share-preview").classList.contains("ready"), null, { timeout: 30000 });
log("score posts:", JSON.stringify(posts), "share card shown:", JSON.stringify(await page.evaluate(() => { const i = document.getElementById("share-preview"); return { src: i.getAttribute("src"), w: i.naturalWidth, h: i.naturalHeight }; })));
await page.screenshot({ path: process.env.SHOT || "/dev/null" }).catch(() => {});
const f1 = await frames(); await page.waitForTimeout(1200); const f2 = await frames();
log("server time while frozen:", f1, "->", f2, f1 === f2 ? "(frozen)" : "(STILL RUNNING)");
log(`staying frozen for ${PAUSE_S} s...`);
await page.waitForTimeout(PAUSE_S * 1000);
page.on("console", (m) => { const t = m.text(); if (/error|Error|UNCAUGHT|CMD_ERR/.test(t) && !/NET_QueuePacket|NET_SendPacketEx|OpenGL Error/.test(t)) log("console:", t.slice(0, 220)); });
const lock = () => page.evaluate(() => { const f = document.getElementById("bot-frame"); const pe = document.pointerLockElement, fe = f.contentDocument && f.contentDocument.pointerLockElement; return { parent: pe ? pe.id || pe.tagName : null, frame: fe ? fe.id || fe.tagName : null, active: document.activeElement && (document.activeElement.id || document.activeElement.tagName) }; });
log("pointer lock:", JSON.stringify(await lock()));
log("before click:", JSON.stringify(await page.evaluate(() => { const b = document.getElementById("again-btn"); const r = b.getBoundingClientRect(); const top = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2); return { rect: [r.left, r.top, r.width, r.height].map(Math.round), top: top && (top.id || top.className), gameHidden: document.getElementById("game").hidden }; })));
await page.evaluate(() => { window.__ev = []; for (const t of ["pointerdown", "mousedown", "mouseup", "click"]) document.addEventListener(t, (e) => window.__ev.push(t + ":" + (e.target.id || e.target.tagName) + (e.defaultPrevented ? ":prevented" : "")), true); document.getElementById("again-btn").addEventListener("click", () => window.__ev.push("btn-handler")); });
await page.click("#again-btn");
await page.waitForTimeout(300);
log("events seen:", JSON.stringify(await page.evaluate(() => window.__ev)));
log("0.3 s after click:", JSON.stringify(await page.evaluate(() => ({ phase: window.__arena.state.phase, loading: document.getElementById("loading-text").textContent, result: !document.getElementById("result-overlay").hidden }))));
await page.waitForTimeout(4000);
log("after Play again:", JSON.stringify(await page.evaluate(() => ({ phase: window.__arena.state.phase, loading: document.getElementById("loading-text").textContent, loadingHidden: document.getElementById("loading-overlay").hidden, err: document.getElementById("error-overlay").hidden ? null : document.getElementById("error-text").textContent, result: !document.getElementById("result-overlay").hidden }))));
await page.waitForFunction(() => window.__arena.state.phase === "playing", null, { timeout: 20000 });
await page.waitForTimeout(1500);
const t1 = await frames();
await page.waitForTimeout(1000);
const t2 = await frames();
const st = await page.evaluate(async () => { const s = await window.__arena.queryState(); return s ? s.players.map((p) => ({ team: p.team, alive: p.alive })) : null; });
log("match 2 up: server time", t1, "->", t2, "players:", JSON.stringify(st), "score:", await page.evaluate(() => `${window.__arena.state.humanWins}-${window.__arena.state.aiWins}`));
log("after Play again, before any click on the game:", JSON.stringify(await page.evaluate(() => ({ lock: document.pointerLockElement ? document.pointerLockElement.id : null, begun: window.__arena.begun, clickOverlayShown: !document.getElementById("click-overlay").hidden }))));
await page.evaluate(() => window.__arena.begin());
// a real round: the idle player walks forward out of cover so the AI can find and shoot them
let rounds = 0;
for (let i = 0; i < 60 && rounds < 2; i++) {
  await page.evaluate(() => { window.__arena.hostExec("+forward"); setTimeout(() => window.__arena.hostExec("-forward"), 900); });
  await page.waitForTimeout(2000);
  rounds = await page.evaluate(() => window.__arena.state.rounds.length);
}
log("real rounds decided after resume:", rounds, await page.evaluate(() => window.__arena.state.rounds.join("")), "AI ms/step:", await page.evaluate(() => window.__arena.state.botInferMs));
// the engine re-takes the mouse on its own in a headless browser, so the button is pressed from script here
await page.evaluate(() => { document.exitPointerLock(); document.getElementById("leave-btn").click(); });
await page.waitForTimeout(800);
log("left to lobby:", await page.evaluate(() => !document.getElementById("lobby").hidden), "dialogs total:", JSON.stringify(dialogs));
await browser.close();
