// Headless check of the arena against a deployed URL: a match ends without an engine error, the engines freeze, the
// mouse is free for the page, and "Play again" resumes the same engines. Scores are not posted (the request is stubbed).
//   cd web && node tests/match_end.mjs https://PREVIEW.cs16-ai-arena.pages.dev/ [seconds to stay frozen]
import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import { simulatePointerLock } from "./pointerLock.mjs";
const URL = process.argv[2];
const PAUSE_S = Number(process.argv[3] || 8);
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
const browser = await chromium.launch({ channel: "chrome", headless: true, args: ["--enable-unsafe-webgpu", "--ignore-gpu-blocklist", "--autoplay-policy=no-user-gesture-required", ...(process.env.CHROME_ARGS ? process.env.CHROME_ARGS.split("|") : [])] });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
await page.addInitScript(simulatePointerLock);
const dialogs = [];
page.on("dialog", async (d) => { dialogs.push(d.message().slice(0, 200)); await d.dismiss(); });
const pageErrors = [];
page.on("pageerror", (e) => pageErrors.push(e.message.slice(0, 200)));
const posts = [];
await page.route("**/api/matches", (r) => { posts.push(r.request().postData()); return r.fulfill({ status: 200, contentType: "application/json", body: '{"ok":true}' }); });
await page.goto(URL, { waitUntil: "domcontentloaded" });
await page.waitForFunction(() => !document.getElementById("play-btn").disabled, null, { timeout: 90000 });
log("lobby ready; backend:", await page.evaluate(() => window.__arena.policy?.backend ?? "?"));
await page.click("#play-btn");
await page.waitForFunction(() => window.__arena.state.phase === "playing", null, { timeout: 180000 });
log("match 1 up");
const frames = () => page.evaluate(async () => { const s = await window.__arena.queryState(); return s ? s.time : null; });
await page.click("#click-overlay");
await page.waitForFunction(() => window.__arena.hasBegun);
await page.waitForTimeout(1000);
await page.evaluate(() => document.exitPointerLock());
await page.waitForFunction(() => window.__arena.isPaused && !document.getElementById("click-overlay").hidden);
// Let an inference already in flight settle before comparing both engines.
await page.waitForTimeout(300);
const snapshot = () => page.evaluate(async () => {
  const arena = window.__arena;
  return { time: (await arena.queryState())?.time, steps: arena.botStats.steps, rounds: arena.state.rounds.length };
});
const frozen = await snapshot();
await page.waitForTimeout(1300);
const later = await snapshot();
if (frozen.time == null || JSON.stringify(frozen) !== JSON.stringify(later)) throw Error("Round advanced without mouse capture");
log("paused on capture loss", frozen);
await page.click("#click-overlay");
await page.waitForFunction(() => !window.__arena.isPaused);
await page.waitForTimeout(1100);
if (!((await frames()) > frozen.time)) throw Error("Round stayed frozen after recapture");
log("server time while playing:", await frames());
await page.evaluate(async () => {
  const A = window.__arena;
  for (const w of ["T", "CT", "CT", "T", "CT", "CT", "T", "CT", "T", "CT", "CT", "T", "CT", "CT", "T"]) { if (A.state.rounds.length < 15) { A.recordRoundWin(w); await new Promise((r) => setTimeout(r, 100)); } }
});
await page.waitForFunction(() => window.__arena.state.phase === "finished", null, { timeout: 15000 });
await page.waitForTimeout(1500);
const end = await page.evaluate(() => ({ score: `${window.__arena.state.humanWins}-${window.__arena.state.aiWins}`, kept: !!window.__arena.hostXash && !!window.__arena.botXash, result: !document.getElementById("result-overlay").hidden }));
log("match 1 over:", JSON.stringify(end), "dialogs:", JSON.stringify(dialogs));
assert.ok(end.kept && end.result, "Match must show the result and keep both engines for replay");
// Vite doesn't run the Pages Functions that render score cards.
if (await page.getAttribute("#share-preview", "src")) {
  await page.waitForFunction(() => document.getElementById("share-preview").classList.contains("ready"), null, { timeout: 30000 });
}
log("score posts:", JSON.stringify(posts), "share card shown:", JSON.stringify(await page.evaluate(() => { const i = document.getElementById("share-preview"); return { src: i.getAttribute("src"), w: i.naturalWidth, h: i.naturalHeight }; })));
if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT });
const f1 = await frames(); await page.waitForTimeout(1200); const f2 = await frames();
log("server time while frozen:", f1, "->", f2, f1 === f2 ? "(frozen)" : "(STILL RUNNING)");
assert.ok(f1 != null && f1 === f2, "The game clock must freeze at the result");
log(`staying frozen for ${PAUSE_S} s...`);
await page.waitForTimeout(PAUSE_S * 1000);
page.on("console", (m) => { const t = m.text(); if (/error|Error|UNCAUGHT|CMD_ERR/.test(t) && !/NET_QueuePacket|NET_SendPacketEx|OpenGL Error/.test(t)) log("console:", t.slice(0, 220)); });
const lock = () => page.evaluate(() => { const f = document.getElementById("bot-frame"); const pe = document.pointerLockElement, fe = f.contentDocument && f.contentDocument.pointerLockElement; return { parent: pe ? pe.id || pe.tagName : null, frame: fe ? fe.id || fe.tagName : null, active: document.activeElement && (document.activeElement.id || document.activeElement.tagName) }; });
const capture = await lock();
assert.ok(!capture.parent && !capture.frame, "Result overlay must release mouse capture");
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
if (t1 == null || t1 !== t2 || await page.evaluate(() => window.__arena.hasBegun)) throw Error("Replay started before clicking in");
assert.equal(await page.evaluate(() => window.__arena.state.rounds.length), 0, "Replay must clear the previous score");
await page.click("#click-overlay");
await page.waitForFunction(() => window.__arena.hasBegun);
// a real round: the idle player walks forward out of cover so the AI can find and shoot them
let rounds = 0;
for (let i = 0; i < 60 && rounds < 2; i++) {
  await page.evaluate(() => { window.__arena.hostExec("+forward"); setTimeout(() => window.__arena.hostExec("-forward"), 900); });
  await page.waitForTimeout(2000);
  rounds = await page.evaluate(() => window.__arena.state.rounds.length);
}
log("real rounds decided after resume:", rounds, await page.evaluate(() => window.__arena.state.rounds.join("")), "AI ms/step:", await page.evaluate(() => window.__arena.state.botInferMs));
await page.evaluate(() => document.exitPointerLock());
await page.click("#leave-btn");
await page.waitForSelector("#lobby", { state: "visible", timeout: 5000 });
assert.equal(await page.isVisible("#game"), false, "Leave must hide the game");
assert.ok(rounds >= 2, "Replay must decide two real rounds within the test window");
assert.deepEqual(dialogs, [], "Unexpected browser dialogs");
assert.deepEqual(pageErrors, [], "Uncaught browser errors");
log("Replay and return to lobby passed");
await browser.close();
