// Run with npm test and desktop Chrome installed. The engine, model and asset host stay local.
import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { chromium } from "playwright-core";
import { simulatePointerLock } from "./pointerLock.mjs";
import { createServer } from "vite";

let browser, vite, origin;
before(async () => {
  vite = await createServer({
    logLevel: "error",
    server: { host: "127.0.0.1", hmr: false, watch: null, port: 0 },
  });
  await vite.listen();
  origin = "http://127.0.0.1:" + vite.httpServer.address().port;
  browser = await chromium.launch({ channel: "chrome" });
});

after(async () => {
  await browser?.close();
  await vite?.close();
});

const modules = {
  "/src/bot/policyRunner.ts": "export class PolicyRunner { async load() { return { delay_ms: 240 }; } }",
  "/src/assets/assetLoader.ts": `
    export async function loadGameAssets(progress, signal) {
      window.signal = signal;
      if (window.mode === "delayAssets" && !window.finishLoad) await new Promise(r => window.finishLoad = r);
      if (window.mode === "error") throw Error("Failed to load");
      return {};
    }`,
  "/src/engine/arenaController.ts": `
    export class ArenaController {
      state = { phase: "idle", humanWins: 0, aiWins: 0, rounds: [], totalRounds: 15 };
      starts = 0;
      constructor(policy, canvas, frame, change, end) { this.change = change; this.end = end; }
      async startMatch() {
        this.starts++;
        this.waitingForRestart = this.starts > 1;
        this.state.phase = window.mode === "delayEngine" ? "loading" : "playing";
        this.change(this.state);
        if (this.state.phase === "loading") {
          await new Promise(r => window.finishBoot = r);
          this.state.phase = "playing";
          this.change(this.state);
        }
      }
      begin() { this.hasBegun = true; this.waitingForRestart = this.isPaused = false; }
      pause() { this.isPaused = true; }
      stop() { this.hasBegun = this.isPaused = false; }
      finish() { this.state.phase = "finished"; this.change(this.state); this.end(this.state); }
    }`,
};

async function play(t, mode) {
  const p = await browser.newPage();
  t.after(() => p.close());
  await p.addInitScript(simulatePointerLock);
  p.setDefaultTimeout(6000);
  await p.route("**/*", route => {
    const { pathname, origin: host } = new URL(route.request().url());
    if (host !== origin || pathname === "/api/matches" || pathname.startsWith("/s/")) return route.abort();
    if (pathname === "/bot.html") return route.fulfill({ body: "", contentType: "text/html" });
    if (modules[pathname]) return route.fulfill({ body: modules[pathname], contentType: "text/javascript" });
    return route.continue();
  });
  await p.addInitScript(mode => {
    window.mode = mode;
    if (mode === "unsupported") { delete Navigator.prototype.keyboard; return; }
    if (mode === "unknown") navigator.permissions.query = async () => { throw Error("Unknown permission"); };
    if (mode === "noFullscreen") Element.prototype.requestFullscreen = async () => { throw Error("Denied"); };
    const k = navigator.keyboard;
    const lock = k.lock.bind(k);
    k.lock = async codes => {
      if (mode === "delayLock" && !window.finishLock) await new Promise(r => window.finishLock = r);
      if (mode === "rejected") throw Error("Denied");
      await lock(codes);
      window.locked = codes;
    };
  }, mode);
  if (mode === "denied" || mode === "unknown") await p.context().grantPermissions([], { origin });
  await p.goto(origin);
  await p.click("#play-btn");
  return p;
}

const starts = p => p.evaluate(() => window.__arena.starts);

test("releasing the mouse pauses play until an explicit resume", async t => {
  const p = await play(t, "normal");
  await p.click("#click-overlay");
  await p.waitForFunction(() => window.__arena.hasBegun);
  await p.evaluate(() => document.exitPointerLock());
  await p.waitForFunction(() => window.__arena.isPaused);
  assert.ok(await p.isVisible("#click-overlay"));
  assert.equal(await p.textContent("#click-title"), "Click to play");
  await p.click("#click-overlay");
  await p.waitForFunction(() => !window.__arena.isPaused && document.pointerLockElement);
  assert.equal(await starts(p), 1);
});

test("switching windows or pressing Escape pauses without auto-resuming on focus", async t => {
  const p = await play(t, "normal");
  for (const reason of ["blur", "Escape"]) {
    await p.click("#click-overlay");
    await p.waitForFunction(() => window.__arena.hasBegun && !window.__arena.isPaused);
    const keyboard = await p.evaluate(reason => {
      let delivered = false;
      const listen = () => { delivered = true; };
      window.addEventListener("keydown", listen, true);
      const escape = new KeyboardEvent("keydown", { code: "Escape", bubbles: true, cancelable: true });
      if (reason === "blur") window.dispatchEvent(new Event("blur"));
      else document.querySelector("#canvas").dispatchEvent(escape);
      window.dispatchEvent(new Event("focus"));
      window.removeEventListener("keydown", listen, true);
      return [delivered, escape.defaultPrevented];
    }, reason);
    assert.deepEqual(keyboard, [false, false], "Escape stays with the browser and out of the paused engine");
    assert.deepEqual(await p.evaluate(() => [window.__arena.isPaused, !!document.pointerLockElement]), [true, false]);
    assert.ok(await p.isVisible("#click-overlay"));
    assert.equal(await p.textContent("#click-title"), "Click to play");
  }
  assert.equal(await starts(p), 1);
});

test("a denied mouse request keeps round one frozen until a successful retry", async t => {
  const p = await play(t, "normal");
  await p.waitForSelector("#click-overlay");
  await p.evaluate(() => {
    document.querySelector("#canvas").requestPointerLock = async () => { throw Error("Denied"); };
  });
  await p.click("#click-overlay");
  await p.waitForFunction(() => document.querySelector("#click-title").textContent.includes("retry"));
  assert.equal(await p.evaluate(() => !!window.__arena.hasBegun), false);
  assert.ok(await p.isVisible("#click-overlay"));
  await p.evaluate(() => { delete document.querySelector("#canvas").requestPointerLock; });
  await p.click("#click-overlay");
  await p.waitForFunction(() => window.__arena.hasBegun && document.pointerLockElement);
});

test("the engine can capture the canvas between mouse-down and click", async t => {
  const p = await play(t, "normal");
  await p.waitForSelector("#click-overlay");
  await p.evaluate(() => {
    const overlay = document.querySelector("#click-overlay");
    const canvas = document.querySelector("#canvas");
    canvas.requestPointerLock();
    overlay.click();
  });
  await p.waitForFunction(() => window.__arena.hasBegun && document.pointerLockElement);
  assert.equal(await p.isVisible("#click-overlay"), false);
});

test("Ctrl+W reaches the game and cancels the browser default only while protected", async t => {
  const p = await play(t, "normal");
  await p.waitForSelector("#click-overlay");
  assert.equal(await p.textContent(".click-sub"), "WASD move · mouse aim · Esc to release");
  // Dispatch inside the page so this check never invokes a native tab shortcut.
  const sendW = ctrlKey => p.evaluate(ctrlKey => {
    const canvas = document.querySelector("#canvas");
    let received = false;
    canvas.addEventListener("keydown", () => { received = true; }, { once: true });
    const event = new KeyboardEvent("keydown", {
      key: "w", code: "KeyW", ctrlKey, bubbles: true, cancelable: true,
    });
    canvas.dispatchEvent(event);
    return { received, prevented: event.defaultPrevented };
  }, ctrlKey);

  assert.deepEqual(await sendW(true), { received: true, prevented: true });
  assert.deepEqual(await sendW(false), { received: true, prevented: false });
  await p.evaluate(() => document.exitFullscreen());
  await p.waitForSelector("#continue-unlocked");
  assert.deepEqual(await sendW(true), { received: true, prevented: false });
  await p.click("#continue-unlocked");
  await p.waitForSelector("#click-overlay");
  assert.deepEqual(await sendW(true), { received: true, prevented: false });
});

test("wait for keyboard lock, release on exit, retry, finish, replay and leave", async t => {
  const p = await play(t, "delayLock");
  await p.waitForFunction(() => !!window.finishLock);
  assert.equal(await starts(p), 0);
  await p.evaluate(() => { window.finishLock(); });
  await p.waitForSelector("#click-overlay");
  assert.deepEqual(await p.evaluate(() => window.locked), ["KeyW", "KeyA", "KeyS", "KeyD", "KeyR"]);
  await p.evaluate(() => document.exitFullscreen());
  await p.waitForSelector("#keyboard-warning");
  assert.equal(await p.isVisible("#click-overlay"), false);
  await p.click("#retry-lock");
  await p.waitForSelector("#click-overlay");
  assert.equal(await starts(p), 1);
  await p.evaluate(() => window.__arena.finish());
  await p.waitForFunction(() => !document.fullscreenElement);
  await p.click("#again-btn");
  await p.waitForSelector("#click-overlay");
  assert.equal(await starts(p), 2);
  assert.match(await p.locator("#click-overlay").evaluate(el => getComputedStyle(el).backgroundImage), /backdrop/);
  await p.click("#click-overlay");
  await p.waitForFunction(() => window.__arena.hasBegun);
  await p.evaluate(() => document.exitPointerLock());
  await p.waitForSelector("#click-overlay");
  assert.doesNotMatch(await p.locator("#click-overlay").evaluate(el => getComputedStyle(el).backgroundImage), /backdrop/);
  await p.click("#leave-btn");
  await p.waitForFunction(() => !document.fullscreenElement);
  assert.ok(await p.isVisible("#lobby"));
});

for (const mode of ["denied", "unknown", "unsupported", "rejected", "noFullscreen"]) {
  test(mode + " requires explicit unprotected play and keeps the warning", async t => {
    const p = await play(t, mode);
    await p.waitForSelector("#continue-unlocked");
    assert.equal(await starts(p), 0);
    assert.equal(await p.isVisible("#retry-lock"), mode !== "unsupported");
    await p.click("#continue-unlocked");
    await p.waitForSelector("#click-overlay");
    assert.ok(await p.isVisible("#keyboard-warning"));
    assert.equal(await starts(p), 1);
  });
}

test("leaving aborts the download and ignores a late completion", async t => {
  const p = await play(t, "delayAssets");
  await p.waitForFunction(() => !!window.finishLoad);
  await p.click("#leave-btn");
  assert.ok(await p.evaluate(() => window.signal.aborted));
  await p.evaluate(() => window.finishLoad());
  assert.equal(await starts(p), 0);
  assert.ok(await p.isVisible("#lobby"));
});

test("permission loss during asset loading requires a fresh lock", async t => {
  const p = await play(t, "delayAssets");
  await p.waitForFunction(() => !!window.finishLoad);
  await p.context().grantPermissions([], { origin });
  await p.waitForSelector("#keyboard-warning");
  await p.evaluate(() => window.finishLoad());
  assert.equal(await starts(p), 0);
  await p.context().clearPermissions();
  await p.click("#retry-lock");
  await p.waitForSelector("#click-overlay");
  assert.equal(await starts(p), 1);
});

test("mouse capture during startup cannot hide the click prompt or start round one", async t => {
  const p = await play(t, "delayEngine");
  await p.waitForFunction(() => window.__arena.state.phase === "loading");
  await p.evaluate(async () => {
    await document.querySelector("#canvas").requestPointerLock();
  });
  await p.waitForFunction(() => !document.pointerLockElement);
  await p.evaluate(() => window.finishBoot());
  await p.waitForSelector("#click-overlay");
  assert.equal(await p.evaluate(() => !!window.__arena.hasBegun), false);
  await p.click("#click-overlay");
  await p.waitForFunction(() => window.__arena.hasBegun && document.pointerLockElement);
});

test("local results fit a short window without requesting Pages endpoints", async t => {
  const p = await play(t, "normal");
  await p.setViewportSize({ width: 1040, height: 640 });
  await p.waitForSelector("#click-overlay");
  const calls = [];
  p.on("request", r => {
    if (/^\/(s\/|api\/matches)/.test(new URL(r.url()).pathname)) calls.push(r.url());
  });
  await p.evaluate(() => {
    Object.assign(window.__arena.state, { rounds: Array(15).fill("A"), aiWins: 15 });
    window.__arena.finish();
  });
  await p.waitForFunction(() => !document.fullscreenElement);
  assert.equal(await p.textContent("#result-score"), "0 – 15");
  assert.equal(await p.isVisible("#share-preview"), false);
  assert.ok(await p.locator("#result-overlay .card").evaluate(card => card.scrollHeight <= card.clientHeight));
  assert.deepEqual(calls, []);
  await p.click("#lobby-btn");
  assert.ok(await p.isVisible("#lobby"));
});

test("leaving during engine boot resets the half-started engine", async t => {
  const p = await play(t, "delayEngine");
  await p.waitForFunction(() => window.__arena.state.phase === "loading");
  await Promise.all([p.waitForEvent("domcontentloaded"), p.click("#leave-btn")]);
  await p.waitForSelector("#play-btn:enabled");
  assert.equal(await starts(p), 0);
  assert.equal(await p.evaluate(() => !!document.fullscreenElement), false);
});

test("startup failure releases fullscreen", async t => {
  const p = await play(t, "error");
  await p.waitForSelector("#error-overlay");
  await p.waitForFunction(() => !document.fullscreenElement);
  assert.equal(await starts(p), 0);
});
