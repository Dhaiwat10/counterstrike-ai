import "@fontsource/rajdhani/latin-400.css";
import "@fontsource/rajdhani/latin-500.css";
import "@fontsource/rajdhani/latin-600.css";
import "./style.css";
import "./controls.css";
import { loadGameAssets } from "./assets/assetLoader";
import { PolicyRunner } from "./bot/policyRunner";
import { ArenaController, type MatchState } from "./engine/arenaController";

const TOTAL_ROUNDS = 15;

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const lobby = $("lobby");
const game = $("game");
const sharePreview = $<HTMLImageElement>("share-preview");
const playBtn = $<HTMLButtonElement>("play-btn");
const lobbyStatus = $("lobby-status");

const hudHumanScore = $("hud-human-score");
const hudAiScore = $("hud-ai-score");
const pips = $("pips");
const leaveBtn = $<HTMLButtonElement>("leave-btn");
const keyboardWarning = $("keyboard-warning");
const retryLock = $<HTMLButtonElement>("retry-lock");
const hostCanvas = $<HTMLCanvasElement>("canvas");
const botFrame = $<HTMLIFrameElement>("bot-frame");
const loadingOverlay = $("loading-overlay");
const loadingText = $("loading-text");
const progressFill = $("progress-fill");
const clickOverlay = $<HTMLButtonElement>("click-overlay");
const clickTitle = $("click-title");
const resultOverlay = $("result-overlay");
const resultTitle = $("result-title");
const resultScore = $("result-score");
const resultPips = $("result-pips");
const againBtn = $<HTMLButtonElement>("again-btn");
const lobbyBtn = $<HTMLButtonElement>("lobby-btn");
const shareBtn = $<HTMLButtonElement>("share-btn");
const errorOverlay = $("error-overlay");
const errorText = $("error-text");
const errorBtn = $<HTMLButtonElement>("error-btn");

const policy = new PolicyRunner();
let modelReady = false;
let lastResult: MatchState | null = null; // the finished match, until a new one starts

window.addEventListener("error", (ev) => {
  console.error("[UNCAUGHT_ERR]", ev.message, ev.error?.stack ?? "");
});

// ---------- lobby ----------

function showLobby() {
  game.hidden = true;
  lobby.hidden = false;
  document.title = "Can you beat an AI model 1v1 at Counter Strike?";
}

function updatePlayButton() {
  playBtn.disabled = !modelReady;
  playBtn.textContent = modelReady ? "Play" : "Loading";
}

// ---------- fullscreen controls ----------

// Lock the physical keys so Chrome delivers their Ctrl combinations to the engine.
// Esc stays available to the browser.
const gameKeys = ["KeyW", "KeyA", "KeyS", "KeyD", "KeyR"];
const keyboard = (navigator as Navigator & {
  keyboard?: { lock(keys: string[]): Promise<void>; unlock(): void };
}).keyboard;
const continueUnlocked = $<HTMLButtonElement>("continue-unlocked");
type MatchSession = { controller: AbortController; started: boolean };
let match: MatchSession | null = null;
let mouseRequest: MatchSession | null = null;
let lockRequest = 0;
let lockPermission: PermissionStatus | undefined;
let controls: "pending" | "blocked" | "locked" | "unprotected" = "blocked";

function canPlay() {
  return !!match && (controls === "locked" || controls === "unprotected");
}

function setControls(state: typeof controls) {
  controls = state;
  keyboardWarning.hidden = state === "locked" || state === "pending";
  continueUnlocked.hidden = state !== "blocked";
  if (!match) return;
  if (!canPlay()) {
    mouseRequest = null;
    pausePlay();
    document.exitPointerLock?.();
    if (!match.started) {
      loadingText.textContent = state === "pending" ? "Requesting keyboard access…" : "Choose a keyboard option above";
    }
  } else if (!match.started) {
    match.started = true;
    void loadMatch(match);
  }
  updateClickOverlay();
}

function unlockControls() {
  ++lockRequest;
  if (lockPermission) lockPermission.onchange = null;
  lockPermission = undefined;
  keyboard?.unlock?.();
}

async function lockControls() {
  if (!match) return;
  unlockControls();
  const request = lockRequest;
  if (!keyboard?.lock || !document.fullscreenEnabled) {
    retryLock.hidden = true;
    setControls("blocked");
    return;
  }
  retryLock.hidden = false;
  setControls("pending");
  try {
    // Fullscreen must start directly from the user's click.
    if (document.fullscreenElement !== game) await game.requestFullscreen();
    if (request !== lockRequest || document.fullscreenElement !== game) return;
    await keyboard.lock(gameKeys);
    // Chromium can resolve lock() even when permission was denied.
    const permission = await navigator.permissions.query({ name: "keyboard-lock" as PermissionName });
    if (request !== lockRequest) return;
    lockPermission = permission;
    const check = () => {
      if (request !== lockRequest) return;
      if (permission.state === "granted" && document.fullscreenElement === game) {
        setControls("locked");
      } else {
        if (permission.state === "denied" || controls === "locked") unlockControls();
        setControls("blocked");
      }
    };
    permission.onchange = check;
    check();
  } catch {
    if (request !== lockRequest) return;
    unlockControls();
    setControls("blocked");
  }
}

function exitGameFullscreen() {
  if (document.fullscreenElement === game) document.exitFullscreen().catch(() => {});
}

function releaseControls() {
  mouseRequest = null;
  match?.controller.abort();
  match = null;
  unlockControls();
  keyboardWarning.hidden = true;
  document.exitPointerLock?.();
  exitGameFullscreen();
}

document.addEventListener("fullscreenchange", () => {
  // A fullscreen request can finish after Leave or a startup error.
  if (!match) return exitGameFullscreen();
  if (document.fullscreenElement !== game) {
    unlockControls();
    setControls("blocked");
  }
});
retryLock.addEventListener("click", lockControls);
continueUnlocked.addEventListener("click", () => {
  unlockControls();
  setControls("unprotected");
});
window.addEventListener("keydown", (event) => {
  if (event.code === "Escape" && arena.hasBegun) {
    // Don't queue Escape in the frozen engine. It would release the mouse
    // again on the first frame after resume. Keep the browser's default.
    event.stopImmediatePropagation();
    suspendInput();
    return;
  }
  if (canPlay() && controls === "locked" && event.ctrlKey && gameKeys.includes(event.code)) event.preventDefault();
}, true);

// ---------- match ----------

function renderPips(el: HTMLElement, s: MatchState) {
  el.replaceChildren();
  for (let i = 0; i < s.totalRounds; i++) {
    const p = document.createElement("span");
    const w = s.rounds[i];
    p.className = `pip${w === "H" ? " h" : w === "A" ? " a" : ""}`;
    el.append(p);
  }
}

function updateClickOverlay() {
  const playing = arena.state.phase === "playing";
  clickOverlay.classList.toggle("replay", playing && arena.waitingForRestart);
  clickOverlay.hidden = !playing || !canPlay() || (arena.hasBegun && !arena.isPaused && document.pointerLockElement === hostCanvas);
}

function suspendInput() {
  if (!match) return;
  mouseRequest = null;
  pausePlay();
  document.exitPointerLock?.();
}

function pausePlay() {
  if (!match || !arena.hasBegun) return;
  arena.pause();
  if (arena.isPaused) clickTitle.textContent = "Click to resume";
  updateClickOverlay();
}

function onState(s: MatchState) {
  hudHumanScore.textContent = String(s.humanWins);
  hudAiScore.textContent = String(s.aiWins);
  renderPips(pips, s);
  if (s.phase === "loading") loadingText.textContent = s.statusText;
  loadingOverlay.hidden = s.phase !== "loading";
  updateClickOverlay();
}

/** Where a finished match's share page lives: the 15 rounds in order (H = the player's, A = the AI's). */
const sharePath = (s: MatchState) => `/s/${s.rounds.join("")}`;

function onMatchEnd(s: MatchState) {
  releaseControls();
  const won = s.humanWins > s.aiWins;
  resultTitle.textContent = won ? "You win" : "AI wins";
  resultTitle.className = `result-title ${won ? "won" : "lost"}`;
  resultScore.textContent = `${s.humanWins} – ${s.aiWins}`;
  renderPips(resultPips, s);
  lastResult = s;
  // Local Vite has no Pages Functions. Keep the score and replay buttons usable
  // even if the deployed image service is slow or unavailable.
  sharePreview.hidden = true;
  sharePreview.classList.remove("ready");
  resultOverlay.hidden = false;
  againBtn.focus({ preventScroll: true });
  if (import.meta.env.DEV) return;
  sharePreview.onload = () => {
    sharePreview.hidden = false;
    sharePreview.classList.add("ready");
  };
  sharePreview.src = `${sharePath(s)}.png`;
  // every finished match is recorded, without a name
  fetch("/api/matches", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model_version: s.modelVersion,
      delay_ms: s.delayMs,
      human_side: s.humanSide,
      human_wins: s.humanWins,
      ai_wins: s.aiWins,
    }),
  }).catch(() => {});
}

const arena = new ArenaController(policy, hostCanvas, botFrame, onState, onMatchEnd);
(window as any).__arena = arena;

/** Opens the Twitter composer with a link to this match's share page. */
function shareScore() {
  const s = lastResult;
  if (!s) return;
  const won = s.humanWins > s.aiWins;
  const text = won
    ? `I beat an AI model ${s.humanWins}-${s.aiWins} at Counter Strike!`
    : `Lost to an AI model ${s.humanWins}-${s.aiWins} at Counter Strike :(`;
  const origin = import.meta.env.DEV ? "https://cs.dhaiwat.com" : location.origin;
  const url = `${origin}${sharePath(s)}`;
  window.open(`https://twitter.com/intent/tweet?text=${encodeURIComponent(text)}&url=${encodeURIComponent(url)}`, "_blank", "noopener");
}

function startMatch() {
  if (match) return;
  match = { controller: new AbortController(), started: false };
  clickTitle.textContent = "Click to play";
  lastResult = null;
  resultOverlay.hidden = true;
  errorOverlay.hidden = true;
  clickOverlay.hidden = true;
  lobby.hidden = true;
  game.hidden = false; // before the engine starts: it sizes its canvas from the stage on screen
  hudHumanScore.textContent = "0";
  hudAiScore.textContent = "0";
  loadingText.textContent = "Loading";
  progressFill.style.width = "0%";
  loadingOverlay.hidden = false;
  void lockControls();
}

async function loadMatch(session: MatchSession) {
  const { signal } = session.controller;
  try {
    const files = await loadGameAssets((msg, pct) => {
      if (signal.aborted) return;
      loadingText.textContent = msg;
      if (pct != null) progressFill.style.width = `${Math.round(pct * 0.8)}%`;
    }, signal);
    if (signal.aborted) return;
    if (!canPlay()) {
      session.started = false;
      setControls(controls);
      return;
    }
    progressFill.style.width = "85%";
    await arena.startMatch(files, TOTAL_ROUNDS);
    if (signal.aborted) return;
    progressFill.style.width = "100%";
    if (canPlay()) hostCanvas.focus();
  } catch (err) {
    if (signal.aborted) return;
    releaseControls();
    arena.stop();
    loadingOverlay.hidden = true;
    clickOverlay.hidden = true;
    errorText.textContent = `Could not start: ${err instanceof Error ? err.message : String(err)}`;
    errorOverlay.hidden = false;
  }
}

function mouseDenied() {
  if (!mouseRequest) return;
  mouseRequest = null;
  clickTitle.textContent = "Allow mouse access and click to retry";
}

async function grabMouse() {
  if (!canPlay() || arena.state.phase !== "playing" || mouseRequest) return;
  // Xash can acquire the mouse on mousedown, before the overlay's click arrives.
  if (document.pointerLockElement === hostCanvas) {
    if (!arena.hasBegun || arena.isPaused) {
      clickTitle.textContent = "Click to play";
      arena.begin();
      updateClickOverlay();
    }
    return;
  }
  const session = match;
  mouseRequest = session;
  hostCanvas.focus();
  try {
    // Both legacy and promise-based browsers signal success via pointerlockchange.
    await hostCanvas.requestPointerLock();
  } catch {
    if (mouseRequest === session) mouseDenied();
  }
}

function leaveToLobby() {
  // Xash cannot restart a partially initialized engine in the same document.
  // Only reset the page during engine boot, never for a pending asset download.
  const booting = arena.state.phase === "loading";
  releaseControls();
  arena.stop();
  if (booting) {
    location.reload();
    return;
  }
  arena.state = { ...arena.state, phase: "idle" };
  resultOverlay.hidden = true;
  errorOverlay.hidden = true;
  loadingOverlay.hidden = true;
  clickOverlay.hidden = true;
  showLobby();
}

// ---------- wiring ----------

playBtn.addEventListener("click", () => {
  if (modelReady) startMatch();
});
clickOverlay.addEventListener("click", grabMouse);
hostCanvas.addEventListener("mousedown", grabMouse);
document.addEventListener("pointerlockerror", mouseDenied);
window.addEventListener("blur", () => {
  // Switching windows can leave the game visible. Ignore browser permission prompts.
  if (arena.hasBegun && !arena.isPaused) suspendInput();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) suspendInput();
});
document.addEventListener("pointerlockchange", () => {
  if (document.pointerLockElement === hostCanvas) {
    if (mouseRequest && mouseRequest === match && canPlay() && arena.state.phase === "playing") {
      mouseRequest = null;
      clickTitle.textContent = "Click to play";
      arena.begin();
    } else if (!canPlay() || !arena.hasBegun || arena.isPaused) {
      document.exitPointerLock();
    }
  } else {
    pausePlay();
  }
  updateClickOverlay();
});

shareBtn.addEventListener("click", shareScore);
leaveBtn.addEventListener("click", leaveToLobby);
lobbyBtn.addEventListener("click", leaveToLobby);
errorBtn.addEventListener("click", () => location.reload()); // a half-started game cannot be restarted in place
againBtn.addEventListener("click", () => startMatch());

updatePlayButton();

if (window.matchMedia("(pointer: coarse)").matches && !window.matchMedia("(any-pointer: fine)").matches) {
  lobbyStatus.textContent = "Needs a mouse and keyboard.";
}

(async () => {
  try {
    // a few tries: right after a new version of the site goes out, its files can be missing for a short while
    for (let attempt = 1; ; attempt++) {
      try {
        await policy.load(() => {});
        break;
      } catch (err) {
        if (attempt >= 5) throw err;
        await new Promise((r) => setTimeout(r, 3000));
      }
    }
    modelReady = true;
    updatePlayButton();
  } catch (err) {
    lobbyStatus.classList.add("is-error");
    lobbyStatus.textContent = `Could not load the AI: ${err instanceof Error ? err.message : String(err)}`;
    playBtn.textContent = "Unavailable";
  }
})();
