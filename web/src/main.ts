import "@fontsource/rajdhani/latin-400.css";
import "@fontsource/rajdhani/latin-500.css";
import "@fontsource/rajdhani/latin-600.css";
import "./style.css";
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
const modelInfo = $("model-info");

const hudHumanScore = $("hud-human-score");
const hudAiScore = $("hud-ai-score");
const pips = $("pips");
const roundStatus = $("round-status");
const leaveBtn = $<HTMLButtonElement>("leave-btn");
const hostCanvas = $<HTMLCanvasElement>("canvas");
const botFrame = $<HTMLIFrameElement>("bot-frame");
const loadingOverlay = $("loading-overlay");
const loadingText = $("loading-text");
const progressFill = $("progress-fill");
const clickOverlay = $<HTMLButtonElement>("click-overlay");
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

// ---------- match ----------

function renderPips(el: HTMLElement, { totalRounds, rounds }: Pick<MatchState, "rounds" | "totalRounds">) {
  el.replaceChildren();
  for (let i = 0; i < totalRounds; i++) {
    const p = document.createElement("span");
    const w = rounds[i];
    p.className = `pip${w === "H" ? " h" : w === "A" ? " a" : ""}`;
    el.append(p);
  }
}

function updateClickOverlay() {
  const playing = arena.state.phase === "playing";
  clickOverlay.hidden = !playing || document.pointerLockElement === hostCanvas;
}

// Inference timings change several times a second. Only redraw the HUD on a round change.
let displayedRounds: MatchState["rounds"] | undefined;
function onState(s: MatchState) {
  if (displayedRounds !== s.rounds) {
    displayedRounds = s.rounds;
    hudHumanScore.textContent = String(s.humanWins);
    hudAiScore.textContent = String(s.aiWins);
    renderPips(pips, s);
  }
  const status = s.phase === "finished" ? "Match complete"
    : s.phase !== "playing" ? `${s.totalRounds} rounds`
    : /^Round \d+$/.test(s.statusText) ? `${s.statusText} / ${s.totalRounds}` : s.statusText;
  if (roundStatus.textContent !== status) roundStatus.textContent = status;
  if (s.phase === "loading") loadingText.textContent = s.statusText;
  loadingOverlay.hidden = s.phase !== "loading";
  updateClickOverlay();
}

/** Where a finished match's share page lives: the 15 rounds in order (H = the player's, A = the AI's). */
const sharePath = (s: MatchState) => `/s/${s.rounds.join("")}`;

function onMatchEnd(s: MatchState) {
  document.exitPointerLock?.();
  const won = s.humanWins > s.aiWins;
  resultTitle.textContent = won ? "You win" : "AI wins";
  resultTitle.className = `result-title ${won ? "won" : "lost"}`;
  resultScore.textContent = `${s.humanWins} – ${s.aiWins}`;
  renderPips(resultPips, s);
  lastResult = s;
  // the card a shared link will show, drawn by the server from the same rounds
  sharePreview.classList.remove("ready");
  sharePreview.onload = () => sharePreview.classList.add("ready");
  sharePreview.src = `${sharePath(s)}.png`;
  resultOverlay.hidden = false;
  againBtn.focus();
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
  const url = `${location.origin}${sharePath(s)}`;
  window.open(`https://twitter.com/intent/tweet?text=${encodeURIComponent(text)}&url=${encodeURIComponent(url)}`, "_blank", "noopener");
}

async function startMatch() {
  lastResult = null;
  resultOverlay.hidden = true;
  errorOverlay.hidden = true;
  clickOverlay.hidden = true;
  lobby.hidden = true;
  game.hidden = false; // before the engine starts: it sizes its canvas from the stage on screen
  hudHumanScore.textContent = "0";
  hudAiScore.textContent = "0";
  displayedRounds = undefined;
  roundStatus.textContent = `${TOTAL_ROUNDS} rounds`;
  renderPips(pips, { totalRounds: TOTAL_ROUNDS, rounds: [] });
  loadingText.textContent = "Loading";
  progressFill.style.width = "0%";
  loadingOverlay.hidden = false;
  try {
    const files = await loadGameAssets((msg, pct) => {
      loadingText.textContent = msg;
      if (pct != null) progressFill.style.width = `${Math.round(pct * 0.8)}%`;
    });
    progressFill.style.width = "85%";
    await arena.startMatch(files, TOTAL_ROUNDS);
    progressFill.style.width = "100%";
    hostCanvas.focus();
  } catch (err) {
    arena.stop();
    loadingOverlay.hidden = true;
    clickOverlay.hidden = true;
    errorText.textContent = `Could not start: ${err instanceof Error ? err.message : String(err)}`;
    errorOverlay.hidden = false;
  }
}

function grabMouse() {
  if (arena.state.phase !== "playing") return;
  arena.begin(); // round 1 starts on the first click
  hostCanvas.focus();
  if (document.pointerLockElement !== hostCanvas) {
    Promise.resolve(hostCanvas.requestPointerLock?.()).catch(() => {});
  }
}

function leaveToLobby() {
  document.exitPointerLock?.();
  arena.stop();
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
document.addEventListener("pointerlockchange", () => {
  // the engine can take the mouse by itself right after a click on the page (Play again): that counts as clicking in
  if (document.pointerLockElement === hostCanvas) arena.begin();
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
        const meta = await policy.load(message => { modelInfo.textContent = message; });
        modelInfo.textContent = meta.delay_ms > 0
          ? `Dhaiwat’s AI sees its own screen with a ${meta.delay_ms} ms delay.`
          : "Dhaiwat’s AI plays from its own screen.";
        break;
      } catch (err) {
        if (attempt >= 5) throw err;
        modelInfo.textContent = `Retrying model download (attempt ${attempt + 1} of 5)…`;
        await new Promise((r) => setTimeout(r, 3000));
      }
    }
    modelReady = true;
    updatePlayButton();
  } catch (err) {
    modelInfo.textContent = "Your opponent couldn’t load.";
    lobbyStatus.classList.add("is-error");
    lobbyStatus.textContent = `Could not load the AI: ${err instanceof Error ? err.message : String(err)}`;
    playBtn.textContent = "Unavailable";
  }
})();
