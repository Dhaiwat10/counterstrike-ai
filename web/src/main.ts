import "./style.css";
import { loadGameAssets } from "./assets/assetLoader";
import { PolicyRunner } from "./bot/policyRunner";
import { ArenaController, type MatchState } from "./engine/arenaController";

interface LeaderboardResp {
  by_model: Array<{
    model_version: string;
    delay_ms: number;
    matches: number;
    total_human_wins: number;
    total_ai_wins: number;
    avg_ai_shot_ms: number | null;
  }>;
  recent: Array<{
    player_name: string;
    model_version: string;
    human_side: string;
    human_wins: number;
    ai_wins: number;
    created_at: string;
  }>;
}

const app = document.getElementById("app")!;
app.innerHTML = `
  <div class="app-wrap">
    <div class="topbar">
      <div class="brand">
        <h1>CS 1.6 AI Arena</h1>
        <div class="badge" id="model-badge"><span class="dot"></span>Loading model…</div>
      </div>

      <span class="score-pill" id="score-pill">YOU 0 – 0 AI</span>

      <div class="actions">
        <button id="play-btn" disabled>Loading…</button>
        <button id="stop-btn" class="secondary" style="display:none">Quit</button>
        <button id="pov-btn" class="secondary">AI POV</button>
        <button id="scores-btn" class="secondary">Scores</button>
      </div>
    </div>

    <div class="stage-wrap">
      <div class="stage">
        <canvas id="canvas" width="800" height="600" tabindex="0"></canvas>
        <iframe id="bot-frame" src="/bot.html" width="640" height="480" class="hidden-pov" tabindex="-1"></iframe>
        <div id="progress-wrap" class="overlay-progress" style="display:none">
          <div id="progress-text" style="font-size:0.86rem;color:#cbd5e1"></div>
          <div class="progress-bar"><div class="progress-fill" id="progress-fill" style="width:0%"></div></div>
        </div>
      </div>
    </div>

    <div class="footerbar">
      <span id="status-line">Click Play to spawn on aim_map (1v1, First to 5)</span>
      <span id="perf-line">AI: —</span>
    </div>
  </div>

  <div id="scores-modal" class="modal-backdrop" style="display:none">
    <div class="modal-card">
      <div class="modal-head">
        <h2>Humans vs. AI Scoreboard</h2>
        <button id="close-scores" class="secondary">Close</button>
      </div>
      <div id="model-stats" style="margin-bottom:16px;color:#94a3b8;font-size:0.84rem">Loading…</div>
      <h2 style="font-size:0.92rem;margin:0 0 8px">Recent Matches</h2>
      <div id="recent-list" style="color:#94a3b8;font-size:0.82rem">No matches recorded yet.</div>
    </div>
  </div>
`;

const modelBadge = document.getElementById("model-badge")!;
const playBtn = document.getElementById("play-btn") as HTMLButtonElement;
const stopBtn = document.getElementById("stop-btn") as HTMLButtonElement;
const povBtn = document.getElementById("pov-btn") as HTMLButtonElement;
const scoresBtn = document.getElementById("scores-btn") as HTMLButtonElement;
const scoresModal = document.getElementById("scores-modal")!;
const closeScoresBtn = document.getElementById("close-scores") as HTMLButtonElement;
const hostCanvas = document.getElementById("canvas") as HTMLCanvasElement;
const botFrame = document.getElementById("bot-frame") as HTMLIFrameElement;
const progressWrap = document.getElementById("progress-wrap")!;
const progressText = document.getElementById("progress-text")!;
const progressFill = document.getElementById("progress-fill")!;
const scorePill = document.getElementById("score-pill")!;
const statusLine = document.getElementById("status-line")!;
const perfLine = document.getElementById("perf-line")!;
const modelStatsEl = document.getElementById("model-stats")!;
const recentListEl = document.getElementById("recent-list")!;

const policy = new PolicyRunner();

window.addEventListener("error", (ev) => {
  console.error("[UNCAUGHT_ERR]", ev.message, ev.error?.stack ?? "");
});

async function refreshLeaderboard() {
  try {
    const resp = await fetch("/api/leaderboard");
    if (!resp.ok) return;
    const data = (await resp.json()) as LeaderboardResp;
    if (data.by_model.length === 0) {
      modelStatsEl.textContent = "No completed matches yet — be the first challenger!";
    } else {
      modelStatsEl.innerHTML = `
        <table>
          <thead><tr><th>Model</th><th>Delay</th><th>Matches</th><th>Humans</th><th>AI</th></tr></thead>
          <tbody>
            ${data.by_model
              .map(
                (m) => `<tr>
                  <td><code>${m.model_version}</code></td>
                  <td>${m.delay_ms} ms</td>
                  <td>${m.matches}</td>
                  <td class="win">${m.total_human_wins}</td>
                  <td class="loss">${m.total_ai_wins}</td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>`;
    }
    if (data.recent.length > 0) {
      recentListEl.innerHTML = `
        <table>
          <thead><tr><th>Player</th><th>Score</th><th>Model</th></tr></thead>
          <tbody>
            ${data.recent
              .slice(0, 10)
              .map(
                (r) => `<tr>
                  <td>${r.player_name}</td>
                  <td class="${r.human_wins >= r.ai_wins ? "win" : "loss"}">${r.human_wins}–${r.ai_wins}</td>
                  <td><code>${r.model_version}</code></td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>`;
    }
  } catch {
    // ignore offline dev
  }
}

const arena = new ArenaController(
  policy,
  hostCanvas,
  botFrame,
  (s: MatchState) => {
    scorePill.textContent = `YOU ${s.humanWins} – ${s.aiWins} AI`;
    statusLine.textContent = s.statusText;
    perfLine.textContent = `AI: ${s.botBackend.toUpperCase()} ${s.botInferMs ? `${s.botInferMs} ms` : ""}`;
    stopBtn.style.display = s.phase === "playing" || s.phase === "loading" ? "inline-block" : "none";
    playBtn.style.display = s.phase === "playing" || s.phase === "loading" ? "none" : "inline-block";
    playBtn.disabled = s.phase === "loading" || s.phase === "playing";
  },
  async (s: MatchState) => {
    try {
      await fetch("/api/matches", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_version: s.modelVersion,
          delay_ms: s.delayMs,
          player_name: "Challenger",
          human_side: s.humanSide,
          human_wins: s.humanWins,
          ai_wins: s.aiWins,
        }),
      });
      await refreshLeaderboard();
    } catch {
      // ignore
    }
  }
);

(window as any).__arena = arena;

hostCanvas.addEventListener("mousedown", () => {
  if (arena.state.phase === "playing") {
    hostCanvas.focus();
    if (document.pointerLockElement !== hostCanvas) {
      Promise.resolve(hostCanvas.requestPointerLock?.()).catch(() => {});
    }
  }
});

povBtn.addEventListener("click", () => {
  botFrame.classList.toggle("hidden-pov");
});

scoresBtn.addEventListener("click", () => {
  refreshLeaderboard();
  scoresModal.style.display = "flex";
});
closeScoresBtn.addEventListener("click", () => {
  scoresModal.style.display = "none";
});
scoresModal.addEventListener("click", (e) => {
  if (e.target === scoresModal) scoresModal.style.display = "none";
});

stopBtn.addEventListener("click", () => {
  document.exitPointerLock?.();
  arena.stop();
  playBtn.style.display = "inline-block";
  playBtn.disabled = false;
  stopBtn.style.display = "none";
  statusLine.textContent = "Match ended. Click Play to rematch.";
});

playBtn.addEventListener("click", async () => {
  try {
    playBtn.disabled = true;
    progressWrap.style.display = "flex";
    const files = await loadGameAssets((msg, pct) => {
      progressText.textContent = msg;
      if (pct != null) progressFill.style.width = `${pct}%`;
    });
    progressWrap.style.display = "none";
    await arena.startMatch(files, 5);
    hostCanvas.focus();
  } catch (err) {
    progressWrap.style.display = "none";
    playBtn.style.display = "inline-block";
    playBtn.disabled = false;
    statusLine.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
  }
});

(async () => {
  try {
    const meta = await policy.load((msg) => {
      statusLine.textContent = msg;
    });
    modelBadge.innerHTML = `<span class="dot"></span>${meta.version} · ${meta.delay_ms}ms · ${policy.backend.toUpperCase()}`;
    playBtn.textContent = "Play 1v1";
    playBtn.disabled = false;
    statusLine.textContent = "Ready — click Play 1v1 to spawn on aim_map.";
  } catch (err) {
    modelBadge.textContent = "Model load failed";
    statusLine.textContent = `Failed to load model: ${err instanceof Error ? err.message : String(err)}`;
  }
})();
