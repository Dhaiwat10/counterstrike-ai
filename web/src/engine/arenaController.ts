/**
 * Dual-instance client-side CS 1.6 1v1 Challenge Arena controller.
 *
 * - Instance A (hostCanvas): Human player + listen server on aim_map (ex_interp 0.01, no ground rifles)
 * - Instance B (botCanvas, 640x480): AI bot client connected over 0ms in-memory LoopbackNet,
 *   driven at 25 Hz by PolicyRunner (ONNX Runtime Web, 160ms observation delay, pixels-only).
 */
import { Xash3D } from "xash3d-fwgs";
import { mountAssetsIntoFS, type UnzippedFiles } from "../assets/assetLoader";
import { createLoopbackPair } from "./loopbackNet";
import { type BotAction, type ModelMeta, PolicyRunner } from "../bot/policyRunner";

export type Side = "T" | "CT";

export interface MatchState {
  phase: "idle" | "loading" | "playing" | "finished";
  humanSide: Side;
  humanWins: number;
  aiWins: number;
  targetWins: number;
  statusText: string;
  botInferMs: number;
  botBackend: "webgpu" | "wasm";
  modelVersion: string;
  delayMs: number;
}

export class ArenaController {
  private hostXash: Xash3D | null = null;
  private botXash: Xash3D | null = null;
  private botTimer: number | null = null;
  private stepping = false;
  private botRoundActive = false;
  private pendingSeriesReset = false;
  private spawnActivateTimer: number | null = null;
  private lastCmdState = {
    fwd: 0,
    side: 0,
    attack: false,
    jump: false,
    duck: false,
    walk: false,
    reload: false,
    yawDir: 0,
    pitchDir: 0,
  };
  private botLookFn: ((dyaw: number, dpitch: number) => void) | null = null;

  public lastArenaState: any = null;
  public botStats = { steps: 0, fireSteps: 0, turnSteps: 0, fwdSteps: 0, sideSteps: 0 };

  public state: MatchState = {
    phase: "idle",
    humanSide: "CT",
    humanWins: 0,
    aiWins: 0,
    targetWins: 5,
    statusText: "Ready",
    botInferMs: 0,
    botBackend: "wasm",
    modelVersion: "",
    delayMs: 160,
  };

  private onState: (s: MatchState) => void;
  private onMatchEnd: (s: MatchState) => void;
  private onLog?: (line: string) => void;
  public botCanvas: HTMLCanvasElement | null = null;

  constructor(
    private policy: PolicyRunner,
    private hostCanvas: HTMLCanvasElement,
    private botFrame: HTMLIFrameElement,
    onState: (s: MatchState) => void,
    onMatchEnd: (s: MatchState) => void,
    onLog?: (line: string) => void
  ) {
    this.onState = onState;
    this.onMatchEnd = onMatchEnd;
    this.onLog = onLog;
  }

  private emit(patch: Partial<MatchState>) {
    this.state = { ...this.state, ...patch };
    this.onState(this.state);
  }

  private makeXash(
    label: string,
    canvas: HTMLCanvasElement,
    net: any,
    args: string[],
    onPrint?: (s: string) => void
  ): Xash3D {
    const xash = new Xash3D({
      canvas,
      renderer: "gles3compat",
      arguments: ["-windowed", "-game", "cstrike", ...args],
      filesMap: {
        "dlls/cs_emscripten_wasm32.wasm": "/engine/dlls/cs_emscripten_wasm32.wasm",
      },
      dynamicLibraries: ["dlls/cs_emscripten_wasm32.wasm"],
      libraries: {
        xash: "/engine/xash.wasm",
        filesystem: "/engine/filesystem_stdio.wasm",
        menu: "/engine/cl_dlls/menu_emscripten_wasm32.wasm",
        client: "/engine/cl_dlls/client_emscripten_wasm32.wasm",
        server: "/engine/dlls/cs_emscripten_wasm32.wasm",
        render: {
          gles3compat: "/engine/libref_webgl2.wasm",
          gl4es: "/engine/libref_webgl2.wasm",
          soft: "/engine/libref_soft.wasm",
        },
      },
      module: {
        print: (txt: string) => {
          this.onLog?.(`[${label}] ${txt}`);
          console.log(`[${label}] ${txt}`);
          onPrint?.(txt);
        },
        printErr: (txt: string) => {
          this.onLog?.(`[${label}:err] ${txt}`);
          console.warn(`[${label}:err] ${txt}`);
          onPrint?.(txt);
        },
      },
    });
    xash.net = net;
    return xash;
  }

  private execCmds(xash: Xash3D | null, cmds: string[]) {
    if (!xash) return;
    for (const c of cmds) {
      try {
        xash.Cmd_ExecuteString(c);
      } catch (err) {
        const msg = err instanceof Error ? `${err.message}\n${err.stack ?? ""}` : String(err);
        this.onLog?.(`[CMD_ERR] "${c}": ${msg}`);
        console.error(`[CMD_ERR] "${c}":`, err);
        throw err;
      }
    }
  }

  async startMatch(files: UnzippedFiles, targetWins = 5): Promise<void> {
    this.stop();
    const humanSide: Side = "CT";
    const meta: ModelMeta = this.policy.meta;
    this.emit({
      phase: "loading",
      humanSide,
      humanWins: 0,
      aiWins: 0,
      targetWins,
      botBackend: this.policy.backend,
      modelVersion: meta.version,
      delayMs: meta.delay_ms,
      statusText: "Booting CS 1.6 listen server...",
    });

    // Match hostCanvas backing resolution 1:1 to its CSS size (with devicePixelRatio=1)
    // so Xash3D's crosshair, HUD, and viewport line up dead-center.
    const rect = this.hostCanvas.getBoundingClientRect();
    const hostW = Math.max(640, Math.round(rect.width) || 800);
    const hostH = Math.max(480, Math.round(rect.height) || 600);
    this.hostCanvas.width = hostW;
    this.hostCanvas.height = hostH;

    const { hostNet, botNet } = createLoopbackPair();

    const onHostLog = (line: string) => {
      const stIdx = line.indexOf("[ARENA_STATE] ");
      if (stIdx !== -1) {
        try {
          this.lastArenaState = JSON.parse(line.slice(stIdx + 14));
        } catch {
          // ignore malformed partial line
        }
        return;
      }
      if (this.state.phase !== "playing") return;
      const spIdx = line.indexOf("[ARENA_SPAWN] ");
      if (spIdx !== -1) {
        const parts = line.slice(spIdx + 14).trim().split(/\s+/);
        const team = Number(parts[1]);
        // Team 1 = T (AI bot): start a clean episode right after the first fresh spawn frame renders
        if (team === 1) {
          this.onBotSpawn();
        }
        return;
      }
      if (line.includes("[ARENA_ROUND] T_WIN")) {
        this.recordRoundWin("T");
      } else if (line.includes("[ARENA_ROUND] CT_WIN")) {
        this.recordRoundWin("CT");
      } else if (line.includes("[ARENA_ROUND] DRAW")) {
        this.botRoundActive = false;
        if (this.spawnActivateTimer !== null) {
          clearTimeout(this.spawnActivateTimer);
          this.spawnActivateTimer = null;
        }
        this.releaseBotKeys();
        this.policy.reset();
      }
    };

    const interp = meta.ex_interp || 0.01;
    this.hostXash = this.makeXash(
      "HOST",
      this.hostCanvas,
      hostNet,
      ["-dev", "1", "-width", String(hostW), "-height", String(hostH)],
      onHostLog
    );
    await this.hostXash.init();
    mountAssetsIntoFS(this.hostXash.em!.FS, files, "/rodir");
    this.hostXash.em!.FS.chdir("/rodir");
    this.emit({ statusText: "Booting CS 1.6 listen server..." });
    const hostReady = this.hostXash.waitLog("Time to first frame", undefined, 20000);
    this.hostXash.main();
    await hostReady;
    await new Promise((r) => setTimeout(r, 200));

    this.emit({ statusText: "Loading aim_map..." });
    this.execCmds(this.hostXash, [
      "developer 0",
      "con_notifytime 0",
      "_vgui_menus 0",
      "cl_hide_motd 1",
      "m_rawinput 1",
      "in_mouse 1",
      "+mlook",
      "sensitivity 2.5",
      "bind MOUSE1 +attack",
      "bind MOUSE2 +attack2",
      "bind w +forward",
      "bind s +back",
      "bind a +moveleft",
      "bind d +moveright",
      "bind r +reload",
      "bind SPACE +jump",
      "bind CTRL +duck",
      "bind SHIFT +speed",
      "unbind m",
      "sv_lan 1",
      "maxplayers 4",
      "mp_auto_join_team 1",
      "humans_join_team CT",
      "mp_autoteambalance 0",
      "mp_limitteams 0",
      "mp_freezetime 0",
      "mp_respawn_immunitytime 0",
      "mp_item_staytime 0",
      "mp_roundtime 0.75",
      "mp_buytime 0",
      "mp_infinite_ammo 2",
      "mp_auto_reload_weapons 1",
      "mp_refill_bpammo_weapons 2",
      "mp_weapons_allow_map_placed 0",
      "mp_give_player_c4 0",
      "mp_t_default_weapons_primary ak47",
      'mp_t_default_weapons_secondary ""',
      "mp_ct_default_weapons_primary m4a1",
      "sv_maxupdaterate 100",
      "cl_updaterate 100",
      "cl_cmdrate 100",
      `ex_interp ${interp}`,
      "map aim_map",
    ]);

    // Wait for aim_map to finish spawning the human on CT, then switch humans_join_team to T
    // so the connecting AI bot is atomically spawned on T with zero menus!
    await new Promise((r) => setTimeout(r, 1800));
    this.execCmds(this.hostXash, ["humans_join_team T", "unbind m", 'alias chooseteam ""', 'alias jointeam ""']);
    await new Promise((r) => setTimeout(r, 200));

    this.emit({ statusText: "Connecting AI opponent..." });
    const botApi = await this.waitForBotFrameAPI();
    this.botCanvas = botApi.canvas;
    this.botXash = await botApi.bootBot(files, botNet, meta.res, (txt: string) => {
      this.onLog?.(`[BOT] ${txt}`);
      console.log(`[BOT] ${txt}`);
    });
    await new Promise((r) => setTimeout(r, 200));

    this.execCmds(this.botXash, [
      "developer 0",
      "con_notifytime 0",
      "_vgui_menus 0",
      "cl_hide_motd 1",
      "sensitivity 1",
      `name "AI_${meta.version}"`,
      "cl_crosshair_size large",
      "cl_crosshair_translucent 0",
      'cl_crosshair_color "50 250 50"',
      "crosshair 1",
      "cl_updaterate 100",
      "cl_cmdrate 100",
      `ex_interp ${interp}`,
      "connect 127.0.0.1:27015",
    ]);

    // Use client DLL's native bot_look <dyaw> <dpitch> command (calls IN_ClientLookEvent directly
    // with sensitivity=1) for exact per-step degree turns matching cs16env/env.py.
    this.botLookFn = (dyaw: number, dpitch: number) => {
      this.botXash?.Cmd_ExecuteString(`bot_look ${dyaw.toFixed(3)} ${dpitch.toFixed(3)}`);
    };

    // Once AI finishes connecting and auto-spawning on T, reset round 1 cleanly (removes ground rifles too)
    setTimeout(() => {
      this.botRoundActive = false;
      this.releaseBotKeys();
      this.policy.reset();
      this.execCmds(this.hostXash, ["sv_restart 1"]);
    }, 2200);

    this.policy.reset();
    this.botRoundActive = false;
    this.pendingSeriesReset = false;
    this.emit({ phase: "playing", statusText: `Click game to aim & shoot · ESC to release mouse` });
    this.startBotLoop();
  }

  private releaseBotKeys() {
    this.execCmds(this.botXash, [
      "-attack",
      "-forward",
      "-back",
      "-moveleft",
      "-moveright",
      "-left",
      "-right",
      "-lookup",
      "-lookdown",
      "-jump",
      "-duck",
      "-speed",
      "-reload",
    ]);
    this.lastCmdState = {
      fwd: 0,
      side: 0,
      attack: false,
      jump: false,
      duck: false,
      walk: false,
      reload: false,
      yawDir: 0,
      pitchDir: 0,
    };
  }

  private onBotSpawn() {
    this.botRoundActive = false;
    if (this.spawnActivateTimer !== null) {
      clearTimeout(this.spawnActivateTimer);
    }
    this.releaseBotKeys();
    this.policy.reset();
    // Wait 120ms so botCanvas renders the freshly spawned, 180°-rotated view before first CNN frame
    this.spawnActivateTimer = window.setTimeout(() => {
      this.spawnActivateTimer = null;
      if (this.state.phase !== "playing") return;
      this.releaseBotKeys();
      this.policy.reset();
      if (this.pendingSeriesReset) {
        this.pendingSeriesReset = false;
        this.emit({
          humanWins: 0,
          aiWins: 0,
          statusText: "New series live — First to 5",
        });
      }
      this.botRoundActive = true;
    }, 120);
  }

  private recordRoundWin(winnerSide: Side) {
    this.botRoundActive = false;
    if (this.spawnActivateTimer !== null) {
      clearTimeout(this.spawnActivateTimer);
      this.spawnActivateTimer = null;
    }
    this.releaseBotKeys();
    this.policy.reset();
    const humanWon = winnerSide === this.state.humanSide;
    const humanWins = this.state.humanWins + (humanWon ? 1 : 0);
    const aiWins = this.state.aiWins + (humanWon ? 0 : 1);
    const seriesFinished = humanWins >= this.state.targetWins || aiWins >= this.state.targetWins;
    this.emit({
      humanWins,
      aiWins,
      phase: "playing",
      statusText: seriesFinished
        ? humanWins > aiWins
          ? `Series win ${humanWins}–${aiWins}! Next series starting…`
          : `AI wins series ${aiWins}–${humanWins} — next series starting…`
        : `Round to ${humanWon ? "YOU" : "AI"} (${humanWins}–${aiWins})`,
    });
    if (seriesFinished) {
      this.pendingSeriesReset = true;
      this.onMatchEnd({ ...this.state });
    }
  }

  private async waitForBotFrameAPI(): Promise<any> {
    for (let i = 0; i < 100; i++) {
      const api = (this.botFrame.contentWindow as any)?.__botFrameAPI;
      if (api) return api;
      await new Promise((r) => setTimeout(r, 50));
    }
    throw new Error("Timed out waiting for /bot.html iframe to initialize");
  }

  private startBotLoop() {
    this.stopBotLoop();
    this.botTimer = window.setInterval(async () => {
      if (this.stepping || !this.botRoundActive || !this.botXash || !this.botCanvas || this.state.phase !== "playing") return;
      this.stepping = true;
      try {
        const act = await this.policy.step(this.botCanvas);
        if (act && this.botRoundActive) {
          this.applyBotAction(act);
        }
        if (Math.random() < 0.2) {
          this.emit({ botInferMs: Number(this.policy.lastStepMs.toFixed(1)) });
        }
      } catch (err) {
        console.error("Bot step error:", err);
      } finally {
        this.stepping = false;
      }
    }, 40); // 25 Hz
  }

  public hostExec(cmd: string) {
    this.hostXash?.Cmd_ExecuteString(cmd);
  }

  public botExec(cmd: string) {
    this.botXash?.Cmd_ExecuteString(cmd);
  }

  public async queryState(): Promise<any> {
    this.lastArenaState = null;
    this.hostXash?.Cmd_ExecuteString("sv_arena_state");
    for (let i = 0; i < 20; i++) {
      if (this.lastArenaState) return this.lastArenaState;
      await new Promise((r) => setTimeout(r, 25));
    }
    return this.lastArenaState;
  }

  private applyBotAction(act: BotAction) {
    if (!this.botXash) return;
    this.botStats.steps++;
    if (act.attack) this.botStats.fireSteps++;
    if (act.dyaw !== 0 || act.dpitch !== 0) this.botStats.turnSteps++;
    if (act.fwd !== 0) this.botStats.fwdSteps++;
    if (act.side !== 0) this.botStats.sideSteps++;
    const cmds: string[] = [];
    let yawDir = 0;
    let pitchDir = 0;

    // 1. Exact per-step angular delta matching cs16env/env.py:
    //    view[YAW] += dyaw, view[PITCH] -= dpitch (via IN_ClientLookEvent with sensitivity=1)
    if (this.botLookFn) {
      if (act.dyaw !== 0 || act.dpitch !== 0) {
        this.botLookFn(act.dyaw, -act.dpitch);
      }
    } else {
      const yawSpeed = Math.min(1200, Math.abs(act.dyaw) * 25.0);
      yawDir = act.dyaw > 0 ? 1 : act.dyaw < 0 ? -1 : 0;
      if (yawDir !== 0) {
        cmds.push(`cl_yawspeed ${yawSpeed.toFixed(1)}`);
        if (yawDir > 0) cmds.push("-right", "+left");
        else cmds.push("-left", "+right");
      } else if (this.lastCmdState.yawDir !== 0) {
        cmds.push("-left", "-right");
      }

      const pitchSpeed = Math.min(1200, Math.abs(act.dpitch) * 25.0);
      pitchDir = act.dpitch > 0 ? 1 : act.dpitch < 0 ? -1 : 0;
      if (pitchDir !== 0) {
        cmds.push(`cl_pitchspeed ${pitchSpeed.toFixed(1)}`);
        if (pitchDir > 0) cmds.push("-lookdown", "+lookup");
        else cmds.push("-lookup", "+lookdown");
      } else if (this.lastCmdState.pitchDir !== 0) {
        cmds.push("-lookup", "-lookdown");
      }
    }

    // 2. Movement keys
    if (act.fwd !== this.lastCmdState.fwd) {
      if (act.fwd === 1) cmds.push("-back", "+forward");
      else if (act.fwd === 2) cmds.push("-forward", "+back");
      else cmds.push("-forward", "-back");
    }
    if (act.side !== this.lastCmdState.side) {
      if (act.side === 1) cmds.push("-moveright", "+moveleft");
      else if (act.side === 2) cmds.push("-moveleft", "+moveright");
      else cmds.push("-moveleft", "-moveright");
    }

    // 3. Combat & utility keys
    if (act.attack !== this.lastCmdState.attack) {
      cmds.push(act.attack ? "+attack" : "-attack");
    }
    if (act.jump !== this.lastCmdState.jump) {
      cmds.push(act.jump ? "+jump" : "-jump");
    }
    if (act.duck !== this.lastCmdState.duck) {
      cmds.push(act.duck ? "+duck" : "-duck");
    }
    if (act.walk !== this.lastCmdState.walk) {
      cmds.push(act.walk ? "+speed" : "-speed");
    }
    if (act.reload !== this.lastCmdState.reload) {
      cmds.push(act.reload ? "+reload" : "-reload");
    }

    this.lastCmdState = {
      fwd: act.fwd,
      side: act.side,
      attack: act.attack,
      jump: act.jump,
      duck: act.duck,
      walk: act.walk,
      reload: act.reload,
      yawDir,
      pitchDir,
    };
    if (cmds.length > 0) {
      this.execCmds(this.botXash, cmds);
    }
  }

  private stopBotLoop() {
    if (this.botTimer !== null) {
      clearInterval(this.botTimer);
      this.botTimer = null;
    }
  }

  stop() {
    const wasRunning = !!this.botXash || !!this.hostXash;
    this.stopBotLoop();
    this.botRoundActive = false;
    this.pendingSeriesReset = false;
    if (this.spawnActivateTimer !== null) {
      clearTimeout(this.spawnActivateTimer);
      this.spawnActivateTimer = null;
    }
    try {
      this.botXash?.quit();
    } catch {
      // ignore
    }
    try {
      this.hostXash?.quit();
    } catch {
      // ignore
    }
    this.botXash = null;
    this.hostXash = null;
    this.botCanvas = null;
    this.botLookFn = null;
    if (wasRunning && this.botFrame?.contentWindow) {
      this.botFrame.contentWindow.location.reload();
    }
    this.lastCmdState = {
      fwd: 0,
      side: 0,
      attack: false,
      jump: false,
      duck: false,
      walk: false,
      reload: false,
      yawDir: 0,
      pitchDir: 0,
    };
  }
}
