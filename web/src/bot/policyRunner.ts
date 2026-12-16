/**
 * Browser ONNX Runtime Web (WebGPU with WASM fallback) runner mirroring train/eval_agent.py (TorchAgent).
 *
 * Strictly pixels-only + own action/move history + fixed observation delay ring buffer (default 160 ms = 4 steps @ 25 Hz).
 */
import * as ort from "onnxruntime-web";
import { CoverMovement, HeadingRecovery, MovementRecovery, PeekTiming } from "./movementRecovery";

export const YAW_TABLE = new Float32Array([
  -48, -36, -24, -16, -8, -4, -2, -1, -0.5, -0.25, 0,
  0.25, 0.5, 1, 2, 4, 8, 16, 24, 36, 48,
]);
export const PITCH_TABLE = new Float32Array([
  -16, -8, -3, -1, -0.25, 0, 0.25, 1, 3, 8, 16,
]);
export const NVEC = [21, 11, 3, 3, 2, 2, 2, 2, 2] as const;
export const HEADS = ["yaw", "pitch", "fwd", "side", "attack", "jump", "duck", "walk", "reload"] as const;
const FWD_SIGN = [0, 1, -1] as const;
const SIDE_SIGN = [0, -1, 1] as const;

export interface ModelMeta {
  version: string;
  update: number;
  steps: number;
  delay_ms: number;
  ex_interp: number;
  hw: [number, number];
  fovea: number;
  /** 2 = the model also sees the previous decision step's crosshair crop (6 channels); absent/1 = one frame. */
  fovea_stack?: number;
  /** Greedy fire rule: fire when P(fire) exceeds this. Absent/null = argmax (0.5). Mirrors TorchAgent.fire_p. */
  fire_p?: number | null;
  res: [number, number];
  act_hist: number;
  move_hist: boolean;
  hidden: number;
  nvec: number[];
  heads: string[];
  active_heads: string[];
  bytes: number;
  sha256: string;
  file: string;
}

export interface BotAction {
  raw: number[];
  dyaw: number;
  dpitch: number;
  fwd: number;    // 0=none, 1=fwd, 2=back
  side: number;   // 0=none, 1=left, 2=right
  attack: boolean;
  jump: boolean;
  duck: boolean;
  walk: boolean;
  reload: boolean;
}

interface DelayedObs {
  periph: Uint8Array;
  fovea: Uint8Array;
}

export class PolicyRunner {
  public meta!: ModelMeta;
  public backend: "webgpu" | "wasm" = "wasm";
  private session!: ort.InferenceSession;
  private mask: boolean[] = [];
  private delaySteps = 4;
  private obsQueue: DelayedObs[] = [];
  private prevFovea: Uint8Array | null = null;
  private hist!: Float32Array;
  private mhist!: Float32Array;
  private hState!: Float32Array;
  private cState!: Float32Array;
  private epoch = 0;
  private recovery = new MovementRecovery();
  private cover = new CoverMovement();
  private heading = new HeadingRecovery();
  private peek = new PeekTiming();
  public lastStepMs = 0;

  // Offscreen 2D canvases for fast GPU-accelerated 640x480 -> 160x120 periphery + 80x80 fovea extraction
  private periphCanvas = document.createElement("canvas");
  private periphCtx!: CanvasRenderingContext2D;
  private foveaCanvas = document.createElement("canvas");
  private foveaCtx!: CanvasRenderingContext2D;

  async load(onStatus?: (msg: string) => void): Promise<ModelMeta> {
    onStatus?.("Checking latest model version...");
    // `?model=NAME` loads models/NAME.meta.json instead of latest.json: a way to try an uploaded model on a preview
    // deployment before latest.json (shared with production) points at it.
    const pick = new URLSearchParams(location.search).get("model");
    const metaKey = pick && /^[\w.-]+$/.test(pick) ? `${pick}.meta.json` : "latest.json";
    const metaResp = await fetch(`/api/r2/models/${metaKey}`, { cache: "no-store" });
    if (!metaResp.ok) throw new Error(`Failed to fetch ${metaKey} (${metaResp.status})`);
    this.meta = (await metaResp.json()) as ModelMeta;

    const modelUrl = `/api/r2/models/${this.meta.file}`;
    onStatus?.(`Downloading ${this.meta.version} (${(this.meta.bytes / 1048576).toFixed(1)} MB)...`);
    const modelBytes = await this.fetchCachedModel(modelUrl, this.meta.sha256);

    this.periphCanvas.width = this.meta.hw[1];
    this.periphCanvas.height = this.meta.hw[0];
    this.periphCtx = this.periphCanvas.getContext("2d", { willReadFrequently: true })!;
    this.foveaCanvas.width = Math.max(1, this.meta.fovea);
    this.foveaCanvas.height = Math.max(1, this.meta.fovea);
    this.foveaCtx = this.foveaCanvas.getContext("2d", { willReadFrequently: true })!;

    const activeSet = new Set(this.meta.active_heads);
    this.mask = HEADS.map((h) => activeSet.has(h));
    this.delaySteps = Math.max(0, Math.round(this.meta.delay_ms / 40));

    ort.env.wasm.wasmPaths = "/api/r2/ort/1.31.1/";
    ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);

    onStatus?.("Initializing WebGPU inference session...");
    try {
      if ("gpu" in navigator) {
        this.session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all",
        });
        this.backend = "webgpu";
      } else {
        throw new Error("WebGPU unavailable");
      }
    } catch {
      onStatus?.("WebGPU unavailable, using WASM SIMD inference...");
      this.session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      this.backend = "wasm";
    }

    this.reset();
    return this.meta;
  }

  private async fetchCachedModel(url: string, sha: string): Promise<ArrayBuffer> {
    if ("caches" in window) {
      const cache = await caches.open("cs16-ai-models-v1");
      const key = `${url}?sha=${sha}`;
      const hit = await cache.match(key);
      if (hit) return hit.arrayBuffer();
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`Model download failed (${resp.status})`);
      await cache.put(key, resp.clone());
      return resp.arrayBuffer();
    }
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Model download failed (${resp.status})`);
    return resp.arrayBuffer();
  }

  reset(): void {
    this.epoch++;
    this.recovery.reset();
    this.cover.reset();
    this.heading.reset();
    this.peek.reset();
    const K = this.meta.act_hist;
    const H = this.meta.hidden;
    this.hist = new Float32Array(Math.max(1, 3 * K));
    this.mhist = new Float32Array(Math.max(1, 2 * K));
    this.hState = new Float32Array(H);
    this.cState = new Float32Array(H);
    this.obsQueue = [];
    this.prevFovea = null;
  }

  private extractViews(srcCanvas: HTMLCanvasElement): DelayedObs {
    const [pH, pW] = this.meta.hw;
    const F = Math.max(1, this.meta.fovea);
    const sW = srcCanvas.width;
    const sH = srcCanvas.height;

    this.periphCtx.drawImage(srcCanvas, 0, 0, sW, sH, 0, 0, pW, pH);
    const pRGBA = this.periphCtx.getImageData(0, 0, pW, pH).data;
    const periph = new Uint8Array(pH * pW * 3);
    for (let i = 0, j = 0; i < pRGBA.length; i += 4, j += 3) {
      periph[j] = pRGBA[i];
      periph[j + 1] = pRGBA[i + 1];
      periph[j + 2] = pRGBA[i + 2];
    }

    const cx = Math.floor(sW / 2) - Math.floor(F / 2);
    const cy = Math.floor(sH / 2) - Math.floor(F / 2);
    this.foveaCtx.drawImage(srcCanvas, cx, cy, F, F, 0, 0, F, F);
    const fRGBA = this.foveaCtx.getImageData(0, 0, F, F).data;
    const fovea = new Uint8Array(F * F * 3);
    for (let i = 0, j = 0; i < fRGBA.length; i += 4, j += 3) {
      fovea[j] = fRGBA[i];
      fovea[j + 1] = fRGBA[i + 1];
      fovea[j + 2] = fRGBA[i + 2];
    }
    return { periph, fovea };
  }

  async step(botCanvas: HTMLCanvasElement): Promise<BotAction | null> {
    const myEpoch = this.epoch;
    const fresh = this.extractViews(botCanvas);
    if (this.obsQueue.length === 0) {
      for (let i = 0; i <= this.delaySteps; i++) this.obsQueue.push(fresh);
    } else {
      this.obsQueue.push(fresh);
      if (this.obsQueue.length > this.delaySteps + 1) this.obsQueue.shift();
    }
    const delayed = this.obsQueue[0];

    const [pH, pW] = this.meta.hw;
    const F = Math.max(1, this.meta.fovea);
    const H = this.meta.hidden;

    // Two-frame models: per pixel [this step's r,g,b, the previous step's r,g,b] (the same crop twice on the first
    // step after a reset), exactly as train/eval_agent.py (TorchAgent) stacks them.
    const stack = Math.max(1, this.meta.fovea_stack ?? 1);
    let foveaIn = delayed.fovea;
    if (stack > 1) {
      const prev = this.prevFovea ?? delayed.fovea;
      foveaIn = new Uint8Array(F * F * 6);
      for (let i = 0, j = 0; i < F * F * 3; i += 3, j += 6) {
        foveaIn[j] = delayed.fovea[i];
        foveaIn[j + 1] = delayed.fovea[i + 1];
        foveaIn[j + 2] = delayed.fovea[i + 2];
        foveaIn[j + 3] = prev[i];
        foveaIn[j + 4] = prev[i + 1];
        foveaIn[j + 5] = prev[i + 2];
      }
      this.prevFovea = delayed.fovea;
    }

    const feeds: Record<string, ort.Tensor> = {
      periph: new ort.Tensor("uint8", delayed.periph, [1, pH, pW, 3]),
      fovea: new ort.Tensor("uint8", foveaIn, [1, F, F, 3 * stack]),
      hist: new ort.Tensor("float32", this.hist, [1, this.hist.length]),
      mhist: new ort.Tensor("float32", this.mhist, [1, this.mhist.length]),
      h_in: new ort.Tensor("float32", this.hState, [1, 1, H]),
      c_in: new ort.Tensor("float32", this.cState, [1, 1, H]),
    };

    const t0 = performance.now();
    const out = await this.session.run(feeds);
    this.lastStepMs = performance.now() - t0;

    // If reset() happened while WebGPU inference was in flight, discard stale LSTM/action outputs
    if (myEpoch !== this.epoch) {
      for (const t of Object.values(feeds)) t.dispose?.();
      for (const t of Object.values(out)) t.dispose?.();
      return null;
    }

    const logits = new Float32Array(out.logits.data as Float32Array);
    const advance = out.advance ? new Float32Array(out.advance.data as Float32Array) : null;
    this.hState = new Float32Array(out.h_out.data as Float32Array);
    this.cState = new Float32Array(out.c_out.data as Float32Array);

    // Explicitly dispose transient tensors to avoid WebGPU/WASM memory pressure across long sessions
    for (const t of Object.values(feeds)) t.dispose?.();
    for (const t of Object.values(out)) t.dispose?.();

    const raw: number[] = [];
    let off = 0;
    for (let h = 0; h < NVEC.length; h++) {
      const n = NVEC[h];
      if (!this.mask[h]) {
        raw.push(n > 2 ? Math.floor(n / 2) : 0);
      } else if (h === 4 && typeof this.meta.fire_p === "number") {
        // fire head with a threshold on P(fire) instead of argmax (two logits: [hold, fire])
        const pFire = 1 / (1 + Math.exp(logits[off] - logits[off + 1]));
        raw.push(pFire > this.meta.fire_p ? 1 : 0);
      } else {
        let bestI = 0;
        let bestV = -Infinity;
        for (let k = 0; k < n; k++) {
          const v = logits[off + k];
          if (v > bestV) {
            bestV = v;
            bestI = k;
          }
        }
        raw.push(bestI);
      }
      off += n;
    }

    // Both movement heads use the same delayed visual history. Only switch
    // the forward/back decision, leaving the lateral head in control of spacing.
    const pushing = advance && this.mask[2] && this.cover.useAdvance(!!raw[4]);
    if (advance && pushing) {
      raw[2] = advance.indexOf(Math.max(...advance));
    }

    // Use applied turns for the history fed to the next decision.
    if (this.mask[0]) {
      const yaw = this.heading.step(YAW_TABLE[raw[0]], !!raw[4]);
      raw[0] = YAW_TABLE.indexOf(yaw);
    }

    // Prefer the model's higher-scoring lateral direction if it gets stuck.
    // Record the actual movement below so the next inference sees what happened.
    if (raw[4] || !this.mask[2] || !this.mask[3]) {
      this.recovery.reset();
      this.peek.reset();
    } else {
      const sideOffset = NVEC[0] + NVEC[1] + NVEC[2];
      const preferred = logits[sideOffset + 1] > logits[sideOffset + 2] ? 1 : 2;
      const move = this.recovery.step(delayed.periph, raw[2], raw[3], preferred);
      const strafe = move || pushing || raw[2] ? 0 : raw[3];
      const pause = this.peek.shouldPause(delayed.periph, pW, strafe, YAW_TABLE[raw[0]], this.delaySteps);
      if (move === "release" || pause) {
        raw[3] = 0;
      } else if (move) {
        raw[2] = move === "advance" ? 1 : 0;
        raw[3] = move === "advance" ? 0 : move;
      }
    }

    // Shift action & movement history (most recent first)
    const K = this.meta.act_hist;
    if (K > 0) {
      this.hist.copyWithin(3, 0, 3 * (K - 1));
      this.hist[0] = YAW_TABLE[raw[0]] / 48.0;
      this.hist[1] = PITCH_TABLE[raw[1]] / 16.0;
      this.hist[2] = raw[4] ? 1.0 : 0.0;
      if (this.meta.move_hist) {
        this.mhist.copyWithin(2, 0, 2 * (K - 1));
        this.mhist[0] = FWD_SIGN[raw[2]];
        this.mhist[1] = SIDE_SIGN[raw[3]];
      }
    }

    return {
      raw,
      dyaw: YAW_TABLE[raw[0]],
      dpitch: PITCH_TABLE[raw[1]],
      fwd: raw[2],
      side: raw[3],
      attack: raw[4] === 1,
      jump: raw[5] === 1,
      duck: raw[6] === 1,
      walk: raw[7] === 1,
      reload: raw[8] === 1,
    };
  }
}
