/**
 * Fetches and caches the ready-to-play aim_map asset bundle from Cloudflare R2 (/api/r2/assets/aim_map_assets.zip)
 * in browser Cache Storage, unzips via fflate, and mounts into Emscripten MEMFS.
 */
import { unzipSync } from "fflate";

const ASSETS_URL = "/api/r2/assets/aim_map_assets.zip";
const CACHE_NAME = "cs16-ai-assets-v1";

export type UnzippedFiles = Record<string, Uint8Array>;

let cachedFiles: UnzippedFiles | null = null;

export async function loadGameAssets(
  onProgress?: (msg: string, pct?: number) => void,
  signal?: AbortSignal
): Promise<UnzippedFiles> {
  signal?.throwIfAborted();
  if (cachedFiles) return cachedFiles;

  let zipBuf: ArrayBuffer | null = null;
  if ("caches" in window) {
    const cache = await caches.open(CACHE_NAME);
    const hit = await cache.match(ASSETS_URL);
    signal?.throwIfAborted();
    if (hit) {
      onProgress?.("Loading cached aim_map assets...", 60);
      zipBuf = await hit.arrayBuffer();
    }
  }

  if (!zipBuf) {
    onProgress?.("Downloading aim_map assets (first visit only)...", 5);
    const resp = await fetch(ASSETS_URL, { signal });
    if (!resp.ok) throw new Error(`Failed to fetch game assets (${resp.status})`);
    const total = Number(resp.headers.get("content-length") || 0);
    if (resp.body && total > 0) {
      const reader = resp.body.getReader();
      const chunks: Uint8Array[] = [];
      let received = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          chunks.push(value);
          received += value.length;
          const pct = Math.min(90, Math.round((received / total) * 85) + 5);
          onProgress?.(
            `Downloading aim_map assets: ${(received / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`,
            pct
          );
        }
      }
      const merged = new Uint8Array(received);
      let off = 0;
      for (const c of chunks) {
        merged.set(c, off);
        off += c.length;
      }
      zipBuf = merged.buffer;
      if ("caches" in window) {
        const cache = await caches.open(CACHE_NAME);
        await cache.put(
          ASSETS_URL,
          new Response(merged, { headers: { "Content-Type": "application/zip" } })
        );
      }
    } else {
      zipBuf = await resp.arrayBuffer();
      if ("caches" in window) {
        const cache = await caches.open(CACHE_NAME);
        await cache.put(
          ASSETS_URL,
          new Response(zipBuf.slice(0), { headers: { "Content-Type": "application/zip" } })
        );
      }
    }
  }

  signal?.throwIfAborted();
  onProgress?.("Unpacking game assets into memory...", 92);
  cachedFiles = unzipSync(new Uint8Array(zipBuf));
  onProgress?.("Assets ready.", 100);
  return cachedFiles;
}

/**
 * Mount all unzipped files (valve/... and cstrike/...) into an Emscripten FS rooted at `/rodir`.
 */
export function mountAssetsIntoFS(fs: any, files: UnzippedFiles, root = "/rodir"): void {
  const dirs = new Set<string>();
  const ensureDir = (dir: string) => {
    if (dirs.has(dir)) return;
    const parts = dir.split("/").filter(Boolean);
    let cur = "";
    for (const p of parts) {
      cur += "/" + p;
      if (!dirs.has(cur)) {
        try {
          fs.mkdir(cur);
        } catch {
          // exists
        }
        dirs.add(cur);
      }
    }
  };

  ensureDir(root);
  for (const [relPath, data] of Object.entries(files)) {
    if (!relPath || relPath.endsWith("/")) continue;
    const full = `${root}/${relPath}`;
    const slash = full.lastIndexOf("/");
    if (slash > 0) ensureDir(full.slice(0, slash));
    try {
      fs.writeFile(full, data);
    } catch {
      // ignore read-only duplicates
    }
  }
}
