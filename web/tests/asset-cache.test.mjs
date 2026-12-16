import assert from "node:assert/strict";
import { after, test } from "node:test";
import { zipSync } from "fflate";
import { createServer } from "vite";

const vite = await createServer({
  configFile: false,
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});
after(() => vite.close());

const bytes = new Uint8Array([1, 3, 5]);
const archive = zipSync({ "fixture.txt": bytes });

async function setup(t, storage, fetchResponse) {
  globalThis.window = storage;
  t.after(() => { delete globalThis.window; });
  const requests = t.mock.method(globalThis, "fetch", fetchResponse);
  // Each case needs a fresh in-memory asset cache.
  const { loadGameAssets } = await vite.ssrLoadModule(`/src/assets/assetLoader.ts?case=${encodeURIComponent(t.name)}`);
  return { loadGameAssets, requests };
}

for (const failure of ["blocked", "open", "match", "quota", "quota-stream"]) {
  test(`cache ${failure}: asset loader uses a single download`, async t => {
    const blocked = () => { throw new DOMException("Denied", "SecurityError"); };
    const writes = [];
    const storage = {
      get caches() {
        if (failure === "blocked") blocked();
        return { async open() {
          if (failure === "open") blocked();
          return {
            async match() { if (failure === "match") blocked(); },
            async put(key, response) {
              await response.arrayBuffer();
              writes.push(key);
              throw new DOMException("Full", "QuotaExceededError");
            },
          };
        } };
      },
    };
    const { loadGameAssets, requests } = await setup(t, storage, async () => {
      const headers = failure === "quota-stream" ? { "Content-Length": String(archive.length) } : {};
      return new Response(archive, { headers });
    });
    const files = await loadGameAssets();
    assert.deepEqual(files["fixture.txt"], bytes);
    assert.equal(await loadGameAssets(), files);
    assert.equal(requests.mock.callCount(), 1);
    assert.equal(writes.length, failure.startsWith("quota") ? 1 : 0);
  });
}

test("cached assets skip downloads", async t => {
  const cache = { async match() { return new Response(archive); } };
  const { loadGameAssets, requests } = await setup(t, { caches: { open: async () => cache } }, () => assert.fail());
  assert.deepEqual((await loadGameAssets())["fixture.txt"], bytes);
  assert.equal(requests.mock.callCount(), 0);
});

test("download failures and cancellation still reach the caller", async t => {
  const controller = new AbortController();
  const storage = { caches: { async open() { throw new Error("Denied"); } } };
  const { loadGameAssets, requests } = await setup(t, storage, async () => new Response(null, { status: 503 }));
  await assert.rejects(loadGameAssets(), /503/);
  storage.caches.open = async () => { controller.abort(); throw new Error("Denied"); };
  await assert.rejects(loadGameAssets(undefined, controller.signal), { name: "AbortError" });
  assert.equal(requests.mock.callCount(), 1);
});
