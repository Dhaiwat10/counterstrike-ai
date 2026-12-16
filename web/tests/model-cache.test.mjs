import assert from "node:assert/strict";
import { after, test } from "node:test";
import { createServer } from "vite";

const vite = await createServer({
  configFile: false,
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});
after(() => vite.close());

const { PolicyRunner } = await vite.ssrLoadModule("/src/bot/policyRunner.ts");
const model = () => PolicyRunner.prototype.fetchCachedModel("/test.onnx", "abc");
const bytes = new Uint8Array([1, 3, 5]);

for (const failure of ["blocked", "open", "match", "quota"]) {
  test('Model download tolerates cache ' + failure + ' failure', async t => {
    const fail = () => { throw new DOMException("Unavailable", "SecurityError"); };
    globalThis.window = {
      get caches() {
        if (failure === "blocked") fail();
        return { async open() {
          if (failure === "open") fail();
          return {
            async match() { if (failure === "match") fail(); },
            async put(key, response) {
              await response.arrayBuffer();
              throw new DOMException("Full", "QuotaExceededError");
            },
          };
        } };
      },
    };
    t.after(() => { delete globalThis.window; });
    const requests = t.mock.method(globalThis, "fetch", async () => new Response(bytes));
    assert.deepEqual(new Uint8Array(await model()), bytes);
    assert.equal(requests.mock.callCount(), 1);
  });
}

test("model cache keys include the checksum and misses still surface HTTP failures", async t => {
  const cache = { async match(key) { if (key === "/test.onnx?sha=abc") return new Response(bytes); } };
  globalThis.window = { caches: { open: async () => cache } };
  t.after(() => { delete globalThis.window; });
  const requests = t.mock.method(globalThis, "fetch", async () => new Response(null, { status: 503 }));
  assert.deepEqual(new Uint8Array(await model()), bytes);
  assert.equal(requests.mock.callCount(), 0);
  await assert.rejects(PolicyRunner.prototype.fetchCachedModel("/test.onnx", "changed"), /503/);
  assert.equal(requests.mock.callCount(), 1);
});
