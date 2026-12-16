import assert from "node:assert/strict";
import { createServer as createHttpServer } from "node:http";
import { after, before, test } from "node:test";
import { createServer, loadConfigFromFile } from "vite";

let vite, origin;
const requests = [];
const upstream = createHttpServer((req, res) => {
  requests.push({ path: req.url, headers: req.headers });
  res.setHeader("Set-Cookie", "dummy=1");
  res.end("fixture");
});

before(async () => {
  await new Promise(resolve => upstream.listen(0, "127.0.0.1", resolve));
  const { config } = await loadConfigFromFile({ command: "serve", mode: "test" });
  for (const proxy of Object.values(config.server.proxy)) {
    proxy.target = "http://127.0.0.1:" + upstream.address().port;
  }
  vite = await createServer({
    ...config, configFile: false, logLevel: "error",
    server: { ...config.server, host: "127.0.0.1", hmr: false, watch: null, port: 0 },
  });
  await vite.listen();
  origin = "http://127.0.0.1:" + vite.httpServer.address().port;
});

after(async () => {
  await vite?.close();
  upstream.close();
});

test("proxy forwards only asset reads, without credentials or tracking parameters", async () => {
  for (const path of ["/engine/xash.wasm", "/api/r2/models/latest.json", "/api/r2/ort/1.31.1/runtime.mjs"]) {
    const res = await fetch(origin + path + "?import", {
      headers: { Cookie: "dummy=1", Authorization: "dummy", "X-Private": "dummy" },
    });
    assert.equal(await res.text(), "fixture");
    assert.equal(res.headers.has("set-cookie"), false);
    const sent = requests.at(-1);
    assert.equal(sent.path, path);
    for (const name of ["cookie", "authorization", "x-private"]) assert.equal(sent.headers[name], undefined);
  }
  const count = requests.length;
  assert.equal((await fetch(origin + "/api/r2/models/latest.json", { method: "POST" })).status, 404);
  assert.equal((await fetch(origin + "/api/r2/other/data.json")).status, 404);
  assert.equal(requests.length, count);
});
