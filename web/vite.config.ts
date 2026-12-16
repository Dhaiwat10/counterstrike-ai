import { resolve } from "node:path";
import { defineConfig } from "vite";

const publicAssets = [
  /^\/engine\/(?:(?:cl_dlls|dlls)\/)?[\w-]+\.wasm$/,
  /^\/api\/r2\/assets\/aim_map_assets\.zip$/,
  /^\/api\/r2\/models\/[\w.-]+\.(?:json|onnx)$/,
  /^\/api\/r2\/ort\/[\d.]+\/[\w.-]+\.(?:mjs|wasm)$/,
];

export default defineConfig({
  server: {
    // Windows can hold a new checkpoint exclusively while it's being copied.
    watch: { ignored: ["**/local-model/**"] },
    // The engine binaries and R2 assets aren't included in a checkout.
    proxy: {
      "^/(api/r2/|engine/)": {
        target: "https://cs.dhaiwat.com",
        changeOrigin: true,
        bypass(req) {
          const path = (req.url ?? "").split("?")[0];
          if (req.method !== "GET" && req.method !== "HEAD") return false;
          if (!publicAssets.some((pattern) => pattern.test(path))) return false;
          // Strip local credentials, custom headers and query strings before forwarding.
          req.url = path;
          req.headers = { accept: "*/*" };
        },
        configure(proxy) {
          proxy.on("proxyRes", (response) => {
            delete response.headers["set-cookie"];
          });
        },
      },
    },
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web", "xash3d-fwgs"],
  },
  build: {
    target: "es2022",
    rollupOptions: {
      input: {
        main: resolve(__dirname, "index.html"),
        bot: resolve(__dirname, "bot.html"),
      },
    },
  },
});
