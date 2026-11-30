interface Env {
  MODELS_BUCKET: R2Bucket;
}

export const onRequestGet: PagesFunction<Env> = async (context) => {
  const rawPath = context.params.path;
  const key = Array.isArray(rawPath) ? rawPath.join("/") : String(rawPath || "");
  if (!key || key.includes("..")) {
    return new Response("Invalid key", { status: 400 });
  }

  const obj = await context.env.MODELS_BUCKET.get(key);
  if (!obj) {
    return new Response("Not found", { status: 404 });
  }

  const headers = new Headers();
  obj.writeHttpMetadata(headers);
  headers.set("etag", obj.httpEtag);
  headers.set("Content-Length", String(obj.size));
  headers.set("Cross-Origin-Resource-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  if (key.endsWith("latest.json")) {
    headers.set("Cache-Control", "no-cache, max-age=0");
  } else {
    headers.set("Cache-Control", "public, max-age=31536000, immutable");
  }

  return new Response(obj.body, { headers });
};

export const onRequestHead: PagesFunction<Env> = async (context) => {
  const rawPath = context.params.path;
  const key = Array.isArray(rawPath) ? rawPath.join("/") : String(rawPath || "");
  if (!key || key.includes("..")) return new Response(null, { status: 400 });
  const head = await context.env.MODELS_BUCKET.head(key);
  if (!head) return new Response(null, { status: 404 });
  const headers = new Headers();
  head.writeHttpMetadata(headers);
  headers.set("etag", head.httpEtag);
  headers.set("Content-Length", String(head.size));
  headers.set("Cross-Origin-Resource-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  return new Response(null, { headers });
};
