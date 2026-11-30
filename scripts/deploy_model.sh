#!/usr/bin/env bash
# Export a trained .pt checkpoint to fp16 ONNX, verify parity vs TorchAgent, and upload to Cloudflare R2
# as the live browser challenge model (updates models/latest.json atomically).
#
# Usage:
#   scripts/deploy_model.sh checkpoints/fast_react_best/p2_best_u31800.pt delay160-u31800 [delay_ms]
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "Usage: $0 <checkpoint.pt> <version_tag> [delay_ms=160]" >&2
  exit 1
fi

CKPT="$1"
VER="$2"
DELAY_MS="${3:-160}"
BUCKET="${R2_BUCKET:-cs16-ai-models}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

ONNX="$TMP/${VER}.onnx"
META="$TMP/${VER}.meta.json"
LATEST="$TMP/latest.json"

echo "[1/4] Exporting $CKPT -> $ONNX (fp16)..."
PYTHONPATH="$ROOT" "$PY" scripts/export_onnx.py \
  --ckpt "$CKPT" --out "$ONNX" --version "$VER" --delay-ms "$DELAY_MS" --quantize fp16

echo "[2/4] Verifying ONNX parity against TorchAgent..."
PYTHONPATH="$ROOT" "$PY" tests/test_onnx_parity.py \
  --ckpt "$CKPT" --onnx "$ONNX" --steps 120 --min-match 0.99

echo "[3/4] Uploading ${VER}.onnx + ${VER}.meta.json to R2 bucket '$BUCKET'..."
npx wrangler r2 object put "${BUCKET}/models/${VER}.onnx" \
  --file "$ONNX" --content-type "application/octet-stream" --remote
npx wrangler r2 object put "${BUCKET}/models/${VER}.meta.json" \
  --file "$META" --content-type "application/json" --remote

echo "[4/4] Updating models/latest.json on R2..."
cp "$META" "$LATEST"
npx wrangler r2 object put "${BUCKET}/models/latest.json" \
  --file "$LATEST" --content-type "application/json" --remote

echo "DONE: Model '$VER' is now live on R2 (${BUCKET}/models/latest.json)."
