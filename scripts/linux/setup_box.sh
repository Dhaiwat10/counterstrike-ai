#!/usr/bin/env bash
# From a fresh Ubuntu 22.04/24.04 x86_64 box with an NVIDIA GPU to a working checkout. Run inside the repo checkout
# (copied there with `scripts/linux/sync_content.sh --code user@box` from the Mac, or a git clone):
#
#   scripts/linux/setup_box.sh [-j N] [--skip-apt] [--skip-torch] [--torch cu128]
#
# Steps: system packages -> GPU / EGL checks -> Python 3.12 venv with the repo + a CUDA build of PyTorch ->
# scripts/linux/build_all.sh -> game-dir check -> one headless smoke frame per available mode (when content is there).
# Idempotent: re-run after syncing content to finish the checks.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
JOBS=$(nproc)
APT=1; TORCH_OK=1; TORCH_CUDA=${TORCH_CUDA:-cu128}
while [ $# -gt 0 ]; do
  case "$1" in
    -j) JOBS=$2; shift 2 ;;
    --skip-apt) APT=0; shift ;;
    --skip-torch) TORCH_OK=0; shift ;;
    --torch) TORCH_CUDA=$2; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
say() { printf '\n== %s\n' "$*"; }

# ------------------------------------------------------------------ 1. packages
if [ $APT = 1 ]; then
  say "system packages"
  $SUDO apt-get update -q
  xargs -a scripts/linux/apt-packages.txt $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends
fi

# ------------------------------------------------------------------ 2. GPU + EGL
say "GPU / EGL"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found: no NVIDIA driver visible. Training will fall back to CPU and only the" \
       "llvmpipe/soft render modes can work."
fi
EGL_NV=$(ldconfig -p 2>/dev/null | grep -c 'libEGL_nvidia.so' || true)
if [ "$EGL_NV" -gt 0 ]; then
  echo "libEGL_nvidia present: headless GPU rendering (CS16_HEADLESS=egl) should work"
  if [ ! -e /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]; then
    echo "adding the glvnd vendor file for NVIDIA EGL"
    $SUDO mkdir -p /usr/share/glvnd/egl_vendor.d
    printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n' | \
      $SUDO tee /usr/share/glvnd/egl_vendor.d/10_nvidia.json >/dev/null
  fi
else
  echo "WARNING: libEGL_nvidia.so not found. On a VM install the full driver (e.g. apt install nvidia-driver-550 or"
  echo "  the libnvidia-gl-<version> package matching the driver). In a container (vast.ai, RunPod, ...) the host must"
  echo "  pass the graphics capability: NVIDIA_DRIVER_CAPABILITIES=all (or include 'graphics'). Without it, use"
  echo "  CS16_HEADLESS=soft or llvmpipe (CPU rendering; slower, measure with bench.sh)."
fi
SHM_MB=$(df -m /dev/shm 2>/dev/null | awk 'NR==2{print $4}')
echo "/dev/shm free: ${SHM_MB:-?} MB (engines keep their frame files there; PyTorch workers use it too)"
[ -n "${SHM_MB:-}" ] && [ "$SHM_MB" -lt 2048 ] && echo "WARNING: small /dev/shm; in Docker use --ipc=host or --shm-size=16g"

# ------------------------------------------------------------------ 3. Python
say "Python venv"
PYBIN=""
for c in python3.12 python3.13; do command -v $c >/dev/null && { PYBIN=$(command -v $c); break; }; done
if [ ! -x .venv/bin/python ]; then
  if [ -n "$PYBIN" ]; then
    "$PYBIN" -m venv .venv
  else
    echo "no python3.12 on this system (Ubuntu 22.04 ships 3.10); installing uv to fetch a Python 3.12 build"
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python pip
  fi
fi
.venv/bin/python -m pip install -q --upgrade pip
if [ $TORCH_OK = 1 ]; then
  if ! .venv/bin/python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null; then
    .venv/bin/python -m pip install -q torch --index-url "https://download.pytorch.org/whl/$TORCH_CUDA"
  fi
  .venv/bin/python -m pip install -q -e ".[train]"
  .venv/bin/python - <<'EOF'
import torch
ok = torch.cuda.is_available()
print(f"torch {torch.__version__}  cuda available: {ok}" + (f"  device: {torch.cuda.get_device_name(0)}" if ok else ""))
if ok:
    x = torch.randn(4096, 4096, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = (x @ x).float().sum().item()
    print("bf16 matmul on the GPU: ok")
EOF
else
  .venv/bin/python -m pip install -q -e .
fi

# ------------------------------------------------------------------ 4. build
say "engine + game libraries (build_all.sh -j$JOBS)"
scripts/linux/build_all.sh -j"$JOBS"

# ------------------------------------------------------------------ 5. content + smoke test
say "game dir check"
export PYTHONPATH=$REPO
.venv/bin/python - <<'EOF'
from cs16env.bridge import DEFAULT_GAME_DIR, check_game_dir
m = check_game_dir(DEFAULT_GAME_DIR)
print(f"{DEFAULT_GAME_DIR}: " + ("complete" if not m else "missing " + ", ".join(m)))
EOF
if [ ! -f game-linux/valve/gameinfo.txt ] || [ ! -f game-linux/cstrike/maps/aim_map.bsp ]; then
  echo
  echo "Valve content is not here yet. On the Mac run:"
  echo "  scripts/linux/sync_content.sh <user@this-box> $(basename "$REPO")"
  echo "then re-run: scripts/linux/setup_box.sh --skip-apt"
  exit 0
fi
[ -f data/arena/aim_map_pairs.npz ] || echo "WARNING: data/arena/aim_map_pairs.npz missing (aim arena scenarios need it; sync_content.sh copies data/arena/)"

say "smoke frames (one engine each)"
mkdir -p results/linux_smoke
for mode in egl soft llvmpipe; do
  if [ "$mode" = egl ] && [ "$EGL_NV" -eq 0 ]; then echo "skip egl (no NVIDIA EGL)"; continue; fi
  CS16_ENGINE_LOG_DIR=results/linux_smoke/logs_$mode timeout -s KILL 300 \
    .venv/bin/python scripts/linux/smoke_frame.py --mode "$mode" --map de_dust2 --out "results/linux_smoke/$mode.png" \
    || echo "   mode $mode FAILED (engine output: results/linux_smoke/logs_$mode/)"
done
echo
echo "Done. Next: source scripts/linux/env.sh && scripts/linux/bench.sh   (docs/LINUX_CLOUD.md)"
