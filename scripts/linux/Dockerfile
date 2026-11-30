# Build + run image for the Linux port (docs/LINUX_CLOUD.md). Plain Ubuntu LTS; the NVIDIA driver's GL/EGL libraries
# are NOT in the image: the NVIDIA container toolkit mounts them at run time when the container gets the "graphics"
# driver capability (NVIDIA_DRIVER_CAPABILITIES below, or `docker run --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all`).
#
#   build (from the repo root; context excludes game content, see Dockerfile.dockerignore):
#     docker build -f scripts/linux/Dockerfile --build-arg JOBS=8 --build-arg TORCH=cu128 -t cs16-linux .
#   run on a GPU box (content and data mounted from the host, never baked in):
#     docker run --rm -it --gpus all --ipc=host --shm-size=16g \
#       -v $PWD/game-content:/opt/cs2-ai/game-content -v $PWD/data:/opt/cs2-ai/data \
#       -v $PWD/checkpoints:/opt/cs2-ai/checkpoints cs16-linux
#   (inside: scripts/linux/sync_content.sh --local /opt/cs2-ai/game-content, then the smoke test / bench)
#
# TORCH: none (engine-only, what the 2-CPU verification on the Mac used), cpu, or a CUDA wheel tag (cu126, cu128).
FROM ubuntu:24.04

ARG JOBS=2
ARG TORCH=none
ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    PYTHONUNBUFFERED=1

COPY scripts/linux/apt-packages.txt /tmp/apt-packages.txt
RUN apt-get update \
 && xargs -a /tmp/apt-packages.txt apt-get install -y --no-install-recommends \
 && rm -rf /var/lib/apt/lists/*

# glvnd vendor file for NVIDIA's EGL (the library itself, libEGL_nvidia.so.0, is mounted by the container toolkit).
# Harmless without an NVIDIA GPU: glvnd skips a vendor whose library is missing and falls back to Mesa.
RUN mkdir -p /usr/share/glvnd/egl_vendor.d \
 && printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n' \
      > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

WORKDIR /opt/cs2-ai
COPY . /opt/cs2-ai

# engine + game libraries (sources cloned at the pinned commits into /opt/cs16-build)
RUN BUILD_DIR=/opt/cs16-build nice -n 19 scripts/linux/build_all.sh -j"$JOBS"

# Python: the env always, PyTorch only if asked for
RUN python3 -m venv .venv \
 && .venv/bin/pip install --no-cache-dir -q --upgrade pip \
 && if [ "$TORCH" = none ]; then .venv/bin/pip install --no-cache-dir -q -e . ; \
    else .venv/bin/pip install --no-cache-dir -q torch --index-url "https://download.pytorch.org/whl/$TORCH" \
      && .venv/bin/pip install --no-cache-dir -q -e ".[train]" ; fi

ENV PYTHONPATH=/opt/cs2-ai CS16_GAME_DIR=/opt/cs2-ai/game-linux CS16_HEADLESS=egl
CMD ["bash"]
