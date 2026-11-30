# Training on a rented Linux GPU box

Status: 2026-12-01. Prepared on the Mac, then checked in Linux containers on the Mac (Docker Desktop, Ubuntu 24.04,
native arm64 and emulated x86_64): the build, a headless boot with every render mode, and pixel parity on Mesa all
work. **Nothing has run on an NVIDIA GPU or a real Linux box yet.** Read the "Verified" table before spending money.

The goal: run the game engines and the PPO trainer on one rented Linux x86_64 box with an NVIDIA GPU, instead of the
12-core Mac. Setup on the box should be a script run plus a short check.

## Verified vs untested

| What | State | How |
|---|---|---|
| `cs16env/bridge.py` picks the right paths and names on each platform (`.so`/`.dylib`, `_amd64`/`_arm64`, game dir, frame-file dir, headless mode → argv + env) | **verified (unit test)** | `tests/test_bridge_platform.py`, no engine |
| macOS launch unchanged | **verified** | The test pins the argv. A separate check evaluated the old `bridge.py` argv code against the new `launch_plan()` for 32 config combinations: identical, environment inherited, frame files still in `/tmp`, game dir still `game-dev/` |
| xash3d patch applies to the pinned engine commit | **verified** | `git apply --check` on a clean clone of `e9b94dc` |
| `scripts/linux/cuda-eval-agent.patch` applies | **verified** | `git apply --check`, both against this branch and against the main checkout's working tree (which has uncommitted edits) |
| Content sync sends the right files | **verified (dry run)** | `rsync -n` with the script's exclude list over `game-dev/`: no binaries, demos or logs; includes `aim_map.bsp`, `aim_map.graph`, `yapb.cfg` |
| Capturing Mac reference frames | **verified** | `capture_frames.py` on the Mac (one engine, `nice -n 19`, shadow game dir): 16 frames in `scripts/linux/parity_ref/mac_de_chateau/`. Two Mac captures are bit-identical |
| Linux build compiles (engine, client, menu, ReGameDLL, YaPB) | **verified (container)** | `docker build -f scripts/linux/Dockerfile`, Ubuntu 24.04, gcc 13.3: native **arm64** (100 s, 8 jobs) and emulated **x86_64** (`--platform linux/amd64`, 16 min). The x86_64 build gives x86-64 ELF `xash3d`, `libxash.so`, `client/menu/cs/yapb_amd64.so`. No build fix was needed |
| Headless engine boots a map and returns a frame on Linux | **verified (container)** | `smoke_frame.py` on de_dust2, 640×480, through the bridge: modes `soft` and `llvmpipe` on arm64 and x86_64; `egl` (on Mesa, no GPU) and `x11` (Xvfb) on arm64. Frames look right |
| Game DLL chain on Linux (liblist → YaPB → ReGameDLL) | **verified (container, x86_64)** | The running engine had `yapb_amd64.so`, `cs_amd64.so`, `client_amd64.so`, `menu_amd64.so` mapped from `game-linux/`. `yb add` brought a bot in (2 players connected) |
| Pixel parity of Linux Mesa GL frames with the Mac renderer | **verified (container)** | de_chateau, 16 poses. `llvmpipe` vs Mac GL: mean MAD **0.84** (arm64) / **0.73** (x86_64), worst 1.10. `egl` on Mesa: identical to `llvmpipe`. `soft` vs Mac GL: mean MAD **18.9** (different renderer). Linux captures repeat bit-identically. See step 4 for why not aim_map |
| GPU rendering through EGL on NVIDIA (mode `egl`) | **untested, needs the box** | No NVIDIA GPU here. The same SDL offscreen/EGL code path works on Mesa |
| Pixel parity of NVIDIA frames | **untested, needs the box** | Expected near the Mesa numbers. Run step 4 |
| Real speed (steps/s at 8–64 instances, PPO on CUDA) | **untested, needs the box** | `scripts/linux/bench.sh` measures it. Container speeds below are not representative |

## Expected speed-up: probably much less than 10-15x on a 32-vCPU box

The live Mac run (`lethal_l1`, 12 envs, 640×480) logs about **81 agent steps/s**. Each update (12 × 128 = 1,536 steps)
takes about 8 s of rollout plus **9 s of PPO update on MPS** (`roll_s`, `upd_s` in `checkpoints/lethal_l1/log.jsonl`).
So more than half the wall time is the learner, not the engines. During a sample, the 12 engines averaged only ~28%
CPU each.

On the box:

- **The update scales with the number of envs.** The batch is envs × 128 steps. At 64 envs the update has 5.3× more
  data than now, so its time depends on how much faster the GPU is than the M4 Pro's MPS.
- **Rollout scales with cores**, if the engines really get one core each. One vCPU is usually one hyperthread, about
  half a physical core under full load. A 32-vCPU box is about 16 cores, so expect about 16–24 engines at full speed,
  not 32.
- `train.ppo --overlap-collect` (already in the code, off in the lethal recipe) runs rollout and update at the same
  time. With a fast GPU this is what changes the bound from roll + update to max(roll, update). Benchmark it.

Rough guess, to be replaced by `bench.sh` numbers: 32 vCPU + RTX 4090 → 2–4× the Mac. 10–15× needs about 128+ vCPU and
`--overlap-collect`. **Run `bench.sh` in the first hour of the rental and decide from its table.**

## What to rent

| | Minimum | Better | Why |
|---|---|---|---|
| GPU | RTX 4090 24 GB (or L40S, A6000, RTX 5090) | same | The learner, plus one GL context per engine in mode `egl`. On NVIDIA each context costs very roughly 100–300 MB of VRAM (not measured): 64 engines could take 6–20 GB |
| CPU | 32 vCPU | **64–128 vCPU** | One engine needs about one core at full speed. vCPUs are often hyperthreads |
| RAM | 32 GB | 64 GB | Engines use ~40 MB RSS each on the Mac, workers ~40 MB, the trainer a few GB. The NVIDIA driver adds memory per GL process |
| Disk | 60 GB | 100 GB NVMe | Content ~1 GB, build ~2 GB, venv with CUDA torch ~6 GB, checkpoints |
| OS | Ubuntu 22.04 or 24.04 x86_64 | 24.04 | Python 3.12 is native on 24.04 (22.04: `setup_box.sh` gets 3.12 through `uv`) |
| Driver | NVIDIA ≥ 550 **with the GL/EGL libraries** | | See below. A compute-only install has CUDA but no `libEGL_nvidia.so` |

**Container rentals (vast.ai, RunPod and similar):** the host only mounts the NVIDIA graphics libraries if the container
has the `graphics` driver capability. Set `NVIDIA_DRIVER_CAPABILITIES=all` in the template, or rent a full VM.
`setup_box.sh` checks for `libEGL_nvidia.so` and says so. Without it, mode `egl` cannot work, and `soft`/`llvmpipe`
(CPU rendering) take CPU away from the game logic. Also give the container a big `/dev/shm` (`--ipc=host` or
`--shm-size=16g`): the engines' frame files and PyTorch's worker tensors live there.

## Commands on the box, in order

1. **Prepare the box** (on the box). Ubuntu cloud images usually have these already:

   ```bash
   sudo apt-get update && sudo apt-get install -y rsync git
   ```

2. **Send code, content, map data and checkpoints** (on the Mac, from this repo). `--code` copies the working tree:
   tracked and untracked files, git-ignored ones excluded. So it includes the main session's uncommitted edits and
   `scripts/lethal/`. The checkpoints listed are what the lethal recipe resumes from.

   ```bash
   scripts/linux/sync_content.sh --code \
     --checkpoint checkpoints/lethal_l1/last.pt --checkpoint checkpoints/bc_fov80/best.pt \
     ubuntu@BOX cs2-ai
   ```

   Expected: rsync stats for about 1 GB (game-dev/valve + cstrike without binaries), `data/arena/`, the two
   checkpoints, then a last line `gamedll_linux "dlls/yapb.so"`.

3. **Set up** (on the box, takes about 10–20 min, mostly the build and the torch download):

   ```bash
   cd ~/cs2-ai && scripts/linux/setup_box.sh
   ```

   Expected, in order:
   - your GPU name and driver;
   - `libEGL_nvidia present: headless GPU rendering (CS16_HEADLESS=egl) should work`;
   - `torch 2.x.x+cu128  cuda available: True  device: NVIDIA GeForce RTX 4090` and `bf16 matmul on the GPU: ok`;
   - from `build_all.sh`, a `file` listing of 64-bit x86-64 ELF objects for `xash3d`, `libxash.so`,
     `cs_amd64.so` and `yapb_amd64.so`;
   - `.../game-linux: complete`;
   - one JSON line per render mode (`egl`, `soft`, `llvmpipe`), each with `"ok": true`, a non-trivial `frame_std` and
     its `agent_steps_per_s`. The frames are in `results/linux_smoke/<mode>.png`: look at them.

   Build logs: `~/cs16-build/logs/`. Engine output for a failing mode: `results/linux_smoke/logs_<mode>/`.

4. **Pixel parity with the Mac** (on the box):

   ```bash
   source scripts/linux/env.sh
   python scripts/linux/capture_frames.py --poses scripts/linux/parity_ref/mac_de_chateau/poses.json --out parity/linux_de_chateau
   python scripts/linux/pixel_parity.py scripts/linux/parity_ref/mac_de_chateau parity/linux_de_chateau --out parity/diff_de_chateau
   ```

   Expected: a table of 16 frames with MAD (mean absolute difference, 0–255) and the final JSON with `"ok": true`.
   In the arm64 container, Mesa's GL (`llvmpipe`, and `egl` on Mesa) gave **mean MAD 0.84, worst 1.10**, with at most
   0.35% of pixels off by more than 16. NVIDIA `egl` should land in the same range. `parity/diff_de_chateau/pose_NN.png` shows
   Mac | Linux | difference ×4. The policy was trained on Mac GL frames. If the NVIDIA `egl` frames are far above ~2,
   evaluate the checkpoint on Linux (step 6) before training. `soft` mode gave **mean MAD 18.9**: it is a different
   renderer (8-bit palette, its own mip selection), so a checkpoint trained on Mac GL frames sees different pixels.

   Why de_chateau and not aim_map: aim_map's floor and walls are random-tiling textures (`-0Sand`…`-3Sand`,
   `-0/-1csSandWall`). The renderer picks their variant per surface from a table seeded with `time(NULL)` at every
   engine start (`ref/common/ref_context.c`), so two aim_map captures differ by 3–5 MAD even on the same machine with
   the same renderer. That is not a Linux problem: it also means every training engine already sees a random mix of
   floor and wall variants. de_chateau has no random or animated textures. Two Mac captures, and two Linux captures,
   were bit-identical (MAD 0.0).

5. **Benchmark** (on the box, about 15–30 min). This decides how long to rent:

   ```bash
   source scripts/linux/env.sh
   CKPT=checkpoints/lethal_l1/last.pt TRAIN_CMD=scripts/lethal/train_cmd.sh scripts/linux/bench.sh
   ```

   Expected: one Markdown table, one row per count in 1, 8, 16, 32 and 64 instances. Columns: random-policy agent
   steps/s, per instance, game speed, then PPO training steps/s, rollout and update seconds, and the ratio to the Mac's
   95 steps/s. Raw JSON is in `results/linux_bench/<time>/`. Where the per-instance rate drops sharply, you are out
   of cores. Also try `PPO_ARGS`/`TRAIN_CMD` with `--overlap-collect` (see above).

6. **Evaluate, then train.** Apply the eval patch first:

   ```bash
   git apply scripts/linux/cuda-eval-agent.patch
   ```

   Then run the same commands as on the Mac, after `source scripts/linux/env.sh`. For example:

   ```bash
   scripts/lethal/train_cmd.sh lethal_box1 checkpoints/lethal_l1/last.pt 8 --envs 32
   ```

   Later arguments win, so `--envs N` after the recipe overrides its `--envs 12`.

## What was built

| File | Purpose |
|---|---|
| `scripts/linux/build_all.sh` | Clones the pinned sources into `~/cs16-build` (outside the repo), applies `patches/xash3d-lockstep.patch`, builds for Linux (64-bit, `-j N`) and assembles `game-linux/`. Reads the pins from `third_party/PINNED.md` |
| `scripts/linux/Dockerfile` (+ `Dockerfile.dockerignore`, `apt-packages.txt`) | Ubuntu 24.04 image that runs `build_all.sh`. Optional PyTorch (`--build-arg TORCH=cu128`). Sets `NVIDIA_DRIVER_CAPABILITIES=all` and the glvnd vendor file for NVIDIA EGL. Game content is never in the image |
| `scripts/linux/sync_content.sh` | Mac → box rsync of `game-dev/` content, `data/arena/`, optional code and checkpoints. `--local` copies from a folder already on Linux. Never downloads |
| `scripts/linux/fix_liblist.sh` | Sets `gamedll_linux "dlls/yapb.so"` in `cstrike/liblist.gam`, the Linux twin of the Mac's `gamedll_osx` tweak |
| `scripts/linux/setup_box.sh` | Fresh Ubuntu → packages, GPU/EGL checks, venv + CUDA torch, build, game-dir check, smoke frames |
| `scripts/linux/env.sh` | `source` it on the box: venv, `PYTHONPATH`, `CS16_GAME_DIR`, `CS16_HEADLESS=egl` |
| `scripts/linux/smoke_frame.py` | One engine: boot, load a map, save a frame, time 400 ticks. Works on the Mac too (`--mode native`) |
| `scripts/linux/bench.sh`, `bench_envs.py`, `bench_ppo.py` | The speed table: random policy at N instances, and real `train.ppo` from a checkpoint |
| `scripts/linux/capture_frames.py`, `pixel_parity.py`, `mac_shadow_game.sh` | Fixed-pose frames on both machines and their comparison. The shadow game dir lets the Mac capture without writing into `game-dev/` |
| `scripts/linux/parity_ref/mac_de_chateau/` | 16 Mac GL reference frames, 640×480, de_chateau, spawn origin, 8 yaws × pitch 0/−15, HUD and weapon hidden, with `poses.json` (a map without random-tiling textures, see step 4) |
| `scripts/linux/cuda-eval-agent.patch` | For the main session to apply (the file has uncommitted edits there); see below |
| `cs16env/bridge.py` | Platform-aware; see below |
| `tests/test_bridge_platform.py` | Unit test: `python tests/test_bridge_platform.py` |

## Bridge changes (`cs16env/bridge.py`)

- `platform_layout(system, machine)` gives every platform-specific name: `xash3d`, `libxash.so`/`.dylib`,
  `libref_{gl,soft,null}`, `cstrike/cl_dlls/client_<arch>`, `menu_<arch>`, `cstrike/dlls/cs_<arch>`,
  `yapb_<arch>`, the liblist key, and the temp root. `check_game_dir()` lists missing files.
- `DEFAULT_GAME_DIR`: `$CS16_GAME_DIR` if set; else `game-linux/` on Linux when it exists; else `game-dev/`
  (macOS is unchanged).
- Socket and frame file: `/tmp` on macOS (unchanged). On Linux, `/dev/shm` (tmpfs, so the 640×480 frame written
  every step never reaches a disk), falling back to `/tmp` if `/dev/shm` is small or read-only. `$CS16_TMP_DIR`
  overrides both.
- Headless mode: `EngineConfig.headless` field, or the `CS16_HEADLESS` environment variable when the field is
  `None` (the default). Unset or `""` means the old behaviour: a native hidden window.
- `launch_plan()` builds the argv and environment. On macOS without a headless mode it returns the old argv and
  `None` (inherit the environment), exactly as before. On Linux it adds `LD_LIBRARY_PATH=<game dir>` and
  `SDL_AUDIODRIVER=dummy`, plus the mode's variables.
- `CS16_ENGINE_LOG_DIR` keeps each engine's console output; by default it is still discarded. If the engine exits
  before connecting, the error now includes its exit code.

## Headless rendering

In order of preference. Pick one with `CS16_HEADLESS` (or `EngineConfig.headless`). `smoke_frame.py --mode X` tests one.

| Mode | What it does | Needs | Status |
|---|---|---|---|
| `egl` (a) | GL renderer (same as the Mac). SDL's `offscreen` video driver creates an EGL pbuffer on an EGL device (`EGL_EXT_platform_device`). No X server. `CS16_EGL_DEVICE=N` picks a GPU (SDL reads it as `SDL_HINT_EGL_DEVICE`) | SDL2 ≥ 2.0.16 built with EGL (Ubuntu's is), `libEGL_nvidia.so` + glvnd vendor JSON | Untested on NVIDIA. **Works on Mesa** in the container (same SDL code path, Mesa's software EGL device): boots, frames identical to `llvmpipe` |
| `x11` (b) | GL renderer through an X server you start: `CS16_DISPLAY=:99` or `DISPLAY`. Plain `Xvfb :99` gives Mesa software GL. For GPU GL under X, run a headless NVIDIA Xorg (`sudo nvidia-xconfig --allow-empty-initial-configuration --use-display-device=None --virtual=1920x1080`, then `Xorg :99`) | X server, `xvfb` (installed by the scripts) | **Works with Xvfb** in the container (Mesa GL). NVIDIA Xorg untested |
| `llvmpipe` (c) | GL renderer on Mesa's CPU rasteriser through EGL, no GPU or X. Forces the Mesa EGL vendor and `LP_NUM_THREADS=1` (otherwise each engine starts one thread per core) | `libegl-mesa0`, `libgl1-mesa-dri` | **Works** in the container (arm64, x86_64). Parity with Mac GL: MAD 0.7–0.8. Slow at 640×480 with one thread |
| `soft` (c) | The engine's software renderer (`-ref soft -nopresent`) with SDL's `dummy` driver. No GL at all, works anywhere. On the Mac it was the fastest at 320×240, but it costs CPU per pixel and renders differently from GL (palette) | nothing | **Works** in the container (arm64, x86_64), the fastest CPU mode. Parity with Mac GL: MAD ~19 (different renderer) |

Why the existing Mac flags carry over: the patch's `-hiddenwindow`, `-nohighdpi` and `-nopresent` are plain SDL
calls with no macOS-only code. `+voice_enable 0` stays (no microphone either way). The bridge itself
(`engine/client/cl_bridge.c`) is POSIX (`AF_UNIX` socket, `open` + `ftruncate` + `mmap`), so it compiles as-is on Linux.

## macOS-specific assumptions found (step 1)

- **Library names and suffixes.** `libxash.dylib`, `libref_*.dylib`, `libmenu.dylib`, `filesystem_stdio.dylib`;
  `client_arm64.dylib`, `menu_arm64.dylib`, `cs_arm64.dylib`, `yapb_arm64.dylib`. On Linux x86_64 these become
  `.so` with `_amd64`. The engine's naming rule (`COM_GenerateServerLibraryPath`, `lib_common.c`) turns
  `gamedll_linux "dlls/yapb.so"` into `dlls/yapb_amd64.so`. YaPB then loads `cs_amd64.so` (`yapb/src/engine.cpp`).
- **`cstrike/liblist.gam`** points only `gamedll_osx` at YaPB. Its `gamedll_linux` is still Valve's
  `dlls/cs.so`, which would load the game DLL with no bots. `fix_liblist.sh` changes it.
- **Valve ships its own 64-bit Linux `cs_amd64.so`** (25th-anniversary update) in `game-dev/cstrike/dlls/`.
  It has the same file name as our ReGameDLL build and would silently replace it (losing ReGameDLL cvars like
  `mp_auto_join_team`). `sync_content.sh` never copies `cstrike/dlls/*.so` or `cl_dlls/*.so`.
- **Build flags.** The Mac build used `PKG_CONFIG_PATH=/opt/homebrew/...` with `--sdl-use-pkgconfig` (Homebrew
  SDL2, which is sdl2-compat on SDL3), `-DCMAKE_OSX_DEPLOYMENT_TARGET=13.0 -Wno-error=#warnings` (a libc++
  deprecation `-Werror` in YaPB), and `-j14`. On Linux, waf needs **`-8`**, or it builds a 32-bit engine on x86_64
  (`wscript`: `--64bits`). cs16-client detects 64-bit itself (`LibraryNaming.cmake`), forces `YAPB_64BIT`
  and builds ReGameDLL with `XASH_COMPAT` (64-bit). Without `XASH_COMPAT` it would add `-m32`. The Mac builds were
  native arm64 throughout.
- **Native build patches.** None besides the engine patch. The main checkout's `third_party/cs16-client` has local
  edits, but they are exactly `patches/cs16-client-wasm.patch` and `patches/regamedll-wasm.patch`, all inside
  `__EMSCRIPTEN__` branches (checked with a diff). `third_party/xash3d-fwgs` is no longer on disk; it is cloned from the
  pin.
- **Hidden window.** `-hiddenwindow` creates an SDL window and never shows it; it still needs a window system
  (Cocoa). Linux has none on a server, hence the SDL `offscreen`/`dummy` drivers above. `-offscreen` (place the
  window at −16000) is useless on macOS, and on Linux too (it still needs X).
- **Soft renderer vsync.** The patch defaults `SDL_HINT_RENDER_VSYNC=0` because of the macOS compositor. Harmless on
  Linux.
- **Bridge files** go in `/tmp/cs16b_*/` (`s` = Unix socket, `f` = mmap'd frame file of 64 + 1920×1080×3 bytes).
  On a Linux disk this is a page-cache-backed file with periodic writeback, hence `/dev/shm`. Docker's default
  `/dev/shm` is only 64 MB, so the bridge checks the free space.
- **Case-insensitive filesystem.** APFS is case-insensitive by default; Linux is not. Valve content has mixed-case
  references. Xash3D FWGS's filesystem has its own case-insensitive lookup on Linux, but ReGameDLL and YaPB open some
  files directly. Risk: unverified until a map with bots runs on Linux.
- **Device and Mac-only tools in Python** (step 7). See the next section.

## Running the trainer on CUDA (step 7)

Device selection:

- `train/ppo.py:1411` already does `mps if available, else cuda, else cpu`. **No change needed.** bf16 autocast
  (`ppo.py:1864`, `ppo.py:1884`) works on Ada/Hopper/Blackwell GPUs.
- `train/train_bc.py:85` and `train/actor.py:71` are the same pattern. No change needed.
- `train/eval_agent.py:29,33`: `TorchAgent(device="mps")` falls back to the **CPU** when MPS is missing. That covers
  every evaluator that uses it: `train/duel.py:85`, `train/eval_suite.py:96`, `train/diagnose.py:27`,
  `train/diag_delay.py:183`, `train/probe_turns.py:29`, `scripts/fast_react/eval_react.py:56,111,269`.
  This file is on the main session's do-not-edit list, so the fix is **`scripts/linux/cuda-eval-agent.patch`**:
  "mps" then means MPS → CUDA → CPU, and the Mac is unchanged. Apply with `git apply scripts/linux/cuda-eval-agent.patch`
  (checked against the main checkout's current working tree).
- `cs16env/policy.py:148`: autocast is disabled around the LSTM. That is fine on CUDA, just not faster. No change.
- Not in git (main session's `scripts/lethal/`): `probe_now.py:26` hard-codes `torch.device("mps")` (crashes on
  Linux), and `diag_engage.py:97,146,340` defaults to `"mps"` and passes it on. Both need a `cuda` fallback before
  use on the box. `train_cmd.sh` is portable.

Other Mac-only pieces:

- `pmset` battery checks in `scripts/fast_react/supervisor.py:110` and `scripts/delay_ladder/files.py:45`
  crashed without `pmset`. **Fixed here:** they now report AC power.
- `caffeinate` appears only in usage comments.
- `scripts/fragmovie.py:40` uses `/opt/homebrew/bin/ffmpeg`, and `scripts/make_render_game.sh` uses `stat -f`/`md5 -q`/
  `.dylib`. Both are frag-movie tools only, not needed for training.
- `train/duel.py`'s human client and `scripts/make_demo_dataset.py` still use `game-dev/` directly. Neither is needed
  for training. On the box use `CS16_GAME_DIR` or symlink `game-dev -> game-linux`.

## Binary inventory (step 2)

All Mac binaries are native arm64 (`file`). Upstream and pins:

| Piece | Mac file in `game-dev/` | Upstream | Pinned commit | Linux x86_64 build |
|---|---|---|---|---|
| Engine launcher, engine, dedicated server | `xash3d`, `libxash.dylib`, `xash` | github.com/FWGS/xash3d-fwgs | `e9b94dc1a89bcd8867e2d16b37cd6f1cbd4dbd1c` + `patches/xash3d-lockstep.patch` | waf, `-8`; `xash3d`, `libxash.so`, `xash` |
| Renderers | `libref_gl/soft/null.dylib` | same | same | `libref_gl/soft/null.so` |
| Engine menu, filesystem | `libmenu.dylib`, `filesystem_stdio.dylib` | same (`3rdparty/mainui`, `filesystem/`) | same | `.so` |
| CS client logic | `cstrike/cl_dlls/client_arm64.dylib` | github.com/FWGS/cs16-client | `8ae1ebe2764c016669d381591ea778c7c9e86f51` | cmake; `client_amd64.so` |
| CS menu | `cstrike/cl_dlls/menu_arm64.dylib` | FWGS/mainui_cpp (cs16-client submodule) | `a5bb833cffe7673a0f1417a5f0ac730a275d8948` | `menu_amd64.so` |
| Game logic | `cstrike/dlls/cs_arm64.dylib` | ReGameDLL_CS, cs16-client submodule: `.gitmodules` says github.com/Velaron/ReGameDLL_CS, the Mac checkout's origin is github.com/Vladislav4KZ/ReGameDLL_CS | `52d2ab885aff5974d124382a989e01c22da5f920` (+ cssdk `a09ee09`) | built by cs16-client's cmake with `XASH_COMPAT`; `cs_amd64.so`. `build_all.sh` retries from the Vladislav4KZ fork if the pinned commit is missing from Velaron's |
| Bots | `cstrike/dlls/yapb_arm64.dylib` | github.com/yapb/yapb (cs16-client submodule) | `6444ce3099cdc4a5a4a53bd543011609c59abf5c` (+ linkage `b2a9d90`, ystl `db7f0a6`) | `yapb_amd64.so` |
| MiniUTL | (linked in) | FWGS/MiniUTL | `371731e8b5ee63173e0b8c0cdc0ea2e0851a81da` | |
| Valve binaries in content | `cstrike/dlls/cs.so` (i386), `cs_amd64.so` (Valve x86_64), `mp.dll`, `cs.dylib` (i386), `cl_dlls/client.{so,dll,dylib}` | Steam | – | never synced; unused |

No metamod is used: YaPB loads the game DLL itself (`liblist.gam` → YaPB → `cs_<arch>`). The step 2 "most likely
blocker", a 64-bit Linux ReGameDLL + YaPB, comes down to the cs16-client cmake path the Mac used. That path is made
for it: `XASH_COMPAT` is the 64-bit switch, and FWGS's cs16-client CI builds Linux x86_64. Not compiled here yet.

## Container verification on the Mac

Run 2026-12-01 while training was paused, in Docker Desktop (VM with 12 CPUs, 7.75 GB). Content mounted read-only
from `game-dev/`, never baked into the image.

```bash
# native arm64 (Apple silicon; same scripts, _arm64.so). Add --platform linux/amd64 to both commands for the exact
# target (emulated: the build takes ~16 min instead of ~2)
docker build -f scripts/linux/Dockerfile --build-arg JOBS=8 -t cs16-linux:arm64 .
docker run --rm --cpus 8 --shm-size=1g -v "$(git rev-parse --path-format=absolute --git-common-dir)/../game-dev:/content:ro" \
  cs16-linux:arm64 bash -c 'scripts/linux/sync_content.sh --local /content game-linux \
  && .venv/bin/python scripts/linux/smoke_frame.py --mode soft --out /tmp/f.png \
  && .venv/bin/python scripts/linux/smoke_frame.py --mode llvmpipe --out /tmp/g.png \
  && P=scripts/linux/parity_ref/mac_de_chateau \
  && .venv/bin/python scripts/linux/capture_frames.py --poses $P/poses.json --mode llvmpipe --out /tmp/p \
  && .venv/bin/python scripts/linux/pixel_parity.py $P /tmp/p'
```

Results:

| Check | arm64 (native) | x86_64 (emulated) |
|---|---|---|
| Build (engine, client, menu, ReGameDLL, YaPB) | ok, 100 s | ok, 983 s |
| `soft` boot + frame, de_dust2 640×480 | ok: 232 agent steps/s, boot 0.7 s | ok: 135 steps/s |
| `llvmpipe` boot + frame | ok: 17 steps/s (`LP_NUM_THREADS=1`) | ok: 11 steps/s |
| `egl` on Mesa (no GPU: llvmpipe through an EGL device) | ok: 88 steps/s (llvmpipe with all threads) | not run |
| `x11` with `Xvfb :99` | ok: 16 steps/s | not run |
| Game DLL chain + a YaPB bot | not run | ok |
| Parity vs Mac GL, de_chateau: `llvmpipe` / `soft` | MAD 0.84 / 18.9 | MAD 0.73 / not run |

Steps/s are one engine in a VM, or under emulation: not a guide to the box. They do show the order: `soft` is
cheap, and CPU-rendered GL (`llvmpipe`) costs a lot at 640×480. On a box without NVIDIA EGL, `soft` is the only
CPU mode fast enough for training, and its frames are far from the Mac's.

What failed on the way, now fixed on this branch:

- `check_game_dir()` and the scripts required `valve/gameinfo.txt`. The Steam layout has `valve/liblist.gam` and no
  `gameinfo.txt`, so `smoke_frame.py` stopped with `{"ok": false, "error": "game dir incomplete", "missing":
  ["valve/gameinfo.txt"]}`. They now check `valve/liblist.gam`.
- The first parity run used aim_map and gave MAD 3–5 even between two Linux runs: random-tiling textures (step 4).
  The reference set is now de_chateau, and `capture_frames.py` warns about maps with random-tiling textures.

## Open risks

- SDL2's `offscreen` driver with a **desktop GL** (compatibility profile) context on NVIDIA EGL is the one part
  nobody here has run (the same path works on Mesa's EGL device in the container). If it fails, the fallbacks are, in
  order: `x11` with a headless NVIDIA Xorg (GPU GL), `x11` with Xvfb (Mesa CPU GL; slow), `soft` (fast, but frames far
  from the Mac's).
- VRAM per engine GL context on NVIDIA, with 32–64 contexts on one GPU next to the learner.
- Case-sensitive file lookups in ReGameDLL/YaPB on Linux (see above). de_dust2, de_chateau and YaPB bots on de_dust2
  worked in the container; aim_map and the scenario files were not exercised there.
- Mixed renderer for a Mac-trained policy: if Linux frames differ (pixel parity), check the checkpoint's kill rate on
  Linux before a long run.
