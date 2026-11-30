#!/usr/bin/env bash
# Build the whole native stack for Linux (x86_64; aarch64 also works, for the arm64 test container) and lay out
# game-linux/: the same layout as the Mac's game-dev/, minus Valve content (scripts/linux/sync_content.sh adds that).
#
#   scripts/linux/build_all.sh [-j N] [--build-dir DIR] [--out DIR] [--clean]
#
#   -j N          parallel compile jobs (default: JOBS, else nproc)
#   --build-dir   where upstream sources are cloned and built (default: BUILD_DIR, else ~/cs16-build); outside the repo
#   --out         game dir to assemble (default: OUT, else <repo>/game-linux)
#   --clean       wipe the build dirs first (sources are kept, the patch is re-applied)
#
# Pieces (pins: third_party/PINNED.md, cs16-client's submodules pin the rest):
#   xash3d-fwgs  + patches/xash3d-lockstep.patch  -> xash3d, xash, libxash.so, libref_{gl,soft,null}.so, libmenu.so,
#                                                    filesystem_stdio.so (waf, 64-bit: -8)
#   cs16-client  (cmake, XASH_64BIT auto-detected) -> cstrike/cl_dlls/client_<arch>.so, menu_<arch>.so
#     3rdparty/ReGameDLL_CS (XASH_COMPAT)          -> cstrike/dlls/cs_<arch>.so
#     3rdparty/yapb                                -> cstrike/dlls/yapb_<arch>.so
# No cs16-client/ReGameDLL patch is needed natively: patches/cs16-client-wasm.patch and regamedll-wasm.patch only add
# __EMSCRIPTEN__ branches. Nothing is downloaded except these git sources (and YaPB's public graph files, fetched by
# cs16-client's cmake configure step; the graphs actually used come from the Mac's game-dev via sync_content.sh).
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 2)}
BUILD_DIR=${BUILD_DIR:-$HOME/cs16-build}
OUT=${OUT:-$REPO/game-linux}
CLEAN=0
while [ $# -gt 0 ]; do
  case "$1" in
    -j) JOBS=$2; shift 2 ;;
    -j*) JOBS=${1#-j}; shift ;;
    --build-dir) BUILD_DIR=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --clean) CLEAN=1; shift ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

[ "$(uname -s)" = Linux ] || { echo "build_all.sh builds the Linux stack; run it on Linux (or in scripts/linux/Dockerfile)" >&2; exit 1; }
case "$(uname -m)" in
  x86_64|amd64) ARCH=amd64 ;;
  aarch64|arm64) ARCH=arm64 ;;
  *) echo "unsupported CPU $(uname -m)" >&2; exit 1 ;;
esac

pin() {  # commit for a third_party dir from PINNED.md
  grep -E "^\| \`$1\`" "$REPO/third_party/PINNED.md" | grep -oE '[0-9a-f]{40}' | head -1
}
XASH_COMMIT=$(pin xash3d-fwgs)
CS16_COMMIT=$(pin cs16-client)
[ -n "$XASH_COMMIT" ] && [ -n "$CS16_COMMIT" ] || { echo "could not read pins from third_party/PINNED.md" >&2; exit 1; }
REGAMEDLL_FALLBACK_URL=https://github.com/Vladislav4KZ/ReGameDLL_CS   # origin of the Mac checkout's ReGameDLL

mkdir -p "$BUILD_DIR"
LOG=$BUILD_DIR/logs
mkdir -p "$LOG"
say() { printf '\n== %s\n' "$*"; }
run_logged() {  # name cmd...: full output to $LOG/name.log, tail on failure
  local name=$1; shift
  if ! "$@" >"$LOG/$name.log" 2>&1; then
    echo "FAILED: $name ($*); last lines of $LOG/$name.log:" >&2
    tail -40 "$LOG/$name.log" >&2
    exit 1
  fi
}

checkout() {  # url dir commit
  local url=$1 dir=$2 commit=$3
  if [ ! -d "$dir/.git" ]; then
    git clone --quiet "$url" "$dir"
  fi
  git -C "$dir" fetch --quiet origin "$commit" 2>/dev/null || git -C "$dir" fetch --quiet origin
  git -C "$dir" checkout --quiet --force "$commit"
}

# ------------------------------------------------------------------------------------------------ xash3d-fwgs
say "xash3d-fwgs @ ${XASH_COMMIT:0:12} (+ lockstep/bridge patch)"
XSRC=$BUILD_DIR/xash3d-fwgs
checkout https://github.com/FWGS/xash3d-fwgs "$XSRC" "$XASH_COMMIT"
git -C "$XSRC" clean -fdxq -e build      # drops a previously applied patch's new files; build/ kept unless --clean
git -C "$XSRC" submodule sync --quiet --recursive
run_logged xash_submodules git -C "$XSRC" submodule update --init --recursive --force
git -C "$XSRC" apply --whitespace=nowarn "$REPO/patches/xash3d-lockstep.patch"
grep -q CL_BridgeInit "$XSRC/engine/client/cl_bridge.c"
[ $CLEAN = 1 ] && rm -rf "$XSRC/build"

# -8: a 64-bit engine on x86_64 (waf otherwise targets i386 there). Same features as the Mac build (SETUP.md):
# soft + null renderers, dedicated server. --disable-werror: newer distro compilers add warnings the pinned tree
# predates; it changes no code generation.
WAF_ARGS=(-T release --enable-soft --enable-null --enable-dedicated --disable-werror)
[ $ARCH = amd64 ] && WAF_ARGS+=(-8)
( cd "$XSRC" && run_logged xash_configure ./waf configure "${WAF_ARGS[@]}" )
( cd "$XSRC" && run_logged xash_build ./waf build -j"$JOBS" )
XSTAGE=$BUILD_DIR/stage/xash
rm -rf "$XSTAGE"
( cd "$XSRC" && run_logged xash_install ./waf install --destdir="$XSTAGE" )
XBIN=$(dirname "$(find "$XSTAGE" -name libxash.so -print -quit)")
[ -f "$XBIN/xash3d" ] || { echo "waf install produced no xash3d next to libxash.so ($XBIN)" >&2; exit 1; }

# ------------------------------------------------------------------------------------------------ cs16-client
say "cs16-client @ ${CS16_COMMIT:0:12} (client, menu, ReGameDLL_CS, YaPB)"
CSRC=$BUILD_DIR/cs16-client
checkout https://github.com/FWGS/cs16-client "$CSRC" "$CS16_COMMIT"
git -C "$CSRC" submodule sync --quiet --recursive
if ! git -C "$CSRC" submodule update --init --recursive --force >"$LOG/cs16_submodules.log" 2>&1; then
  # the pinned ReGameDLL commit may only exist in the fork the Mac checkout was cloned from
  echo "submodule update failed; retrying ReGameDLL_CS from $REGAMEDLL_FALLBACK_URL" | tee -a "$LOG/cs16_submodules.log"
  git -C "$CSRC" config submodule.3rdparty/ReGameDLL_CS.url "$REGAMEDLL_FALLBACK_URL"
  run_logged cs16_submodules2 git -C "$CSRC" submodule update --init --recursive --force
fi
for s in 3rdparty/ReGameDLL_CS 3rdparty/yapb 3rdparty/mainui_cpp 3rdparty/miniutl; do
  printf '  %-24s %s\n' "$s" "$(git -C "$CSRC/$s" rev-parse HEAD)"
done
CBUILD=$CSRC/build-linux
[ $CLEAN = 1 ] && rm -rf "$CBUILD"
GEN=(); command -v ninja >/dev/null && GEN=(-G Ninja)
run_logged cs16_configure cmake -S "$CSRC" -B "$CBUILD" "${GEN[@]}" -DCMAKE_BUILD_TYPE=Release -DXASH_64BIT=ON
run_logged cs16_build cmake --build "$CBUILD" -j "$JOBS"
CSTAGE=$BUILD_DIR/stage/cs16
rm -rf "$CSTAGE"
run_logged cs16_install cmake --install "$CBUILD" --prefix "$CSTAGE"

# ------------------------------------------------------------------------------------------------ assemble
say "assemble $OUT"
mkdir -p "$OUT/cstrike/cl_dlls" "$OUT/cstrike/dlls" "$OUT/valve"
# engine binaries at the top (like game-dev/); anything the engine installs into valve/ (xash-extras) goes there
for f in "$XBIN"/*; do
  [ -f "$f" ] && cp -p "$f" "$OUT/"
done
[ -d "$XBIN/valve" ] && cp -Rp "$XBIN/valve/." "$OUT/valve/"
cp -Rp "$CSTAGE/cstrike/." "$OUT/cstrike/"

# liblist.gam: load YaPB (which loads ReGameDLL) instead of the game dll directly; the Mac uses gamedll_osx the same way
sh "$REPO/scripts/linux/fix_liblist.sh" "$OUT"

need=(xash3d libxash.so libref_gl.so libref_soft.so filesystem_stdio.so
      "cstrike/cl_dlls/client_$ARCH.so" "cstrike/dlls/cs_$ARCH.so" "cstrike/dlls/yapb_$ARCH.so")
missing=0
for f in "${need[@]}"; do
  [ -e "$OUT/$f" ] || { echo "MISSING: $OUT/$f" >&2; missing=1; }
done
[ $missing = 0 ] || exit 1

{
  echo "built $(date -u +%FT%TZ) on $(uname -srm)"
  echo "xash3d-fwgs $XASH_COMMIT + patches/xash3d-lockstep.patch (md5 $(md5sum "$REPO/patches/xash3d-lockstep.patch" | cut -c1-32))"
  echo "cs16-client $CS16_COMMIT"
  for s in 3rdparty/ReGameDLL_CS 3rdparty/yapb 3rdparty/mainui_cpp; do echo "  $s $(git -C "$CSRC/$s" rev-parse HEAD)"; done
  echo "compiler: $(${CC:-cc} --version | head -1)"
} >"$OUT/BUILD_INFO.txt"

say "done"
file "$OUT/xash3d" "$OUT/libxash.so" "$OUT/cstrike/dlls/cs_$ARCH.so" "$OUT/cstrike/dlls/yapb_$ARCH.so" | sed 's/, BuildID.*//'
if [ ! -f "$OUT/valve/gameinfo.txt" ] || [ ! -f "$OUT/cstrike/liblist.gam" ]; then
  echo
  echo "No Valve content in $OUT yet. From the Mac (the machine with game-dev/), run:"
  echo "  scripts/linux/sync_content.sh <user@this-box> [path of this repo on the box]"
fi
