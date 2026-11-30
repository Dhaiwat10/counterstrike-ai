#!/usr/bin/env bash
# Copy the Valve game content + local map data from the Mac's game-dev/ to a Linux box (never downloads anything).
#
# Run ON THE MAC (the machine that has game-dev/), from this repo:
#   scripts/linux/sync_content.sh [options] user@box [repo path on the box, default: cs2-ai]
#     --code               also copy this checkout's source (tracked + untracked, minus git-ignored files), so the box
#                          gets exactly the working tree, uncommitted edits and scripts/lethal/ included
#     --checkpoint FILE    also copy FILE (path under checkpoints/, keeps its relative path); repeatable. A resumed run
#                          also needs the files its args point at (e.g. checkpoints/bc_fov80/best.pt for --kl-prior)
#     --game-dev DIR       source game dir (default: <repo>/game-dev, else the main checkout's game-dev/)
#     --dry-run            list what would be sent
#   e.g.  scripts/linux/sync_content.sh --code --checkpoint checkpoints/lethal_l1/last.pt \
#           --checkpoint checkpoints/bc_fov80/best.pt ubuntu@203.0.113.7
#
# Or ON THE LINUX MACHINE when a copy of game-dev/ is already there (e.g. mounted into the container):
#   scripts/linux/sync_content.sh --local /path/to/game-dev [dest game dir, default <repo>/game-linux]
#
# What goes over: game-dev/valve/ and game-dev/cstrike/ (maps incl. aim_map.bsp, models, sounds, sprites, wads, gfx,
# configs, addons/yapb with the navigation graphs incl. aim_map.graph and yapb.cfg with the offline settings), plus
# <repo>/data/arena/ (aim_map_pairs.npz, aim_map_nav.npz, pocket tables) when it exists. Never sent: macOS/Windows
# binaries, the game libraries in cstrike/dlls and cstrike/cl_dlls (build_all.sh builds the Linux ones; Valve's own
# 64-bit cs_amd64.so in game-dev/cstrike/dlls must not replace ours), demos, screenshots, logs. Safe to re-run; it
# never deletes anything on the box. Afterwards liblist.gam is pointed at YaPB for Linux (gamedll_linux).
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
CODE=0; DRY=(); CKPTS=(); LOCAL=""; GAME_DEV=""
while [ $# -gt 0 ]; do
  case "$1" in
    --code) CODE=1; shift ;;
    --checkpoint) CKPTS+=("$2"); shift 2 ;;
    --game-dev) GAME_DEV=$2; shift 2 ;;
    --dry-run) DRY=(-n -v); shift ;;
    --local) LOCAL=$2; shift 2 ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) break ;;
  esac
done

EXCL=$(mktemp)
trap 'rm -f "$EXCL"' EXIT
cat >"$EXCL" <<'EOF'
/xash3d
/xash
/*.dylib
/*.so
/*.dll
/*.png
/*.log
/BUILD_INFO.txt
*.dylib
*.dll
*.exe
/cstrike/dlls/*.so
/cstrike/cl_dlls/*.so
/cstrike/demos_pro/
/cstrike/scrshots/
/cstrike/logs/
/cstrike/addons/yapb/data/logs/
*.dem
/cstrike/fmr_*
/cstrike/console_history.txt
/cstrike/demoheader.tmp
*.bak
.fontcache
.DS_Store
EOF

FIX_LIBLIST=$REPO/scripts/linux/fix_liblist.sh

if [ -n "$LOCAL" ]; then
  DEST=${1:-$REPO/game-linux}
  [ -d "$LOCAL/valve" ] && [ -d "$LOCAL/cstrike" ] || { echo "$LOCAL has no valve/ and cstrike/" >&2; exit 1; }
  mkdir -p "$DEST"
  rsync -a "${DRY[@]}" --exclude-from="$EXCL" "$LOCAL/" "$DEST/"
  [ ${#DRY[@]} -gt 0 ] || sh "$FIX_LIBLIST" "$DEST"
  echo "content copied to $DEST"
  exit 0
fi

HOST=${1:?usage: sync_content.sh [options] user@box [repo path on the box]}
RDIR=${2:-cs2-ai}
if [ -z "$GAME_DEV" ]; then
  GAME_DEV=$REPO/game-dev
  if [ ! -d "$GAME_DEV/cstrike" ]; then  # a git worktree: use the main checkout's game-dev
    MAIN=$(cd "$(git -C "$REPO" rev-parse --path-format=absolute --git-common-dir)/.." && pwd)
    GAME_DEV=$MAIN/game-dev
  fi
fi
GAME_DEV=$(cd "$GAME_DEV" && pwd -P)
[ -d "$GAME_DEV/valve" ] && [ -d "$GAME_DEV/cstrike/maps" ] || { echo "no game content in $GAME_DEV" >&2; exit 1; }
[ -f "$GAME_DEV/cstrike/maps/aim_map.bsp" ] || echo "warning: $GAME_DEV/cstrike/maps/aim_map.bsp missing (aim_map scenarios need it)" >&2

ssh "$HOST" "mkdir -p '$RDIR/game-linux' '$RDIR/data' '$RDIR/checkpoints'"

if [ $CODE = 1 ]; then
  echo "== source tree -> $HOST:$RDIR"
  LIST=$(mktemp)
  ( cd "$REPO" && git ls-files -co --exclude-standard | while IFS= read -r f; do [ -e "$f" ] && printf '%s\n' "$f"; done ) >"$LIST"
  rsync -a "${DRY[@]}" --files-from="$LIST" "$REPO/" "$HOST:$RDIR/"
  rm -f "$LIST"
fi

echo "== game content $GAME_DEV -> $HOST:$RDIR/game-linux"
rsync -a "${DRY[@]}" --stats --exclude-from="$EXCL" "$GAME_DEV/" "$HOST:$RDIR/game-linux/"

DATA=$REPO/data/arena
[ -d "$DATA" ] || DATA=$(dirname "$GAME_DEV")/data/arena
if [ -d "$DATA" ]; then
  echo "== map data $DATA -> $HOST:$RDIR/data/arena"
  rsync -a "${DRY[@]}" "$DATA" "$HOST:$RDIR/data/"
else
  echo "warning: no data/arena/ found (aim_map scenarios need data/arena/aim_map_pairs.npz and aim_map_nav.npz)" >&2
fi

if [ ${#CKPTS[@]} -gt 0 ]; then
  ROOT=$(dirname "$GAME_DEV")
  for c in "${CKPTS[@]}"; do
    case "$c" in /*) src=$c; rel=${c#"$ROOT"/} ;; *) src=$ROOT/$c; [ -e "$src" ] || src=$REPO/$c; rel=$c ;; esac
    echo "== $src -> $HOST:$RDIR/$rel"
    ssh "$HOST" "mkdir -p '$RDIR/$(dirname "$rel")'"
    rsync -a "${DRY[@]}" "$src" "$HOST:$RDIR/$rel"
  done
fi

if [ ${#DRY[@]} -eq 0 ]; then
  ssh "$HOST" sh -s "$RDIR/game-linux" <"$FIX_LIBLIST"
fi
echo "done. On the box: cd $RDIR && scripts/linux/setup_box.sh   (or, if already set up: scripts/linux/smoke_frame.py)"
