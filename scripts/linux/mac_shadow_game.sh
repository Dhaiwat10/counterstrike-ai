#!/bin/sh
# A throw-away game dir that runs the Mac's game-dev/ engine WITHOUT writing into game-dev/ (for capture_frames.py
# reference frames while game-dev/ is in use). Copies the engine binaries, cstrike's small files and addons/ (YaPB
# writes logs there); symlinks the big read-only content (maps, models, sounds, wads, valve/ entries, game libraries).
#
#   scripts/linux/mac_shadow_game.sh OUT_DIR [GAME_DEV]
set -eu
OUT=${1:?usage: mac_shadow_game.sh OUT_DIR [GAME_DEV]}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DEV=${2:-$REPO/game-dev}
[ -d "$DEV/cstrike" ] || DEV=$(cd "$(git -C "$REPO" rev-parse --path-format=absolute --git-common-dir)/.." && pwd)/game-dev
DEV=$(cd "$DEV" && pwd -P)
mkdir -p "$OUT/cstrike" "$OUT/valve"
for f in "$DEV"/*; do
  n=$(basename "$f")
  case "$n" in cstrike|valve|*.png|*.log) continue ;; esac
  [ -f "$f" ] && cp -p "$f" "$OUT/$n"
done
for p in "$DEV"/valve/*; do ln -sfn "$p" "$OUT/valve/$(basename "$p")"; done
for p in "$DEV"/cstrike/*; do
  n=$(basename "$p")
  case "$n" in demos_pro|scrshots|logs|*.dem|console_history.txt) continue ;; esac
  if [ "$n" = addons ]; then
    rm -rf "$OUT/cstrike/addons"; cp -Rp "$p" "$OUT/cstrike/addons"; rm -rf "$OUT/cstrike/addons/yapb/data/logs"
  elif [ -f "$p" ] && [ "$(stat -f %z "$p" 2>/dev/null || stat -c %s "$p")" -lt 204800 ]; then
    cp -p "$p" "$OUT/cstrike/$n"
  else
    ln -sfn "$p" "$OUT/cstrike/$n"
  fi
done
echo "shadow game dir ready: $OUT (content from $DEV)"
