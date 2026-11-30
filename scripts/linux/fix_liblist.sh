#!/bin/sh
# Point cstrike/liblist.gam's Linux game library at YaPB (which then loads ReGameDLL's cs_<arch>.so), as the Mac's
# game-dev/ does with gamedll_osx. Idempotent; keeps the original as liblist.gam.valve.
#   scripts/linux/fix_liblist.sh GAME_DIR        (remote: ssh HOST sh -s GAME_DIR < scripts/linux/fix_liblist.sh)
set -eu
f="${1:?usage: fix_liblist.sh GAME_DIR}/cstrike/liblist.gam"
[ -f "$f" ] || { echo "no $f yet (content not synced)"; exit 0; }
[ -f "$f.valve" ] || cp -p "$f" "$f.valve"
if grep -q '^gamedll_linux' "$f"; then
  sed -i 's|^gamedll_linux.*|gamedll_linux "dlls/yapb.so"|' "$f"
else
  printf 'gamedll_linux "dlls/yapb.so"\n' >>"$f"
fi
grep '^gamedll_linux' "$f"
