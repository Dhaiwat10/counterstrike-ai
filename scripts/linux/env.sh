# Source on the Linux box before running anything:   source scripts/linux/env.sh
# Sets the repo's Python env and the headless rendering mode for cs16env.bridge (docs/LINUX_CLOUD.md).
_cs16_repo=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)
[ -f "$_cs16_repo/.venv/bin/activate" ] && . "$_cs16_repo/.venv/bin/activate"
export PYTHONPATH="$_cs16_repo${PYTHONPATH:+:$PYTHONPATH}"
export CS16_GAME_DIR="${CS16_GAME_DIR:-$_cs16_repo/game-linux}"
# egl = NVIDIA GPU, no X server (preferred). Fallbacks: x11 (with an X server in CS16_DISPLAY/DISPLAY),
# llvmpipe (Mesa CPU GL), soft (engine software renderer). scripts/linux/smoke_frame.py --mode X tests one.
export CS16_HEADLESS="${CS16_HEADLESS:-egl}"
# Keep engine console output while debugging a mode:  export CS16_ENGINE_LOG_DIR=/tmp/cs16-logs
cd "$_cs16_repo" || return
unset _cs16_repo
