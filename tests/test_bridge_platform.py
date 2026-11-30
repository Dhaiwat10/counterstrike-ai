"""Platform selection in cs16env.bridge, no engine needed (run: .venv/bin/python tests/test_bridge_platform.py).

Pins two things: on macOS the engine launch is exactly what it always was (same argv, inherited environment, /tmp,
game-dev/), and on Linux the library names, game dir, frame-file location and the headless modes are what
scripts/linux/build_all.sh produces and docs/LINUX_CLOUD.md describes. Also collected by pytest if present.
"""
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cs16env.bridge import (EngineConfig, check_game_dir, default_game_dir, launch_plan,  # noqa: E402
                            platform_layout, resolve_headless, tmp_root)

SOCK, SHM = "/tmp/cs16b_x/s", "/tmp/cs16b_x/f"
CFG = EngineConfig(game_dir=Path("/g"), width=320, height=240)

# the argv EngineBridge built before the platform work (copied from the previous bridge.py, defaults filled in)
HISTORICAL_MAC_ARGV = [
    "./xash3d", "-game", "cstrike", "-windowed", "-nosound", "-nohighdpi",
    "-width", "320", "-height", "240", "-ref", "gl",
    "-bridge", SOCK, "-bridge_shm", SHM,
    "-hiddenwindow",
    "+volume", "0", "+voice_enable", "0", "+sv_lan", "1",
    "+host_framerate", "0.01", "+cl_showfps", "0",
    "+maxplayers", "12",
]


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def test_layout_mac():
    m = platform_layout("Darwin", "arm64")
    assert m.lib_ext == "dylib" and m.arch == "arm64" and m.executable == "xash3d"
    assert m.engine_lib == "libxash.dylib"
    assert m.ref_lib("gl") == "libref_gl.dylib" and m.ref_lib("soft") == "libref_soft.dylib"
    assert m.client_lib == "cstrike/cl_dlls/client_arm64.dylib"          # = game-dev/ on the Mac
    assert m.cs_menu_lib == "cstrike/cl_dlls/menu_arm64.dylib"
    assert m.server_lib == "cstrike/dlls/cs_arm64.dylib"
    assert m.yapb_lib == "cstrike/dlls/yapb_arm64.dylib"
    assert (m.liblist_key, m.liblist_value) == ("gamedll_osx", "dlls/yapb.dylib")
    assert m.tmp_root == "/tmp"


def test_layout_linux():
    for machine in ("x86_64", "AMD64"):
        lx = platform_layout("Linux", machine)
        assert lx.lib_ext == "so" and lx.arch == "amd64" and lx.executable == "xash3d"
        assert lx.engine_lib == "libxash.so" and lx.filesystem_lib == "filesystem_stdio.so"
        assert lx.ref_lib("gl") == "libref_gl.so" and lx.ref_lib("soft") == "libref_soft.so"
        assert lx.client_lib == "cstrike/cl_dlls/client_amd64.so"
        assert lx.cs_menu_lib == "cstrike/cl_dlls/menu_amd64.so"
        assert lx.server_lib == "cstrike/dlls/cs_amd64.so"
        assert lx.yapb_lib == "cstrike/dlls/yapb_amd64.so"
        assert (lx.liblist_key, lx.liblist_value) == ("gamedll_linux", "dlls/yapb.so")
        assert lx.tmp_root == "/dev/shm"
    assert platform_layout("Linux", "aarch64").client_lib == "cstrike/cl_dlls/client_arm64.so"  # arm64 test container
    assert raises(lambda: platform_layout("Windows", "x86_64"))


def test_game_dir():
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d)
        assert default_game_dir("Darwin", {}, repo) == repo / "game-dev"
        assert default_game_dir("Linux", {}, repo) == repo / "game-dev"            # no game-linux/ yet
        (repo / "game-linux").mkdir()
        assert default_game_dir("Linux", {}, repo) == repo / "game-linux"
        assert default_game_dir("Darwin", {}, repo) == repo / "game-dev"           # macOS never looks at game-linux/
        assert default_game_dir("Linux", {"CS16_GAME_DIR": "/x"}, repo) == Path("/x")
        assert default_game_dir("Darwin", {"CS16_GAME_DIR": "/x"}, repo) == Path("/x")
        lx = platform_layout("Linux", "x86_64")
        missing = check_game_dir(repo / "game-linux", lx)
        assert "xash3d" in missing and "cstrike/dlls/yapb_amd64.so" in missing
        for f in lx.required_files():
            p = repo / "game-linux" / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        assert check_game_dir(repo / "game-linux", lx) == []


def test_tmp_root():
    assert tmp_root("Darwin", {}) == "/tmp"
    assert tmp_root("Darwin", {"CS16_TMP_DIR": "/var/x"}) == "/var/x"
    assert tmp_root("Linux", {"CS16_TMP_DIR": "/var/x"}) == "/var/x"
    expect = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else "/tmp"
    if expect == "/dev/shm":
        st = os.statvfs("/dev/shm")
        expect = "/dev/shm" if st.f_bavail * st.f_frsize >= 4 * (64 + 1920 * 1080 * 3) else "/tmp"
    assert tmp_root("Linux", {}) == expect


def test_mac_launch_unchanged():
    args, env = launch_plan(CFG, SOCK, SHM, "Darwin", {})
    assert args == HISTORICAL_MAC_ARGV and env is None
    # CS16_HEADLESS unset or empty: identical; the field overrides the variable
    assert launch_plan(CFG, SOCK, SHM, "Darwin", {"CS16_HEADLESS": ""}) == (HISTORICAL_MAC_ARGV, None)
    assert launch_plan(replace(CFG, headless=""), SOCK, SHM, "Darwin", {"CS16_HEADLESS": "soft"}) == (HISTORICAL_MAC_ARGV, None)
    # other options pass through as before
    a, _ = launch_plan(replace(CFG, renderer="soft", hidden=False, log=True, extra_args=("+map", "x")), SOCK, SHM, "Darwin", {})
    assert a[a.index("-ref") + 1] == "soft" and "-hiddenwindow" not in a and a[-2:] == ["+map", "x"]
    assert a[a.index("-bridge_shm") + 2:a.index("-bridge_shm") + 5] == ["-log", "-dev", "1"]
    # macOS soft headless = soft renderer without presenting, same window system and environment
    a, env = launch_plan(replace(CFG, headless="soft"), SOCK, SHM, "Darwin", {"A": "1"})
    assert a[a.index("-ref") + 1] == "soft" and "-nopresent" in a and env == {"A": "1"}
    for m in ("egl", "x11", "llvmpipe"):
        assert raises(lambda: launch_plan(replace(CFG, headless=m), SOCK, SHM, "Darwin", {}))


def test_linux_modes():
    base = {"PATH": "/usr/bin", "DISPLAY": ":0", "LD_LIBRARY_PATH": "/opt/lib"}
    gd = str(Path("/g").resolve())
    # no headless mode: same argv as macOS, needs a display, engine libs found next to the launcher
    a, env = launch_plan(CFG, SOCK, SHM, "Linux", base)
    assert a == HISTORICAL_MAC_ARGV
    assert env["LD_LIBRARY_PATH"] == gd + ":/opt/lib" and env["DISPLAY"] == ":0" and env["SDL_AUDIODRIVER"] == "dummy"
    assert "SDL_VIDEODRIVER" not in env

    a, env = launch_plan(CFG, SOCK, SHM, "Linux", {**base, "CS16_HEADLESS": "egl", "CS16_EGL_DEVICE": "1"})
    assert a[a.index("-ref") + 1] == "gl" and "-nopresent" not in a
    assert env["SDL_VIDEODRIVER"] == "offscreen" and "DISPLAY" not in env and env["SDL_HINT_EGL_DEVICE"] == "1"
    assert "LIBGL_ALWAYS_SOFTWARE" not in env and "__EGL_VENDOR_LIBRARY_FILENAMES" not in env

    a, env = launch_plan(replace(CFG, renderer="soft", headless="egl"), SOCK, SHM, "Linux", base)
    assert a[a.index("-ref") + 1] == "gl"                                  # GL modes force the GL renderer

    a, env = launch_plan(replace(CFG, headless="llvmpipe"), SOCK, SHM, "Linux", base)
    assert env["SDL_VIDEODRIVER"] == "offscreen" and env["LIBGL_ALWAYS_SOFTWARE"] == "1"
    assert env["__EGL_VENDOR_LIBRARY_FILENAMES"].endswith("50_mesa.json") and env["LP_NUM_THREADS"] == "1"

    a, env = launch_plan(replace(CFG, headless="x11"), SOCK, SHM, "Linux", {**base, "CS16_DISPLAY": ":99"})
    assert env["DISPLAY"] == ":99" and env["SDL_VIDEODRIVER"] == "x11"
    assert raises(lambda: launch_plan(replace(CFG, headless="x11"), SOCK, SHM, "Linux", {"PATH": "/usr/bin"}))

    a, env = launch_plan(CFG, SOCK, SHM, "Linux", {"CS16_HEADLESS": "SOFT"})
    assert a[a.index("-ref") + 1] == "soft" and "-nopresent" in a and env["SDL_VIDEODRIVER"] == "dummy"
    assert env["LD_LIBRARY_PATH"] == gd

    assert raises(lambda: launch_plan(CFG, SOCK, SHM, "Linux", {"CS16_HEADLESS": "vulkan"}))
    assert resolve_headless(replace(CFG, headless=" EGL "), {}) == "egl"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("bridge platform: all checks passed")
