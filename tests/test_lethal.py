"""Unit tests for the lethal-phase additions (no engine required).

Run: PYTHONPATH=$PWD .venv/bin/python tests/test_lethal.py
"""
from __future__ import annotations

import collections
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs16env.env import CS16Env, YAW_TABLE  # noqa: E402
from cs16env.peeker import StrafeShooter  # noqa: E402
from cs16env.policy import NVEC  # noqa: E402
from train.ppo import N_LABELS, teacher_loss_soft  # noqa: E402


def _env_with_queue(world_yaws, world_pitch=0.0, dist=500.0, view=(0.0, 0.0)):
    """A CS16Env shell (no engine) whose label queue holds the enemy's bearing at consecutive steps."""
    env = CS16Env.__new__(CS16Env)
    env.teacher_present, env.teacher_lead, env.teacher_dz = True, 0.0, 0.0
    env.fire_rule, env._since_shot, env._burst = "tap", 99, 0
    q = collections.deque(maxlen=5)
    for wy in world_yaws:  # [yaw err, pitch err, in view, world yaw, world pitch, valid, dist]
        q.append(np.array([wy - view[1], world_pitch - view[0], 1.0, wy, world_pitch, 1.0, dist], np.float32))
    env._aux_queue = q
    env._me = lambda s: SimpleNamespace(alive=True)
    return env, SimpleNamespace(viewangles=(view[0], view[1], 0.0))


def test_teacher_lead_and_dz():
    env, s = _env_with_queue([10.0, 11.0, 12.0])  # the enemy's bearing moves +1 deg per step
    base = env._aux_ext(s)
    assert abs(base[6] - 12.0) < 1e-4 and abs(base[7]) < 1e-4, base
    env.teacher_lead = 1.0
    lead = env._aux_ext(s)
    assert abs(lead[6] - 13.0) < 1e-4, f"lead 1 step: wanted 13 deg, got {lead[6]}"
    assert lead[3] == int(np.argmin(np.abs(YAW_TABLE - 13.0)))
    env.teacher_lead = 2.0
    assert abs(env._aux_ext(s)[6] - 14.0) < 1e-4
    # a jump of the bearing (teleport between rounds, leash) is not a velocity
    env2, s2 = _env_with_queue([10.0, 11.0, 40.0])
    env2.teacher_lead = 1.0
    assert abs(env2._aux_ext(s2)[6] - 40.0) < 1e-4
    # aim above the chest point: view pitch up (negative) by atan(dz / dist)
    env.teacher_lead, env.teacher_dz = 0.0, 7.0
    up = env._aux_ext(s)
    assert abs(up[7] + math.degrees(math.atan2(7.0, 500.0))) < 1e-4, up[7]
    # without --teacher-present the old delayed label is untouched by the lead
    env.teacher_present, env.teacher_lead, env.teacher_dz = False, 1.0, 0.0
    assert abs(env._aux_ext(s)[6] - 10.0) < 1e-4
    print("[PASS] teacher lead / aim height")


def test_strafe_shooter_only_fires_standing():
    rng = np.random.default_rng(0)
    sh = StrafeShooter(np.zeros(3), 0.0, rng, difficulty=2)
    chest = np.array([500.0, 0.0, -7.0])
    fired_moving = fired_standing = 0
    t_first = None
    for k in range(400):  # 4 s of engine ticks
        standing = (k // 50) % 2 == 1
        _, _, fire = sh.tick(0.01, np.array([0.0, 30.0 * math.sin(k / 20.0), 0.0]), chest, can_fire=standing)
        fired_moving += int(fire and not standing)
        fired_standing += int(fire and standing)
        if fire and t_first is None:
            t_first = sh.t
    assert fired_moving == 0, "the strafing shooter fired while moving"
    assert fired_standing > 0, "the strafing shooter never fired"
    assert t_first >= StrafeShooter.REACT[2][0], f"fired before its reaction time ({t_first})"
    e0 = sh.aim_off
    sh.new_error()
    assert sh.aim_off != e0
    print(f"[PASS] strafing shooter: {fired_standing} firing ticks, all while standing, first at {t_first:.2f} s")


def test_teacher_mid_mult():
    torch.manual_seed(0)
    lg = torch.randn(1, 3, sum(NVEC))
    lab = torch.zeros(1, 3, N_LABELS)
    lab[..., 12] = 1.0                       # valid
    lab[0, :, 9] = torch.tensor([0.5, 6.0, 30.0])  # wanted yaw turn: near, mid, far
    for t in range(3):
        lab[0, t, 6] = int(np.argmin(np.abs(YAW_TABLE - float(lab[0, t, 9]))))
        lab[0, t, 7] = NVEC[1] // 2
    l0, _ = teacher_loss_soft(lg, lab, fire_head=False)
    l1, _ = teacher_loss_soft(lg, lab, fire_head=False, near_mult=1.0, near_deg=2.0, mid_mult=5.0, mid_deg=12.0)
    only_mid = lab.clone()
    only_mid[0, 0, 12] = only_mid[0, 2, 12] = 0.0
    lm, _ = teacher_loss_soft(lg, only_mid, fire_head=False)
    assert abs((l1 - l0).item() - 4.0 * lm.item() / 3.0) < 1e-4, (l0.item(), l1.item(), lm.item())
    print("[PASS] teacher mid-band weighting")


def test_kill_speed_bonus_formula():
    # the same expression CS16Env.step uses
    def bonus(b, w, t):
        return b * max(0.0, 1.0 - max(0.0, t) / w)
    assert bonus(0.5, 2.5, 0.0) == 0.5 and bonus(0.5, 2.5, 2.5) == 0.0 and bonus(0.5, 2.5, 9.0) == 0.0
    assert abs(bonus(0.5, 2.5, 1.25) - 0.25) < 1e-9
    src = (ROOT / "cs16env/env.py").read_text()
    assert "self.kill_speed_bonus * max(0.0, 1.0 - max(0.0, s.time - t_ref_k) / self.kill_speed_window)" in src
    print("[PASS] kill-speed bonus")


def test_peeker_jiggle_stays_in_area():
    from cs16env.nav import MAP_SPAWNS, NavGraph
    from cs16env.peeker import Peeker
    p = ROOT / "data/arena/aim_map_nav.npz"
    if not p.exists():
        print("[SKIP] peeker jiggle (no navigation graph on this machine)")
        return
    g = NavGraph.load(str(p))
    L = MAP_SPAWNS["aim_map"]["CT"]
    rng = np.random.default_rng(3)
    pk = Peeker(g, L["line_y"], L["toward"], rng, difficulty=0, jiggle=1.0)
    me = np.array(MAP_SPAWNS["aim_map"]["T"]["pts"][0], np.float64)
    pk.reset(me)
    jig_ticks = moved = 0
    for k in range(6000):  # 60 s; tick() asserts the body never crosses its cover line
        prev = pk.pos.copy()
        pk.tick(0.01, me, me + (0, 0, 10.0), los=False)
        if pk.phase == "hold" and pk.jig is not None:
            jig_ticks += 1
            moved += int(np.linalg.norm(pk.pos - prev) > 1e-6)
            assert np.linalg.norm(pk.pos - prev) <= 2.6, "jiggle faster than a player runs"
    assert jig_ticks > 0 and moved > 0.8 * jig_ticks, (jig_ticks, moved)
    print(f"[PASS] peeker jiggle: {jig_ticks} jiggling ticks, behind its line throughout")


if __name__ == "__main__":
    test_teacher_lead_and_dz()
    test_strafe_shooter_only_fires_standing()
    test_teacher_mid_mult()
    test_kill_speed_bonus_formula()
    test_peeker_jiggle_stays_in_area()
    print("ALL LETHAL UNIT TESTS PASSED")


def test_fovea_stack_resume_parity():
    """--fovea-stack 2 on resume: zero weights for the previous-frame channels -> identical outputs at the start."""
    from cs16env.policy import Policy
    from train.ppo import build_resumed_policy
    torch.manual_seed(1)
    m = Policy(in_hw=(24, 32), chans=(4, 4, 4), fovea=16, act_hist=4, aux_now=True)
    ck = dict(model=m.state_dict(), args=dict(hw=[24, 32], chans=[4, 4, 4], fovea=16, act_hist=4))
    old = build_resumed_policy(ck).eval()
    new = build_resumed_policy(ck, fovea_stack=2, vel=1.0).eval()
    assert new.fovea_stack == 2 and new.fcnn[0].conv.weight.shape[1] == 6 and hasattr(new, "vel")
    frames = torch.randint(0, 255, (2, 3, 24, 32, 3), dtype=torch.uint8)
    fov = torch.randint(0, 255, (2, 3, 16, 16, 3), dtype=torch.uint8)
    prev = torch.randint(0, 255, (2, 3, 16, 16, 3), dtype=torch.uint8)
    hist = torch.randn(2, 3, 12)
    with torch.no_grad():
        a, va, _ = old(frames, fovea=fov, hist=hist)
        b, vb, _ = new(frames, fovea=torch.cat([fov, prev], -1), hist=hist)
    assert torch.allclose(a, b, atol=1e-6) and torch.allclose(va, vb, atol=1e-6), (a - b).abs().max()
    # and a checkpoint saved from the stacked model resumes as stacked without the flag
    ck2 = dict(model=new.state_dict(), args=dict(hw=[24, 32], chans=[4, 4, 4], fovea=16, act_hist=4, fovea_stack=2))
    again = build_resumed_policy(ck2).eval()
    assert again.fovea_stack == 2 and hasattr(again, "vel")
    print("[PASS] fovea stack: zero-init resume parity")


def test_vel_labels():
    env, s = _env_with_queue([10.0, 11.0, 12.5])
    env.delay_steps, env._ep_start = 1, 5.0
    q_all = list(env._aux_queue)
    env._aux_queue = collections.deque(q_all[:1], maxlen=5)
    v = env._vel_now(s)
    assert v[2] == 0 and v[5] == 0
    env._aux_queue.append(q_all[1])
    v = env._vel_now(s)
    assert abs(v[0] - 1.0) < 1e-5 and v[2] == 1 and v[5] == 0
    env._aux_queue.append(q_all[2])
    v = env._vel_now(s)   # now: 12.5 - 11 = 1.5; in the frame seen 1 step late: 11 - 10 = 1.0
    assert abs(v[0] - 1.5) < 1e-5 and v[2] == 1 and abs(v[3] - 1.0) < 1e-5 and v[5] == 1, v
    env._ep_start = 9.0   # a new round forgets the old bearings
    v = env._vel_now(s)
    assert v[2] == 0 and v[5] == 0
    print("[PASS] velocity labels (present + seen frame)")


if __name__ == "__main__":
    test_fovea_stack_resume_parity()
    test_vel_labels()


def test_teacher_fire_pos_only():
    torch.manual_seed(0)
    lg = torch.zeros(1, 4, sum(NVEC))
    lab = torch.zeros(1, 4, N_LABELS)
    lab[..., 12] = 1.0
    lab[0, :, 11] = torch.tensor([1.0, 0.0, 0.0, 1.0])     # the teacher fires on steps 0 and 3
    for t in range(4):
        lab[0, t, 6], lab[0, t, 7] = NVEC[0] // 2, NVEC[1] // 2
    ia = sum(NVEC[:4])                                     # attack head logits: [hold, fire]
    lg[0, :, ia + 1] = torch.tensor([-2.0, -2.0, 3.0, 3.0])  # P(fire) low on steps 0-1, high on 2-3
    lg.requires_grad_(True)
    out = []
    teacher_loss_soft(lg, lab, fire_head=False, fire_out=out, fire_pos_only=True)
    out[0].backward()
    g = lg.grad[0, :, ia + 1]
    assert g[0] < 0 and g[3] < 0, "fire steps must push P(fire) up"
    assert g[1] == 0 and g[2] == 0, "the teacher's hold-fire steps must not touch the fire head"
    both = []
    teacher_loss_soft(lg.detach(), lab, fire_head=False, fire_out=both)
    assert abs(out[0].item() - both[0].item()) > 1e-3     # (the two-sided loss also counts steps 1 and 2)
    print("[PASS] positive-only fire teacher")


if __name__ == "__main__":
    test_teacher_fire_pos_only()
