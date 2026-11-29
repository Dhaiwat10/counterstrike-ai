"""Unit tests for the fast-reaction 160 ms upgrades (no engine required).

Run: PYTHONPATH=$PWD .venv/bin/python tests/test_fast_react.py
"""
from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs16env.env import CS16Env, PRIV_DIM  # noqa: E402
from cs16env.policy import NVEC, Policy  # noqa: E402
from train.eval_agent import TorchAgent  # noqa: E402
from train.ppo import (  # noqa: E402
    FWD_SIGN,
    N_LABELS,
    SIDE_SIGN,
    Collector,
    build_optimizer,
    build_resumed_policy,
    game_sides,
    parse_duel_diff_mix,
    seq_forward,
    worker_duel_diffs,
)

REAL_CKPT = ROOT / "checkpoints/from_macbook_2026-11-18/delay_best/delay160_passed_update29800.pt"


def _make_synthetic_ckpt():
    torch.manual_seed(0)
    m = Policy(in_hw=(24, 32), chans=(4, 4, 4), fovea=16,
               act_hist=4, aux_now=True, selfloc=True, startend=True)
    opt = build_optimizer(m, lr=3e-5)
    # Run one dummy step so Adam state is populated
    frames = torch.randint(0, 255, (2, 3, 24, 32, 3), dtype=torch.uint8)
    fov = torch.randint(0, 255, (2, 3, 16, 16, 3), dtype=torch.uint8)
    hist = torch.randn(2, 3, 12)
    lg, v, _ = m(frames, fovea=fov, hist=hist)
    (lg.pow(2).mean() + v.pow(2).mean() + m.aux(torch.randn(2, 3, 512)).pow(2).mean()
     + m.aux_now(torch.randn(2, 3, 512)).pow(2).mean()
     + m.selfloc(torch.randn(2, 3, 512)).pow(2).mean()
     + m.startend(torch.randn(2, 3, 512)).pow(2).mean()).backward()
    opt.step()
    return dict(
        model=m.state_dict(),
        opt=opt.state_dict(),
        args=dict(hw=[24, 32], chans=[4, 4, 4], fovea=16, res=[640, 480], act_hist=4,
                  active_heads=["yaw", "pitch", "attack", "fwd", "side"]),
        update=100,
    )


def test_1_zero_init_resume_parity():
    ck = torch.load(REAL_CKPT, map_location="cpu") if REAL_CKPT.exists() else _make_synthetic_ckpt()
    ra = ck["args"]
    hw, fov, K = tuple(ra["hw"]), int(ra["fovea"]), int(ra["act_hist"])
    m_old = build_resumed_policy(ck).eval()
    m_new = build_resumed_policy(ck, move_hist=True, priv_dim=PRIV_DIM).eval()

    torch.manual_seed(42)
    frames = torch.randint(0, 255, (2, 4, *hw, 3), dtype=torch.uint8)
    fovea = torch.randint(0, 255, (2, 4, fov, fov, 3), dtype=torch.uint8)
    hist = torch.randn(2, 4, 3 * K)
    mhist = torch.randn(2, 4, 2 * K)
    priv = torch.randn(2, 4, PRIV_DIM)
    starts = torch.zeros(2, 4)
    st = m_old.initial_state(2, torch.device("cpu"))

    with torch.no_grad():
        lg0, v0, _ = m_old(frames, st, fovea=fovea, hist=hist)
        lg1, v1, _ = m_new(frames, st, fovea=fovea, hist=hist, mhist=mhist, priv=priv)
        assert torch.equal(lg0, lg1), f"actor logits changed on resume: {(lg0 - lg1).abs().max()}"
        assert torch.equal(v0, v1), f"value changed on resume: {(v0 - v1).abs().max()}"

        slg0, sv0, _ = seq_forward(m_old, frames, fovea, st, starts, hist=hist)
        slg1, sv1, _ = seq_forward(m_new, frames, fovea, st, starts, hist=hist, mhist=mhist, priv=priv)
        assert torch.equal(slg0, slg1) and torch.equal(sv0, sv1)
    print(f"[PASS] 1. zero-init resume parity ({'real 29800 ckpt' if REAL_CKPT.exists() else 'synthetic'})")


def test_2_actor_fairness_isolation():
    torch.manual_seed(7)
    m = Policy(in_hw=(24, 32), chans=(4, 4, 4), hidden=32, fovea=16, fovea_chans=(4, 4, 4),
               act_hist=4, move_hist=True, priv_dim=PRIV_DIM)
    # Give priv_val non-zero weights so priv actually affects V(s)
    torch.nn.init.normal_(m.priv_val[-1].weight, std=0.2)
    torch.nn.init.normal_(m.priv_val[-1].bias, std=0.1)

    frames = torch.randint(0, 255, (2, 5, 24, 32, 3), dtype=torch.uint8)
    fov = torch.randint(0, 255, (2, 5, 16, 16, 3), dtype=torch.uint8)
    hist = torch.randn(2, 5, 12)
    mhist = torch.randn(2, 5, 8)
    priv1 = torch.randn(2, 5, PRIV_DIM)
    priv2 = torch.randn(2, 5, PRIV_DIM) * 5.0 + 1.0
    starts = torch.zeros(2, 5)
    st = m.initial_state(2, torch.device("cpu"))
    ret = torch.randn(2, 5)

    # Check forward & gradient isolation on two identical copies
    m1, m2 = copy.deepcopy(m), copy.deepcopy(m)
    lg1, v1, _ = seq_forward(m1, frames, fov, st, starts, hist=hist, mhist=mhist, priv=priv1)
    lg2, v2, _ = seq_forward(m2, frames, fov, st, starts, hist=hist, mhist=mhist, priv=priv2)
    assert torch.equal(lg1, lg2), "actor logits depended on priv!"
    assert (v1 - v2).abs().max().item() > 1e-2, "priv had no effect on value!"

    # Backprop through value loss ONLY: check whether priv leaks into CNN/LSTM/heads!
    # Wait: v = self.value(h) + self.priv_val(cat([h.detach(), priv])).
    # Note that d(0.5*(v - ret)^2)/dh = (v - ret) * d(self.value(h))/dh, which scales by (v - ret),
    # whereas d(v)/dh = d(self.value(h))/dh is 100% independent of priv!
    # Verify both: (a) dv/dh has zero dependence on priv, and (b) d(priv_val_out)/dh == 0 identically.
    m1.zero_grad(); m2.zero_grad()
    v1.sum().backward()
    v2.sum().backward()
    for (n, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        if n.startswith("priv_val."):
            assert p1.grad is not None and p1.grad.abs().sum().item() > 0
            continue
        if p1.grad is None and p2.grad is None:
            continue
        diff = (p1.grad - p2.grad).abs().max().item()
        assert diff == 0.0, f"priv leaked gradient into {n}: diff={diff}"
    print("[PASS] 2. actor fairness isolation (logits & dV/dtheta_actor strictly independent of priv)")


def test_3_optimizer_and_warmup():
    ck = _make_synthetic_ckpt()
    m = build_resumed_policy(ck, move_hist=True, priv_dim=PRIV_DIM)
    opt = build_optimizer(m, lr=3e-5, resume=ck, hist_lr_mult=5.0, priv_lr_mult=3.0)
    groups = {g["name"]: g for g in opt.param_groups}
    assert set(groups) == {"main", "hist", "aux_now", "move_hist", "priv_critic"}
    assert abs(groups["main"]["lr"] - 3e-5) < 1e-12
    assert abs(groups["hist"]["lr"] - 1.5e-4) < 1e-12
    assert abs(groups["move_hist"]["lr"] - 1.5e-4) < 1e-12
    assert abs(groups["priv_critic"]["lr"] - 9e-5) < 1e-12

    # Warmup step updates priv_val + value without touching actor params
    before_actor = {n: p.clone() for n, p in m.named_parameters()
                    if not n.startswith(("value.", "aux.", "aux_now.", "selfloc.", "startend.", "priv_val."))}
    before_priv = [p.clone() for p in m.priv_val.parameters()]
    warm_params = (list(m.value.parameters()) + list(m.aux.parameters()) + list(m.aux_now.parameters())
                   + list(m.selfloc.parameters()) + list(m.startend.parameters()) + list(m.priv_val.parameters()))
    wopt = torch.optim.Adam(warm_params, lr=1e-2)
    frames = torch.randint(0, 255, (2, 4, 24, 32, 3), dtype=torch.uint8)
    fov = torch.randint(0, 255, (2, 4, 16, 16, 3), dtype=torch.uint8)
    hist = torch.randn(2, 4, 12)
    mhist = torch.randn(2, 4, 8)
    priv = torch.randn(2, 4, PRIV_DIM)
    _, v, _ = seq_forward(m, frames, fov, m.initial_state(2, torch.device("cpu")), torch.zeros(2, 4),
                          hist=hist, mhist=mhist, priv=priv)
    wopt.zero_grad()
    (0.5 * (v - 2.0).pow(2).mean()).backward()
    wopt.step()
    for n, p0 in before_actor.items():
        assert torch.equal(p0, dict(m.named_parameters())[n]), f"warmup modified actor param {n}"
    assert any((p - p0).abs().max().item() > 0 for p, p0 in zip(m.priv_val.parameters(), before_priv)), "warmup did not update priv_val"
    print("[PASS] 3. privileged critic optimizer groups, Adam resume & warmup")


def test_4_torch_agent_roundtrip():
    torch.manual_seed(11)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ckpt.pt"
        m512 = Policy(in_hw=(24, 32), chans=(4, 4, 4), fovea=16,
                      act_hist=4, move_hist=True, priv_dim=PRIV_DIM)
        torch.nn.init.normal_(m512.move_in.weight, std=0.1)
        torch.nn.init.normal_(m512.priv_val[-1].weight, std=0.5)
        torch.save(dict(
            model={k: v.half() if v.is_floating_point() else v for k, v in m512.state_dict().items()},
            args=dict(hw=[24, 32], chans=[4, 4, 4], fovea=16, res=[640, 480], act_hist=4,
                      move_hist=True, priv_dim=PRIV_DIM, active_heads=["yaw", "pitch", "attack", "fwd", "side"]),
        ), p)
        ag = TorchAgent(str(p), temperature=0.0, device="cpu")
        assert ag.move_hist is True
        assert not hasattr(ag.model, "priv_val"), "TorchAgent must NEVER instantiate priv_val!"
        ag.reset()
        assert ag.mhist is not None and ag.mhist.shape == (1, 1, 8)
        obs = np.zeros((480, 640, 3), dtype=np.uint8)
        a1 = ag.act(obs)
        assert ag.mhist[0, 0, 0].item() == FWD_SIGN[a1[2]] and ag.mhist[0, 0, 1].item() == SIDE_SIGN[a1[3]]
        a2 = ag.act(obs)
        assert ag.mhist[0, 0, 0].item() == FWD_SIGN[a2[2]] and ag.mhist[0, 0, 1].item() == SIDE_SIGN[a2[3]]
        assert ag.mhist[0, 0, 2].item() == FWD_SIGN[a1[2]] and ag.mhist[0, 0, 3].item() == SIDE_SIGN[a1[3]]
    print("[PASS] 4. TorchAgent inference round-trip (move_hist active, priv_val excluded)")


def test_5_los_anchored_rewards_and_priv_state():
    # Lightweight mock bridge: no Xash3D process launched
    class MockBridge:
        def __init__(self):
            self.t = 0.0
            self.los = 0.0
            self.err_yaw = 20.0
            self.ehp = 100
            self.state = self._make_state()

        def _make_state(self):
            me = SimpleNamespace(origin=(0.0, -500.0, -450.0), health=100, alive=True, connected=True, frags=0)
            enemy = SimpleNamespace(origin=(0.0, 500.0, -450.0), health=self.ehp, alive=self.ehp > 0, connected=True, frags=0)
            # Enemy is at +Y (yaw = +90 deg)
            aux = [0.0] * 8
            aux[6] = aux[7] = self.los
            return SimpleNamespace(
                time=self.t, playernum=0, players=[me, enemy],
                viewangles=(0.0, 90.0 - self.err_yaw), velocity=(125.0, 0.0, 0.0), aux=aux, in_game=True,
            )

        def step(self, **kw):
            self.t = round(self.t + 0.01, 4)
            self.state = self._make_state()
            return self.state

        def frame(self):
            return np.zeros((240, 320, 3), dtype=np.uint8)

    env = CS16Env("duel_aimmap", reaction_delay=0.16, ex_interp=0.01)
    assert env.ex_interp == 0.01
    env.bridge = MockBridge()
    env.aim_terms_los_only = True
    env.acquire_from_los = True
    env.acquire_bonus = 0.35
    env.acquire_window = 1.0
    env.first_hit_bonus = 0.35
    env.first_hit_window = 1.0
    env.rw_dmg = 0.0  # isolate bonus rewards
    env._ep_start = 0.0
    env._obs_queue.extend([np.zeros((240, 320, 3), np.uint8)] * (env.delay_steps + 1))
    env._aux_queue = __import__("collections").deque([env._target(env.bridge.state)] * (env.delay_steps + 1), maxlen=env.delay_steps + 1)
    env._snap = env._snapshot(env.bridge.state)
    env._kills = env._deaths = env._damage = 0

    idle = np.array([10, 5, 0, 0, 0, 0, 0, 0, 0])
    # Advance to t = 5.0 s with NO LoS
    env.bridge.t = 4.96
    _, r0, _, _, info0 = env.step(idle)
    assert r0 == 0.0 and info0["acquire_time"] is None and info0["first_hit_time"] is None
    assert info0["priv"].shape == (PRIV_DIM,) and np.all(np.isfinite(info0["priv"]))
    assert info0["priv"][15] == -1.0  # no LoS yet

    # At t = 5.04 s, LoS opens while still 20 deg off target
    env.bridge.los = 1.0
    _, r1, _, _, info1 = env.step(idle)
    assert env._first_los_t == env.bridge.t
    assert r1 == 0.0 and info1["acquire_time"] is None and info1["first_hit_time"] is None

    # 0.20 s later (t = 5.24 s): crosshair snaps within 1 deg -> acquire_bonus = 0.35 * (1 - 0.20) = 0.28
    env.bridge.t = round(env._first_los_t + 0.16, 4)
    env.bridge.err_yaw = 1.0
    _, r2, _, _, info2 = env.step(idle)
    assert abs(info2["acquire_time"] - 0.20) < 1e-4
    assert abs(r2 - 0.35 * 0.80) < 1e-4, f"expected 0.28, got {r2}"

    # 0.40 s after first LoS: enemy takes 30 dmg -> first_hit_bonus = 0.35 * (1 - 0.40) = 0.21
    env.bridge.t = round(env._first_los_t + 0.36, 4)
    env.bridge.ehp = 70
    _, r3, _, _, info3 = env.step(idle)
    assert abs(info3["first_hit_time"] - 0.40) < 1e-4
    assert abs(r3 - 0.35 * 0.60) < 1e-4, f"expected 0.21, got {r3}"

    # Further damage does NOT re-pay first_hit_bonus
    env.bridge.ehp = 40
    _, r4, _, _, info4 = env.step(idle)
    assert r4 == 0.0 and abs(info4["first_hit_time"] - 0.40) < 1e-4

    # Verify first_shot_bonus: gated on LoS + <deg + <speed, subtracts delay_s (0.16s), one-shot
    env2 = CS16Env("duel_aimmap", reaction_delay=0.16, ex_interp=0.01)
    env2.bridge = MockBridge()
    env2.aim_terms_los_only = True
    env2.first_shot_bonus = 0.40
    env2.first_shot_window = 0.80
    env2.first_shot_deg = 3.0
    env2.first_shot_speed = 100.0
    env2.rw_dmg = 0.0
    env2._ep_start = 0.0
    env2._obs_queue.extend([np.zeros((240, 320, 3), np.uint8)] * (env2.delay_steps + 1))
    env2._aux_queue = __import__("collections").deque([env2._target(env2.bridge.state)] * (env2.delay_steps + 1), maxlen=env2.delay_steps + 1)
    env2._snap = env2._snapshot(env2.bridge.state)
    env2._kills = env2._deaths = env2._damage = 0
    fire = np.array([10, 5, 0, 0, 1, 0, 0, 0, 0])
    # LoS opens, on-target, but speed = 125 >= 100 -> must NOT pay
    env2.bridge.los = 1.0
    env2.bridge.err_yaw = 1.0
    _, rs0, _, _, is0 = env2.step(fire)
    assert rs0 == 0.0 and is0["first_shot_time"] is None
    # Now speed drops to 50 < 100 at dt = 0.36 s (dt_react = 0.36 - 0.16 = 0.20 s -> bonus = 0.40 * (1 - 0.20/0.80) = 0.30)
    orig_make = env2.bridge._make_state
    def _slow_state():
        st = orig_make()
        st.velocity = (50.0, 0.0, 0.0)
        return st
    env2.bridge._make_state = _slow_state
    env2.bridge.t = round(env2._first_los_t + 0.32, 4)
    _, rs1, _, _, is1 = env2.step(fire)
    assert abs(is1["first_shot_time"] - 0.36) < 1e-4
    assert abs(rs1 - 0.30) < 1e-4, f"expected 0.30, got {rs1}"
    # Second shot does NOT re-pay
    _, rs2, _, _, is2 = env2.step(fire)
    assert rs2 == 0.0
    print("[PASS] 5. LoS-anchored acquire_bonus, first_hit_bonus, first_shot_bonus & 16-d priv state")


def test_6_opponent_mix_collector_and_passive_fix():
    # 6a. worker_duel_diffs with 12 engines, duel_aimmap,duel_aimmap,aim_aimmap, sides T,CT
    names = ["duel_aimmap", "duel_aimmap", "aim_aimmap"]
    games = [names[i % 3] for i in range(12)]
    teams = game_sides(games, ["T", "CT"])
    mix = parse_duel_diff_mix("0,2,3,4")
    diffs = worker_duel_diffs(games, teams, mix)
    t_duels = [d for g, tm, d in zip(games, teams, diffs) if g == "duel_aimmap" and tm == "T"]
    ct_duels = [d for g, tm, d in zip(games, teams, diffs) if g == "duel_aimmap" and tm == "CT"]
    arenas = [d for g, d in zip(games, diffs) if g == "aim_aimmap"]
    assert t_duels == [0, 2, 3, 4], t_duels
    assert ct_duels == [0, 2, 3, 4], ct_duels
    assert arenas == [None, None, None, None], arenas

    # 6b. Collector with move_hist=True and priv_dim=PRIV_DIM (including truncation bootstrap with final_priv)
    class FakePrivGames:
        def __init__(self, n=2):
            self.remotes = list(range(n))
            self.step_n = [0] * n
            self.first = [self._obs(i, 0) for i in range(n)]
            self.q = {}

        def _obs(self, i, k):
            f = np.full((24, 32, 3), (k + i) % 255, np.uint8)
            fv = np.full((16, 16, 3), (k + i) % 255, np.uint8)
            lab = np.zeros(N_LABELS, np.float32)
            priv = np.full(PRIV_DIM, float(k + 10 * i), np.float32)
            return (f, fv), lab, priv

        def send(self, i, act):
            self.step_n[i] += 1
            k = self.step_n[i]
            trunc = (k % 5 == 0)
            views, lab, priv = self._obs(i, k)
            final = (views, priv + 100.0) if trunc else None
            self.q[i] = (views, lab, 0.1, False, trunc, final, dict(kills=0, deaths=0) if trunc else None, priv)

        def wait(self, idxs, timeout=None):
            return [(i, self.q.pop(i)) for i in sorted(idxs) if i in self.q]

    torch.manual_seed(3)
    m = Policy(in_hw=(24, 32), chans=(4, 4, 4), hidden=16, fovea=16, fovea_chans=(4, 4, 4),
               act_hist=3, move_hist=True, priv_dim=PRIV_DIM).eval()
    torch.nn.init.normal_(m.priv_val[-1].weight, std=0.1)
    fg = FakePrivGames(2)
    col = Collector(fg, m, torch.device("cpu"), T=8, mask=[True] * len(NVEC), gamma=0.99,
                    fovea=16, K=3, n_labels=N_LABELS, move_hist=True, priv_dim=PRIV_DIM)
    eps = []
    ro = col.collect(2, eps.append)
    assert ro["MHIST"].shape == (2, 8, 6)
    assert ro["PRIV"].shape == (2, 8, PRIV_DIM)
    assert len(eps) >= 2
    # Check seq_forward reproduces collected V with mhist + priv
    with torch.no_grad():
        _, v_seq, _ = seq_forward(m, ro["P"], ro["F"], ro["h0"], ro["S"],
                                  hist=ro["HIST"], mhist=ro["MHIST"], priv=ro["PRIV"])
    assert torch.allclose(v_seq, ro["V"], atol=1e-5), (v_seq - ro["V"]).abs().max()

    # 6c. Verify --passive-frac is NOT nested inside `if d is not None:`
    src = (ROOT / "train/ppo.py").read_text().splitlines()
    d_line = next(i for i, l in enumerate(src) if "if d is not None:" in l and "passive-frac" in l)
    p_line = next(i for i, l in enumerate(src) if 'rewards.get("passive_frac"' in l and i > d_line)
    indent_d = len(src[d_line]) - len(src[d_line].lstrip())
    indent_p = len(src[p_line]) - len(src[p_line].lstrip())
    assert indent_p == indent_d, f"passive_frac still indented under if d is not None: {indent_p} vs {indent_d}"
    print("[PASS] 6. duel_diff_mix, Collector(move_hist+priv_dim), and --passive-frac indentation fix")


if __name__ == "__main__":
    test_1_zero_init_resume_parity()
    test_2_actor_fairness_isolation()
    test_3_optimizer_and_warmup()
    test_4_torch_agent_roundtrip()
    test_5_los_anchored_rewards_and_priv_state()
    test_6_opponent_mix_collector_and_passive_fix()
    print("ALL FAST_REACT UNIT TESTS PASSED")
