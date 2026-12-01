"""Play a trained policy (or a baseline) in CS16Env and report kills/deaths.

    .venv/bin/python -m train.eval_agent checkpoints/bc_v1/best.pt --episodes 10 --difficulty 0
    .venv/bin/python -m train.eval_agent random --episodes 10

The env applies the full fairness layer (200 ms observation delay, 25 Hz decisions, turn-rate cap).
Frames are JPEG(q90)-encoded and decoded at half resolution exactly like the training data.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cs16env import SCENARIOS, CS16Env
from cs16env.policy import HEADS, NVEC, Policy

IDLE = (NVEC[0] // 2, NVEC[1] // 2, 0, 0, 0, 0, 0, 0, 0)
from cs16env.vision import views_from_frame


class TorchAgent:
    def __init__(self, ckpt: str, temperature: float = 1.0, device: str = "mps", decode: str = "argmax", fire_p=None):
        ck = torch.load(ckpt, map_location="cpu")
        a = ck["args"]
        self.hw = tuple(a["hw"])
        # "mps" (the default) = the local accelerator: MPS on the Mac, CUDA on a Linux GPU box, else the CPU
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dev = torch.device(device)
        self.fovea = int(a.get("fovea", 0))
        self.res = tuple(a.get("res", (320, 240)))  # render resolution this policy was trained at
        self.K = int(a.get("act_hist", 0))  # policies trained with --act-hist see their own last K actions
        self.move_hist = bool(a.get("move_hist", False)) or any(k.startswith("move_in.") for k in ck["model"])
        # Note: priv_dim is intentionally never passed here — priv_val is training-only and never exists at eval/play.
        self.stack = int(a.get("fovea_stack", 1))  # policies trained with --fovea-stack 2 also see the previous crosshair crop
        self.model = Policy(in_hw=self.hw, chans=tuple(a["chans"]), fovea=self.fovea, act_hist=self.K,
                            move_hist=self.move_hist, fovea_stack=self.stack).to(self.dev).eval()
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()},
                                   strict=False)  # ignore training-only heads (aux, priv_val, etc.)
        self.prev_fov = None
        active = a.get("active_heads")
        self.mask = [h in active for h in HEADS] if active else [True] * len(HEADS)
        self.temp = temperature
        # greedy decoding of the turn heads: "argmax" (default) = most likely bin; "median" = the bin where the cumulative
        # probability crosses 1/2 (the bins are ordered turns: a broad distribution whose small turns together are most
        # likely, but each less likely than +-1 deg, then gives a small turn instead of alternating +-1 deg)
        assert decode in ("argmax", "median")
        self.decode = decode
        # greedy play only: how the FIRE head is decoded. None = argmax (fire when P(fire) > 0.5, the old behaviour);
        # a number = fire when P(fire) exceeds it; "sample" = fire with probability P(fire), as in training. Training
        # samples every head, so a fire probability that sits at 0.3-0.45 on target fires often there but never under
        # argmax: the greedy model stood aimed at an enemy without shooting (2026-12-01).
        self.fire_p = ck["args"].get("fire_p") if fire_p is None else fire_p
        if isinstance(self.fire_p, str) and self.fire_p != "sample":
            self.fire_p = float(self.fire_p)
        self.state = None
        self.hist = None
        self.mhist = None

    def reset(self):
        self.state = None
        self.prev_fov = None
        self.hist = torch.zeros(1, 1, 3 * self.K, device=self.dev) if self.K else None
        self.mhist = torch.zeros(1, 1, 2 * self.K, device=self.dev) if (self.K and self.move_hist) else None

    def logits(self, obs: np.ndarray) -> torch.Tensor:
        """One decision step: logits for this observation (advances the LSTM state)."""
        p, f = views_from_frame(obs, self.hw, self.fovea)
        if self.stack > 1 and f is not None:  # this frame's crop + the previous frame's (itself on a round's first frame)
            cur = f
            f = np.concatenate([cur, cur if self.prev_fov is None else self.prev_fov], -1)
            self.prev_fov = cur
        x = torch.from_numpy(p).to(self.dev)[None, None]
        fv = torch.from_numpy(f).to(self.dev)[None, None] if f is not None else None
        if self.K and self.hist is None:
            self.reset()
        lg, _, self.state = self.model(x, self.state, fovea=fv, hist=self.hist, mhist=self.mhist)
        return lg

    def push_action(self, out) -> None:
        """Record the action just taken (for the action-history input)."""
        if self.K:
            from train.ppo import action_features, move_features
            t_out = torch.as_tensor(np.asarray(out), device=self.dev)
            feat = action_features(t_out)[None, None]
            self.hist = torch.cat([feat, self.hist[..., :-3]], -1)
            if self.move_hist:
                mfeat = move_features(t_out)[None, None]
                self.mhist = torch.cat([mfeat, self.mhist[..., :-2]], -1)

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        lg = self.logits(obs)
        self.last_logits = lg  # (diagnostics only, e.g. peek_duel.py --log-fire-p; no effect on the action)
        out = []
        for k, p in enumerate(Policy.split(lg[0, 0])):
            if not self.mask[k]:  # head not learned by this policy: "no input"
                out.append(IDLE[k])
            elif self.temp <= 0 and k == 4 and self.fire_p is not None:
                pf = float(torch.softmax(p.float(), -1)[1])
                out.append(int(torch.rand(()).item() < pf) if self.fire_p == "sample" else int(pf > self.fire_p))
            elif self.temp <= 0:
                if self.decode == "median" and k in (0, 1):
                    out.append(int((torch.cumsum(torch.softmax(p.float(), -1), -1) < 0.5).sum().clamp(max=p.shape[-1] - 1)))
                else:
                    out.append(int(p.argmax()))
            else:
                out.append(int(torch.multinomial(torch.softmax(p.float() / self.temp, -1), 1)))
        self.push_action(out)
        return np.array(out)


class RandomAgent:
    def __init__(self, space):
        self.space = space

    def reset(self):
        pass

    def act(self, obs):
        return self.space.sample()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agent", help="checkpoint path, or 'random'")
    ap.add_argument("--scenario", default="dm_dust2")
    ap.add_argument("--difficulty", type=int, default=0, help="YaPB 0 newbie .. 4 expert")
    ap.add_argument("--bots", type=int, default=0, help="override bot count (0 = scenario default)")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--save-frames", type=int, default=0, help="save the first N agent-view frames as a GIF")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    scn = dataclasses.replace(SCENARIOS[a.scenario], bot_difficulty=a.difficulty, episode_seconds=a.seconds,
                              **({"bots": a.bots} if a.bots else {}))
    env = CS16Env(scn)
    agent = RandomAgent(env.action_space) if a.agent == "random" else TorchAgent(a.agent, a.temperature)
    gif = []
    res = []
    t0 = time.time()
    obs, info = env.reset(seed=0)
    for ep in range(a.episodes):
        agent.reset()
        done = False
        ret = 0.0
        acts = []
        while not done:
            act = agent.act(obs)
            acts.append(act)
            obs, r, term, trunc, info = env.step(act)
            ret += r
            if len(gif) < a.save_frames:
                gif.append(Image.fromarray(env.render()))
            done = term or trunc
        A = np.array(acts)
        res.append(dict(episode=ep, kills=info["kills"], deaths=info["deaths"], ret=ret,
                        fire_frac=float(A[:, 4].mean()), move_frac=float((A[:, 2] > 0).mean()),
                        turn_frac=float((A[:, 0] != NVEC[0] // 2).mean())))
        print(json.dumps(res[-1]), flush=True)
        obs, info = env.reset()
    env.close()
    K = sum(r["kills"] for r in res); D = sum(r["deaths"] for r in res)
    minutes = a.episodes * a.seconds / 60
    summary = dict(agent=a.agent, scenario=a.scenario, difficulty=a.difficulty, bots=scn.bots, episodes=a.episodes,
                   game_minutes=minutes, kills=K, deaths=D, kd=K / max(1, D), kills_per_min=K / minutes,
                   deaths_per_min=D / minutes, temperature=a.temperature, wall_seconds=time.time() - t0)
    print(json.dumps(dict(event="summary", **summary)), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(dict(summary=summary, episodes=res), indent=2))
    if gif:
        p = Path(a.out or "scratch/agent").with_suffix(".gif")
        gif[0].save(p, save_all=True, append_images=gif[1:], duration=40, loop=0)
        print(f"saved {p}")


if __name__ == "__main__":
    main()
