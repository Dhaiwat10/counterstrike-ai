"""Does the network KNOW where a moving enemy is now? Plays passive-strafer rounds greedily and compares, per step:
  - the true yaw offset of the enemy NOW (what a leading aimer needs),
  - the true offset in the DELAYED frame the policy sees, re-expressed from the current view (the no-lead answer),
  - the aux_now head's prediction (training-only head "where is the enemy now").
    PYTHONPATH=$PWD .venv/bin/python scripts/lethal/probe_now.py CKPT [rounds] [mode]
"""
import collections
import dataclasses
import json
import sys

import numpy as np
import torch

from cs16env import CS16Env, SCENARIOS
from cs16env.policy import Policy
from cs16env.vision import views_from_frame
from train.ppo import action_features, move_features, round_seconds

ckpt, rounds = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30
level = {"strafe": 1, "shooter": 4, "arena": 3}[sys.argv[3] if len(sys.argv) > 3 else "strafe"]
ck = torch.load(ckpt, map_location="cpu")
a = ck["args"]
K = int(a.get("act_hist", 0))
mh = any(k.startswith("move_in.") for k in ck["model"])
dev = torch.device("mps")
model = Policy(in_hw=tuple(a["hw"]), chans=tuple(a["chans"]), fovea=int(a["fovea"]), act_hist=K, aux_now=True, move_hist=mh).to(dev).eval()
model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}, strict=False)
env = CS16Env(dataclasses.replace(SCENARIOS["aim_aimmap"]), width=a["res"][0], height=a["res"][1], reaction_delay=0.16, ex_interp=0.01)
env.set_bot_level(level)
env.arena_max_dist, env.arena_min_offset, env.arena_max_offset = 1050.0, 15.0, 45.0
env.episode_seconds = round_seconds(1050.0)
rows = []
obs, info = env.reset(seed=7301)
with torch.no_grad():
    for r in range(rounds):
        state = None
        hist = torch.zeros(1, 1, 3 * K, device=dev)
        mhist = torch.zeros(1, 1, 2 * K, device=dev)
        wq = collections.deque(maxlen=env.delay_steps + 1)
        done, k = False, 0
        while not done:
            s = env.bridge.state
            lab = env._aux_label(s)                       # true NOW: (dy, dp, in view)
            wq.append(float(lab[0]) + float(s.viewangles[1]))  # enemy's world bearing now
            delayed_from_here = (wq[0] - float(s.viewangles[1]) + 180.0) % 360.0 - 180.0
            p, f = views_from_frame(obs, tuple(a["hw"]), int(a["fovea"]))
            z = model.encode(torch.from_numpy(p).to(dev)[None, None], torch.from_numpy(f).to(dev)[None, None], hist,
                             mhist if mh else None)
            h, state = model.lstm(z.float(), state)
            lg = model.heads(h)
            now_pred = model.aux_now(h)[0, 0, 0].item() * 30.0
            act = [int(x.argmax()) for x in Policy.split(lg[0, 0])]
            for i, hd in enumerate(("yaw", "pitch", "fwd", "side", "attack", "jump", "duck", "walk", "reload")):
                if hd not in a["active_heads"]:
                    act[i] = (Policy.split(lg[0, 0])[i].shape[-1] // 2) if i < 2 else 0
            t = torch.as_tensor(np.asarray(act), device=dev)
            hist = torch.cat([action_features(t)[None, None], hist[..., :-3]], -1)
            mhist = torch.cat([move_features(t)[None, None], mhist[..., :-2]], -1)
            if k >= 8 and abs(lab[0]) < 12:
                rows.append((float(lab[0]), delayed_from_here, now_pred, wq[-1] - wq[-2] if len(wq) > 1 else 0.0))
            obs, _, term, trunc, info = env.step(np.array(act))
            done = term or trunc
            k += 1
        obs, info = env.reset()
env.close()
R = np.array(rows)
mov = np.abs(R[:, 3]) > 0.2
print(json.dumps(dict(ckpt=ckpt, steps=len(R), moving_steps=int(mov.sum()),
                      err_delayed_view_deg=round(float(np.abs(R[mov, 1] - R[mov, 0]).mean()), 3),
                      err_aux_now_deg=round(float(np.abs(R[mov, 2] - R[mov, 0]).mean()), 3),
                      aux_now_vs_delayed_deg=round(float(np.abs(R[mov, 2] - R[mov, 1]).mean()), 3),
                      # how much of the gap between the delayed and the true position does the head recover (1 = all)?
                      recovered=round(float(np.polyfit(R[mov, 0] - R[mov, 1], R[mov, 2] - R[mov, 1], 1)[0]), 3),
                      still_err_aux_now_deg=round(float(np.abs(R[~mov, 2] - R[~mov, 0]).mean()), 3) if (~mov).any() else None)))
