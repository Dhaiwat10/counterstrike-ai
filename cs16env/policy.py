"""Pixel policy shared by imitation (Phase 2) and RL (Phase 3).

IMPALA-style CNN (the standard small RL vision encoder: conv -> maxpool -> 2 residual blocks,
three times) + LSTM memory + one categorical head per MultiDiscrete component of CS16Env's
action space. A value head is included (unused by behavioural cloning) so RL can start from
these weights unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# must match CS16Env.action_space: yaw, pitch, fwd/back, left/right, attack, jump, duck, walk, reload
NVEC = (21, 11, 3, 3, 2, 2, 2, 2, 2)
HEADS = ("yaw", "pitch", "fwd", "side", "attack", "jump", "duck", "walk", "reload")


class _Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))


class _Stage(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.r1, self.r2 = _Res(cout), _Res(cout)

    def forward(self, x):
        x = F.max_pool2d(self.conv(x), 3, stride=2, padding=1)
        return self.r2(self.r1(x))


class Policy(nn.Module):
    def __init__(self, in_hw=(120, 160), chans=(32, 64, 64), hidden=512, fovea=0, fovea_chans=(16, 32, 32), act_hist=0, aux_now=False,
                 loc=False, selfloc=False, startend=False, move_hist=False, priv_dim=0, vel=False, fovea_stack=1):
        super().__init__()
        self.in_hw = tuple(in_hw)
        self.fovea = int(fovea)
        # optional (default off): the last `act_hist` actions as an extra input (yaw/48, pitch/16, attack per action,
        # most recent first). With delayed frames this makes the problem Markov again (the agent knows what it has
        # done since the frame it sees). Zero-initialised, so an existing checkpoint behaves exactly as before.
        self.act_hist = int(act_hist)
        self.move_hist = bool(move_hist) and self.act_hist > 0
        self.priv_dim = int(priv_dim)
        self.cnn = self._tower(chans)
        with torch.no_grad():
            n = self.cnn(torch.zeros(1, 3, *in_hw)).numel()
        # optional (--fovea-stack 2, 2026-12-01): the crosshair crop of this frame AND of the frame before it (6 channels),
        # so the enemy's motion across the view is visible to the vision tower itself (classic frame stacking). Leading a
        # moving target under a reaction delay needs its velocity; the LSTM alone did not learn it from single frames.
        # The extra channels start at zero weight (grow_fovea_stack), so a resumed checkpoint acts exactly as before.
        self.fovea_stack = int(fovea_stack) if self.fovea else 1
        if self.fovea:  # second, smaller tower on the sharp crosshair crop
            self.fcnn = self._tower(fovea_chans, cin=3 * self.fovea_stack)
            with torch.no_grad():
                n += self.fcnn(torch.zeros(1, 3 * self.fovea_stack, self.fovea, self.fovea)).numel()
        self.fc = nn.Linear(n, hidden)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.heads = nn.Linear(hidden, sum(NVEC))
        self.value = nn.Linear(hidden, 1)
        # training-only auxiliary head: where is the nearest enemy relative to the crosshair
        # (yaw error, pitch error, in-view logit); never used to act
        self.aux = nn.Linear(hidden, 3)
        if aux_now:  # training-only (--aux-now): where the enemy is NOW, i.e. undo the observation delay; never used to act
            self.aux_now = nn.Linear(hidden, 3)
        if self.act_hist:
            self.act_in = nn.Linear(3 * self.act_hist, hidden)
            nn.init.zeros_(self.act_in.weight)
            nn.init.zeros_(self.act_in.bias)
        self.hidden = hidden
        if loc:
            # optional "where is the enemy in this picture" head, precise near the crosshair: a distribution over the
            # yaw-turn bins (0.25 deg steps near zero) for the yaw offset, the same for the pitch offset, and an
            # in-view logit. Registered last, so the parameter order of older checkpoints is unchanged.
            self.loc = nn.Linear(hidden, 2 * NVEC[0] + 1)
        if selfloc:
            # optional training-only "where am I" head (--selfloc): own x, y on the map scaled to [-1, 1] and sin/cos of
            # the own view yaw, predicted from the picture + memory (labels from CS16Env._nav_ext [7:11]); never used to
            # act. Registered after everything else, so older checkpoints load unchanged (and load into it with strict=False).
            self.selfloc = nn.Linear(hidden, 4)
        if startend:
            # optional training-only "which end did I start this round from" head (--startend, 2026-11-13): one logit,
            # T end vs CT end, label held for the whole round (CS16Env._nav_ext [14]); never used to act. aim_map is
            # point-symmetric, so the right way to walk in the middle depends on where the round started.
            self.startend = nn.Linear(hidden, 1)
        if self.move_hist:
            # optional (--move-hist): own last `act_hist` movement keys (fwd in {0,+1,-1}, side in {0,-1,+1}), zero-init
            # so resumed checkpoints start bit-identical; registered after older heads to preserve param order.
            self.move_in = nn.Linear(2 * self.act_hist, hidden)
            nn.init.zeros_(self.move_in.weight)
            nn.init.zeros_(self.move_in.bias)
        if self.priv_dim:
            # optional training-only (--priv-critic) asymmetric Critic residual: takes detached LSTM state + true game
            # state so V(s) has low variance without leaking privileged features into the pixel Actor.
            self.priv_val = nn.Sequential(
                nn.Linear(hidden + self.priv_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 1),
            )
            nn.init.zeros_(self.priv_val[-1].weight)
            nn.init.zeros_(self.priv_val[-1].bias)

        if vel:
            # optional training-only "how fast is the enemy moving across my view" head (--vel, 2026-12-01): its bearing's
            # change in degrees per step (yaw, pitch), from the delayed frames; never used to act. Leading a moving target
            # needs this, and the coarse aux_now loss alone did not teach it. Registered last: older checkpoints load unchanged.
            self.vel = nn.Linear(hidden, 4)  # (seen-frame yaw, pitch rate; present yaw, pitch rate)

    @staticmethod
    def _tower(chans, cin=3):
        stages, c = [], cin
        for co in chans:
            stages.append(_Stage(c, co))
            c = co
        return nn.Sequential(*stages)

    @staticmethod
    def _img(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(-1, *t.shape[2:]).permute(0, 3, 1, 2).float().div_(255.0)

    def encode(self, frames: torch.Tensor, fovea: torch.Tensor | None = None, hist: torch.Tensor | None = None,
               mhist: torch.Tensor | None = None) -> torch.Tensor:
        """frames: uint8 [B, T, H, W, 3] (+ fovea uint8 [B, T, F, F, 3], + hist float [B, T, 3 * act_hist],
        + mhist float [B, T, 2 * act_hist]) -> [B, T, hidden]."""
        B, T = frames.shape[:2]
        x = self._img(frames)
        if x.shape[-2:] != self.in_hw:
            x = F.interpolate(x, size=self.in_hw, mode="area")
        feats = [F.relu(self.cnn(x)).flatten(1)]
        if self.fovea:
            assert fovea is not None and fovea.shape[2] == self.fovea, "this policy needs the fovea crop"
            feats.append(F.relu(self.fcnn(self._img(fovea))).flatten(1))
        z = self.fc(torch.cat(feats, 1))
        if self.act_hist:
            assert hist is not None and hist.shape[-1] == 3 * self.act_hist, "this policy needs its action history"
            z = z + self.act_in(hist.reshape(B * T, -1).to(z.dtype))
            if self.move_hist:
                assert mhist is not None and mhist.shape[-1] == 2 * self.act_hist, "this policy needs its movement history"
                z = z + self.move_in(mhist.reshape(B * T, -1).to(z.dtype))
        return F.relu(z).view(B, T, -1)

    def value_from(self, h: torch.Tensor, priv: torch.Tensor | None = None) -> torch.Tensor:
        v = self.value(h).squeeze(-1)
        if priv is not None and hasattr(self, "priv_val"):
            v = v + self.priv_val(torch.cat([h.detach(), priv.to(h.dtype)], -1)).squeeze(-1)
        return v

    @staticmethod
    def grow_fovea_stack(saved: dict, target: dict) -> dict:
        """Saved weights -> a model with more stacked fovea frames: the first fovea convolution gets zero weights for the
        added input channels (the older frames start with no influence)."""
        k = "fcnn.0.conv.weight"
        if k in saved and k in target and saved[k].shape[1] < target[k].shape[1] and saved[k].shape[0] == target[k].shape[0]:
            w = saved[k]
            pad = torch.zeros(w.shape[0], target[k].shape[1] - w.shape[1], *w.shape[2:], dtype=w.dtype)
            saved = dict(saved)
            saved[k] = torch.cat([w, pad], 1)
        return saved

    def forward(self, frames: torch.Tensor, state=None, fovea: torch.Tensor | None = None, hist: torch.Tensor | None = None,
                mhist: torch.Tensor | None = None, priv: torch.Tensor | None = None):
        """Returns (logits [B, T, sum(NVEC)], value [B, T], new LSTM state)."""
        z = self.encode(frames, fovea, hist, mhist)
        with torch.autocast(z.device.type, enabled=False):  # LSTM in fp32 (no MPS autocast support)
            h, state = self.lstm(z.float(), state)
            return self.heads(h), self.value_from(h, priv), state

    @staticmethod
    def split(logits: torch.Tensor):
        return torch.split(logits, NVEC, dim=-1)

    def initial_state(self, batch: int, device):
        z = torch.zeros(1, batch, self.hidden, device=device)
        return (z, z.clone())
