"""Verify numerical and greedy-action parity between TorchAgent (PyTorch) and exported ONNX policy."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from cs16env.policy import HEADS, NVEC
from cs16env.vision import views_from_frame
from train.eval_agent import TorchAgent
from train.ppo import action_features, move_features


def verify_parity(ckpt_path: str, onnx_path: str, steps: int = 120, min_match: float = 0.98):
    meta_p = Path(onnx_path).with_suffix(".meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}

    agent = TorchAgent(ckpt_path, temperature=0.0, device="cpu")
    agent.reset()

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    K = agent.K
    H = int(meta.get("hidden", 512))
    active = set(meta.get("active_heads", [h for h, m in zip(HEADS, agent.mask) if m]))
    mask = [h in active for h in HEADS]

    h_in = np.zeros((1, 1, H), dtype=np.float32)
    c_in = np.zeros((1, 1, H), dtype=np.float32)
    hist = np.zeros((1, max(1, 3 * K)), dtype=np.float32)
    mhist = np.zeros((1, max(1, 2 * K)), dtype=np.float32)

    rng = np.random.default_rng(12345)
    w, h = agent.res
    max_logit_diff = 0.0
    prev_fov = None
    exact_steps = 0
    head_matches = 0
    head_total = 0
    t_ort = 0.0

    for t in range(steps):
        frame = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        # TorchAgent path
        lg_t = agent.logits(frame)[0, 0].detach().cpu().numpy()
        act_t = []
        off = 0
        for n, on in zip(NVEC, agent.mask):
            seg = lg_t[off : off + n]
            act_t.append(int(np.argmax(seg)) if on else (n // 2 if n > 2 else 0))
            off += n
        act_t = np.asarray(act_t, dtype=np.int64)
        agent.push_action(act_t)

        # ONNX path (identical preprocessing)
        periph, fov = views_from_frame(frame, agent.hw, agent.fovea)
        if fov is not None and getattr(agent, "stack", 1) > 1:  # this step's crop + the previous step's (as TorchAgent)
            cur = fov
            fov = np.concatenate([cur, cur if prev_fov is None else prev_fov], -1)
            prev_fov = cur
        fov_in = fov[None] if fov is not None else np.zeros((1, 1, 1, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        lg_o, h_in, c_in = sess.run(
            None,
            {
                "periph": periph[None],
                "fovea": fov_in,
                "hist": hist,
                "mhist": mhist,
                "h_in": h_in,
                "c_in": c_in,
            },
        )
        t_ort += time.perf_counter() - t0
        lg_o = lg_o[0]
        act_o = []
        off = 0
        for n, on in zip(NVEC, mask):
            seg = lg_o[off : off + n]
            act_o.append(int(np.argmax(seg)) if on else (n // 2 if n > 2 else 0))
            off += n
        act_o = np.asarray(act_o, dtype=np.int64)

        if K:
            import torch

            t_out = torch.as_tensor(act_o)
            f3 = action_features(t_out).numpy()
            hist = np.concatenate([f3[None], hist[:, :-3]], axis=1).astype(np.float32)
            if agent.move_hist:
                f2 = move_features(t_out).numpy()
                mhist = np.concatenate([f2[None], mhist[:, :-2]], axis=1).astype(np.float32)

        diff = float(np.max(np.abs(lg_t - lg_o)))
        max_logit_diff = max(max_logit_diff, diff)
        if np.array_equal(act_t, act_o):
            exact_steps += 1
        for i, on in enumerate(mask):
            if on:
                head_total += 1
                head_matches += int(act_t[i] == act_o[i])

    step_rate = exact_steps / steps
    head_rate = head_matches / max(1, head_total)
    ms_step = (t_ort / steps) * 1000.0
    print(
        f"ONNX parity over {steps} steps: max_logit_diff={max_logit_diff:.5f}, "
        f"exact_step_match={step_rate*100:.1f}%, per_head_match={head_rate*100:.2f}%, "
        f"cpu_ms={ms_step:.2f} ms/step"
    )
    assert head_rate >= min_match, f"per-head match {head_rate:.4f} < {min_match}"
    print("ONNX PARITY CHECK PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--min-match", type=float, default=0.98)
    a = ap.parse_args()
    verify_parity(a.ckpt, a.onnx, a.steps, a.min_match)


if __name__ == "__main__":
    main()
