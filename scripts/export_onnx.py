"""Export a trained Policy (.pt) checkpoint to an inference-only ONNX model for browser (WebGPU/WASM).

Strips all training-only heads (priv_val, aux, aux_now, selfloc, startend, loc) and wraps one
25 Hz decision step with explicit LSTM state (h_in, c_in) -> (logits, h_out, c_out).

Usage:
    PYTHONPATH=$PWD .venv/bin/python scripts/export_onnx.py \
        --ckpt checkpoints/fast_react_best/p2_best_u31800.pt \
        --out web/public/models/delay160-u31800.onnx \
        --version delay160-u31800 --delay-ms 160 --ex-interp 0.01
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

from cs16env.policy import HEADS, NVEC, Policy


class SingleStepPolicyONNX(nn.Module):
    """Single-step stateless wrapper around Policy for browser inference.

    Inputs:
      periph: uint8  [1, H, W, 3]       (default 120x160x3 RGB)
      fovea:  uint8  [1, F, F, 3*S]     (default 80x80x3 RGB; S = fovea_stack: with S = 2 the last 3 channels are the
                                         previous decision step's crop, the same crop again on a round's first step)
      hist:   float32 [1, 3*K]          (last K actions: yaw/48, pitch/16, attack)
      mhist:  float32 [1, 2*K]          (last K move keys: fwd_sign, side_sign; zeros if unused)
      h_in:   float32 [1, 1, hidden]
      c_in:   float32 [1, 1, hidden]

    Outputs:
      logits: float32 [1, sum(NVEC)]    (48 logits across 9 MultiDiscrete heads)
      h_out:  float32 [1, 1, hidden]
      c_out:  float32 [1, 1, hidden]
    """

    def __init__(self, policy: Policy):
        super().__init__()
        self.policy = policy
        self.has_fovea = policy.fovea > 0
        self.has_hist = policy.act_hist > 0
        self.has_mhist = bool(policy.move_hist)

    def forward(
        self,
        periph: torch.Tensor,
        fovea: torch.Tensor,
        hist: torch.Tensor,
        mhist: torch.Tensor,
        h_in: torch.Tensor,
        c_in: torch.Tensor,
    ):
        x = periph.permute(0, 3, 1, 2).float() * (1.0 / 255.0)
        feats = [F.relu(self.policy.cnn(x)).flatten(1)]
        if self.has_fovea:
            fx = fovea.permute(0, 3, 1, 2).float() * (1.0 / 255.0)
            feats.append(F.relu(self.policy.fcnn(fx)).flatten(1))
        z = self.policy.fc(torch.cat(feats, 1))
        if self.has_hist:
            z = z + self.policy.act_in(hist)
            if self.has_mhist:
                z = z + self.policy.move_in(mhist)
        z = F.relu(z).unsqueeze(1)  # [1, 1, hidden]
        h, (h_out, c_out) = self.policy.lstm(z, (h_in, c_in))
        logits = self.policy.heads(h[:, 0, :])  # [1, sum(NVEC)]
        return logits, h_out, c_out


def export_checkpoint(
    ckpt_path: str,
    out_path: str,
    version: str = "",
    delay_ms: int = 160,
    ex_interp: float = 0.01,
    quantize: str = "int8",
    fire_p: float | None = None,
) -> dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    hw = tuple(a["hw"])
    chans = tuple(a["chans"])
    fovea = int(a.get("fovea", 0))
    res = tuple(a.get("res", (640, 480)))
    K = int(a.get("act_hist", 0))
    move_hist = bool(a.get("move_hist", False)) or any(k.startswith("move_in.") for k in ck["model"])
    active_heads = list(a.get("active_heads") or HEADS)

    # Strictly inference-only Policy: never instantiate priv_val / aux_now / loc / selfloc / startend
    stack = int(a.get("fovea_stack", 1)) if fovea else 1
    policy = Policy(in_hw=hw, chans=chans, fovea=fovea, act_hist=K, move_hist=move_hist, fovea_stack=stack).eval()
    policy.load_state_dict(
        {k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()},
        strict=False,
    )
    wrapper = SingleStepPolicyONNX(policy).eval()

    periph_dummy = torch.zeros(1, hw[0], hw[1], 3, dtype=torch.uint8)
    fovea_dummy = torch.zeros(1, max(1, fovea), max(1, fovea), 3 * stack, dtype=torch.uint8)
    hist_dummy = torch.zeros(1, max(1, 3 * K), dtype=torch.float32)
    mhist_dummy = torch.zeros(1, max(1, 2 * K), dtype=torch.float32)
    h_dummy = torch.zeros(1, 1, policy.hidden, dtype=torch.float32)
    c_dummy = torch.zeros(1, 1, policy.hidden, dtype=torch.float32)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fp32_p = out_p.with_suffix(".fp32.onnx") if quantize != "none" else out_p

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (periph_dummy, fovea_dummy, hist_dummy, mhist_dummy, h_dummy, c_dummy),
            str(fp32_p),
            input_names=["periph", "fovea", "hist", "mhist", "h_in", "c_in"],
            output_names=["logits", "h_out", "c_out"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    # Inline external data if torch created a .data sidecar
    model_onnx = onnx.load(str(fp32_p), load_external_data=True)
    onnx.checker.check_model(model_onnx)
    onnx.save_model(model_onnx, str(fp32_p), save_as_external_data=False)
    sidecar = Path(str(fp32_p) + ".data")
    if sidecar.exists():
        sidecar.unlink()

    if quantize == "int8":
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            model_input=str(fp32_p),
            model_output=str(out_p),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        fp32_p.unlink(missing_ok=True)
    elif quantize == "fp16":
        # Convert float32 initializers > 1024 elements to fp16 with Cast nodes for compact size
        # while keeping LSTM/inputs/outputs in fp32 for WebGPU compatibility.
        from onnx import TensorProto, helper, numpy_helper

        m = onnx.load(str(fp32_p))
        g = m.graph
        new_inits = []
        cast_nodes = []
        for init in g.initializer:
            arr = numpy_helper.to_array(init)
            if arr.dtype == np.float32 and arr.size >= 4096:
                f16_name = init.name + "_f16"
                new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=f16_name))
                cast_nodes.append(
                    helper.make_node("Cast", [f16_name], [init.name], to=TensorProto.FLOAT)
                )
            else:
                new_inits.append(init)
        del g.initializer[:]
        g.initializer.extend(new_inits)
        # Prepend Cast nodes so original weight names remain fp32 tensors
        old_nodes = list(g.node)
        del g.node[:]
        g.node.extend(cast_nodes)
        g.node.extend(old_nodes)
        onnx.checker.check_model(m)
        onnx.save_model(m, str(out_p), save_as_external_data=False)
        fp32_p.unlink(missing_ok=True)

    raw = out_p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    meta = {
        "version": version or f"u{ck.get('update', 0)}",
        "update": int(ck.get("update", 0)),
        "steps": int(ck.get("steps", 0)),
        "delay_ms": int(delay_ms),
        "ex_interp": float(ex_interp),
        "hw": list(hw),
        "fovea": fovea,
        "fovea_stack": stack,
        # greedy fire rule for players of this model: fire when P(fire) exceeds this (None = argmax, i.e. 0.5);
        # see train/eval_agent.py TorchAgent.fire_p
        "fire_p": fire_p if fire_p is not None else a.get("fire_p"),
        "res": list(res),
        "act_hist": K,
        "move_hist": move_hist,
        "hidden": int(policy.hidden),
        "nvec": list(NVEC),
        "heads": list(HEADS),
        "active_heads": active_heads,
        "quantize": quantize,
        "bytes": len(raw),
        "sha256": sha,
        "file": out_p.name,
    }
    meta_p = out_p.with_suffix(".meta.json")
    meta_p.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Exported {out_p} ({len(raw) / (1024 * 1024):.2f} MiB, quantize={quantize}, sha256={sha[:12]}...)")
    print(f"Wrote metadata {meta_p}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="")
    ap.add_argument("--delay-ms", type=int, default=160)
    ap.add_argument("--ex-interp", type=float, default=0.01)
    ap.add_argument("--quantize", default="fp16", choices=("none", "fp16", "int8"))
    ap.add_argument("--fire-p", type=float, default=None,
                    help="greedy fire rule written to the metadata: fire when P(fire) exceeds this (default: argmax)")
    a = ap.parse_args()
    export_checkpoint(a.ckpt, a.out, a.version, a.delay_ms, a.ex_interp, a.quantize, a.fire_p)


if __name__ == "__main__":
    main()
