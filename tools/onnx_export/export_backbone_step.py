"""Export the backbone single-step graph (Pocket-style KV state in/out).

One graph serves prefill (loop over positions in Python) and generation steps:
  inputs : tok [1] int64, x [96] f32, bos [1] f32 (0/1), pos [1] int64,
           k_cache [A, H, CAP, dh] f16, v_cache [A, H, CAP, dh] f16
  outputs: z [128] f32, k_out (same shape), v_out (same shape)
where A = len(schedule) (12), CAP fixed at export (default 2048).

The KV write position is `pos` (absolute); attention reads cache[:pos+1]
via a masked slice (export-friendly: full-cache matmul + additive mask).

Usage (in .venv_onnx):
    python export_backbone_step.py --gguf <backbone.gguf> --out <dir> [--cap 2048]
"""

import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minibackbone_torch import build_backbone, layer_norm, rope_half  # noqa: E402


class StepModule(nn.Module):
    def __init__(self, model, cap=2048):
        super().__init__()
        self.m = model
        self.cap = cap
        self.A = len(model.schedule)
        self.H = model.hp["heads"]
        self.dh = model.hp["d"] // model.hp["heads"]

    def forward(self, tok, x, bos, is_frame, pos, k_cache, v_cache):
        m = self.m
        hp = m.hp
        d = hp["d"]
        # embedding + optional frame projection + bos addend.
        # is_frame: [1] f32 0/1 gate (exact; native adds inp(x) only for FRAME_IN).
        h = m.emb[tok]  # [1, d] (tok embedded as batch-1 row)
        h = h + is_frame.view(1, 1) * F.linear(x.view(1, -1), m.inp)
        h = h + bos.view(1, 1) * m.bos
        h = h.unsqueeze(0)  # [1, 1, d]
        k_out = k_cache.clone()
        v_out = v_cache.clone()
        x0 = u = None
        apps = m.schedule
        for app_i, (blk_idx, p) in enumerate(apps):
            if p >= 0 and (app_i == 0 or apps[app_i - 1][1] != p):
                x0 = h
                u = h
            blk = m.blocks[blk_idx]
            hh = layer_norm(h, blk.ln1_w, blk.ln1_b)
            qkv = F.linear(hh, blk.qkv)
            q = qkv[..., :d].view(1, 1, self.H, self.dh)
            k = qkv[..., d : 2 * d].view(1, 1, self.H, self.dh)
            v = qkv[..., 2 * d :].view(1, 1, self.H, self.dh)
            half = self.dh // 2
            inv = (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half)).to(h.device)
            q = rope_half(q, pos, inv, time_dim=1)
            k = rope_half(k, pos, inv, time_dim=1)
            k_new = k[0].reshape(self.H, 1, self.dh).to(k_out.dtype)
            v_new = v[0].reshape(self.H, 1, self.dh).to(v_out.dtype)
            k_out[app_i] = k_out[app_i].index_copy(1, pos, k_new)
            v_out[app_i] = v_out[app_i].index_copy(1, pos, v_new)
            # Slice KV to [0..pos]: avoids full-cap matmul (major speedup at
            # small pos during prefill). pos is a traced tensor input.
            k_all = k_out[app_i][:, : pos[0] + 1].float()  # [H, pos+1, dh]
            v_all = v_out[app_i][:, : pos[0] + 1].float()
            qh = q[0].transpose(0, 1)  # [H, 1, dh]
            scores = torch.matmul(qh, k_all.transpose(-1, -2)) / math.sqrt(self.dh)  # [H,1,pos+1]
            attn = torch.softmax(scores.float(), dim=-1).to(h.dtype)
            a = torch.matmul(attn, v_all).transpose(0, 1).reshape(1, 1, d)
            h = h + F.linear(a, blk.o)
            hh = layer_norm(h, blk.ln2_w, blk.ln2_b)
            f = F.gelu(F.linear(hh, blk.w1), approximate="tanh")
            h = h + F.linear(f, blk.w2)
            if p >= 0 and (app_i + 1 == len(apps) or apps[app_i + 1][1] != p):
                gate = float(m.loop_gate[p]) if m.loop_gate is not None else 0.0
                h = x0 + gate * (h - u)
        last = layer_norm(h[:, -1], m.ln_w, m.ln_b)
        z = F.linear(last, m.zproj)
        return z[0], k_out, v_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=2048)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model = build_backbone(args.gguf)
    step = StepModule(model, cap=args.cap)
    step.eval()

    A = len(model.schedule)
    H, dh = model.hp["heads"], model.hp["d"] // model.hp["heads"]
    tok = torch.tensor([100], dtype=torch.int64)
    x = torch.zeros(96)
    bos = torch.zeros(1)
    is_frame = torch.zeros(1)
    pos = torch.zeros(1, dtype=torch.int64)
    kc = torch.zeros(A, H, args.cap, dh, dtype=torch.float16)
    vc = torch.zeros(A, H, args.cap, dh, dtype=torch.float16)

    path = os.path.join(args.out, f"backbone_step_cap{args.cap}.onnx")
    with torch.no_grad():
        torch.onnx.export(
            step,
            (tok, x, bos, is_frame, pos, kc, vc),
            path,
            input_names=["tok", "x", "bos", "is_frame", "pos", "k_cache", "v_cache"],
            output_names=["z", "k_out", "v_out"],
            opset_version=17,
            do_constant_folding=True,
        )
    print(f"exported {path} ({os.path.getsize(path) / 1048576:.1f} MB)")

    # Parity: torch step vs ONNX step on random-ish state (2 positions).
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    feeds = {
        "tok": tok.numpy(),
        "x": x.numpy(),
        "bos": bos.numpy(),
        "is_frame": is_frame.numpy(),
        "pos": pos.numpy(),
        "k_cache": kc.numpy(),
        "v_cache": vc.numpy(),
    }
    outs = sess.run(None, feeds)
    with torch.no_grad():
        zt, kt, vt = step(tok, x, bos, is_frame, pos, kc, vc)
    print(f"z parity: max|diff| {np.abs(outs[0] - zt.numpy()).max():.2e}")
    print(
        f"k parity: max|diff| {np.abs(outs[1].astype(np.float32) - kt.float().numpy()).max():.2e}"
    )
    print(
        f"v parity: max|diff| {np.abs(outs[2].astype(np.float32) - vt.float().numpy()).max():.2e}"
    )


if __name__ == "__main__":
    main()
