"""Export the backbone BATCH prefill graph (full-sequence -> z + KV).

One call processes a whole prompt sequence (padded to fixed T), replacing
~250 single-position step calls during prefill. KV output is returned in
step-graph layout so generation can continue with backbone_step.

Inputs : ids [T] int64, xs [T,96] f32, bos [T] f32 (0/1 per position),
         lengths [1] int64 (valid length; padding masked out)
Outputs: z [128] f32 (at last valid position),
         k_out [A,H,CAP,dh] f16, v_out [A,H,CAP,dh] f16 (filled, rest zero)

Usage (in .venv_onnx):
    python export_backbone_prefill.py --gguf <...> --out <dir> --seq 512 --cap 1024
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


class PrefillModule(nn.Module):
    def __init__(self, model, seq=512, cap=1024):
        super().__init__()
        self.m = model
        self.seq = seq
        self.cap = cap
        self.A = len(model.schedule)
        self.H = model.hp["heads"]
        self.dh = model.hp["d"] // model.hp["heads"]

    def forward(self, ids, xs, bos, lengths):
        m = self.m
        hp = m.hp
        d = hp["d"]
        T = self.seq
        x = m.emb[ids] + F.linear(xs, m.inp) * (xs.abs().sum(dim=-1, keepdim=True) > 0).float()
        x = x + bos.unsqueeze(-1) * m.bos
        x = x.unsqueeze(0)  # [1, T, d]
        pos = torch.arange(T, device=x.device)
        half = self.dh // 2
        inv = (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half)).to(x.device)
        # causal + padding mask
        idx_q = torch.arange(T, device=x.device).unsqueeze(1)
        idx_k = torch.arange(T, device=x.device).unsqueeze(0)
        mask = torch.where(
            (idx_k <= idx_q) & (idx_k < lengths[0]),
            torch.zeros((), dtype=x.dtype, device=x.device),
            torch.full((), float("-inf"), dtype=x.dtype, device=x.device),
        )
        k_out = torch.zeros(self.A, self.H, self.cap, self.dh, dtype=torch.float16, device=x.device)
        v_out = torch.zeros(self.A, self.H, self.cap, self.dh, dtype=torch.float16, device=x.device)
        x0 = u = None
        apps = m.schedule
        for app_i, (blk_idx, p) in enumerate(apps):
            if p >= 0 and (app_i == 0 or apps[app_i - 1][1] != p):
                x0 = x
                u = x
            blk = m.blocks[blk_idx]
            h = layer_norm(x, blk.ln1_w, blk.ln1_b)
            qkv = F.linear(h, blk.qkv)
            q = qkv[..., :d].view(1, T, self.H, self.dh)
            k = qkv[..., d : 2 * d].view(1, T, self.H, self.dh)
            v = qkv[..., 2 * d :].view(1, T, self.H, self.dh)
            q = rope_half(q, pos, inv, time_dim=1)
            k = rope_half(k, pos, inv, time_dim=1)
            kh = k.transpose(1, 2)  # [1,H,T,dh]
            vh = v.transpose(1, 2)
            qh = q.transpose(1, 2)
            scores = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(self.dh)
            attn = torch.softmax(scores + mask.view(1, 1, T, T).float(), dim=-1).to(x.dtype)
            a = torch.matmul(attn, vh).transpose(1, 2).reshape(1, T, d)
            x = x + F.linear(a, blk.o)
            h = layer_norm(x, blk.ln2_w, blk.ln2_b)
            f = F.gelu(F.linear(h, blk.w1), approximate="tanh")
            x = x + F.linear(f, blk.w2)
            if p >= 0 and (app_i + 1 == len(apps) or apps[app_i + 1][1] != p):
                gate = float(m.loop_gate[p]) if m.loop_gate is not None else 0.0
                x = x0 + gate * (x - u)
            # store KV for this app (first T positions, zero-padded to cap)
            kk = kh[0][:, : self.cap].to(torch.float16)
            vv = vh[0][:, : self.cap].to(torch.float16)
            if kk.shape[1] < self.cap:
                kk = F.pad(kk, (0, 0, 0, self.cap - kk.shape[1]))
                vv = F.pad(vv, (0, 0, 0, self.cap - vv.shape[1]))
            k_out[app_i] = kk
            v_out[app_i] = vv
        last_idx = lengths[0] - 1
        last = x[0, last_idx]
        z = F.linear(layer_norm(last, m.ln_w, m.ln_b), m.zproj)
        return z, k_out, v_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--cap", type=int, default=1024)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model = build_backbone(args.gguf)
    mod = PrefillModule(model, seq=args.seq, cap=args.cap)
    mod.eval()

    T = args.seq
    ids = torch.randint(0, 4000, (T,), dtype=torch.int64)
    xs = torch.zeros(T, 96)
    bos = torch.zeros(T)
    bos[200] = 1.0
    lengths = torch.tensor([250], dtype=torch.int64)

    path = os.path.join(args.out, f"backbone_prefill_seq{T}_cap{args.cap}.onnx")
    with torch.no_grad():
        torch.onnx.export(
            mod,
            (ids, xs, bos, lengths),
            path,
            input_names=["ids", "xs", "bos", "lengths"],
            output_names=["z", "k_out", "v_out"],
            opset_version=17,
            do_constant_folding=True,
        )
    print(f"exported {path} ({os.path.getsize(path) / 1048576:.1f} MB)")

    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    outs = sess.run(
        None, {"ids": ids.numpy(), "xs": xs.numpy(), "bos": bos.numpy(), "lengths": lengths.numpy()}
    )
    with torch.no_grad():
        zt, kt, vt = mod(ids, xs, bos, lengths)
    print(f"z parity: max|diff| {np.abs(outs[0] - zt.numpy()).max():.2e}")
    print(
        f"k parity: max|diff| {np.abs(outs[1].astype(np.float32) - kt.float().numpy()).max():.2e}"
    )
    print(
        f"v parity: max|diff| {np.abs(outs[2].astype(np.float32) - vt.float().numpy()).max():.2e}"
    )


if __name__ == "__main__":
    main()
