"""NeuTTS Mini 1 backbone (minitts) re-implemented in PyTorch.

Faithful port of runtime/src/runtime/models/minitts/minitts.cpp:
- Embedding + frame-input projection: xs = emb[ids] + inp(x) (+ bos addends)
- Scheduled blocks (range loop: blocks 3-5 get a second gated pass):
  LayerNorm(eps=1e-5) pre-norm, fused QKV, half-split RoPE (dh=64),
  causal attention w/ KV cache, GELU-tanh FFN (single w1/w2, NOT gated),
  loop blend x = x0 + gate[p]*(x - u) at pass boundaries.
- z output: last-position LayerNorm(ln) -> zproj (512->128).
- Event head: ev_w linear -> 111 logits (FRAME/EOS/START0../DUR0..).
- FlowHead: cond(zg) + time_emb -> silu -> 4 AdaLN blocks
  (scale/shift/gate from ada.1) -> final AdaLN (fada) -> h_out velocity;
  Euler x += v/steps (steps=4).
- Frames: x_of_y / y_of_x via frames.down_t/up_t (512x96) + mean + scale;
  post() affine rescale in x-space (post_a/post_b, tag 'af02H').
- Generation: CFG guide zg = zt + text*(zc-zt) + voice*(zc-zv)
  (settings text=1.0/voice=0.3 -> use_t False, so zg = zc + 0.3*(zc-zv)),
  Grammar-masked Gumbel-argmax event sampling, ref-gap pause handling
  simplified (no CoreML prefill candidates; CPU path semantics).

Verification harness (backbone_harness.cpp) dumps native traces; this module
must match prefill z's and per-step (lg, lc, x) within Q8_0 tolerance.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# GGUF ids layout (minitts.h): FRAME=0 EOS=1 START0=2 END0=6 DUR0=10
FRAME, EOS, START0, END0, DUR0, DUR_MAX = 0, 1, 2, 6, 10, 100
NE = DUR0 + DUR_MAX + 1  # 111
F_SEC, RES_SEC = 0.08, 0.02  # frame seconds, resolution seconds (minitts.h F/RES)


def layer_norm(x, weight, bias, eps=1e-5):
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)


def gelu_tanh(x):
    return F.gelu(x, approximate="tanh")


def rope_half(x, pos, inv_freq, time_dim=-2):
    half = x.shape[-1] // 2
    angles = pos.float().unsqueeze(-1) * inv_freq
    view = [1] * x.dim()
    view[time_dim % x.dim()] = x.shape[time_dim]
    view[-1] = half
    cos = torch.cos(angles).view(view)
    sin = torch.sin(angles).view(view)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Block(nn.Module):
    def __init__(self, w, idx, dim=512, heads=8):
        super().__init__()
        p = f"blocks.{idx}"
        self.ln1_w = nn.Parameter(w[p + ".ln1.weight"])
        self.ln1_b = nn.Parameter(w[p + ".ln1.bias"])
        self.qkv = nn.Parameter(w[p + ".qkv.weight"])  # torch [3d, d]
        self.o = nn.Parameter(w[p + ".o.weight"])  # torch [d, d]
        self.ln2_w = nn.Parameter(w[p + ".ln2.weight"])
        self.ln2_b = nn.Parameter(w[p + ".ln2.bias"])
        self.w1 = nn.Parameter(w[p + ".w1.weight"])  # torch [ffn, d]
        self.w2 = nn.Parameter(w[p + ".w2.weight"])  # torch [d, ffn]
        self.dim, self.heads = dim, heads
        self.dh = dim // heads


class HeadBlock(nn.Module):
    def __init__(self, w, idx):
        super().__init__()
        p = f"head.blocks.{idx}"
        self.ln_w = nn.Parameter(w[p + ".ln.weight"])
        self.ln_b = nn.Parameter(w[p + ".ln.bias"])
        self.mlp0_w = nn.Parameter(w[p + ".mlp.0.weight"])
        self.mlp0_b = nn.Parameter(w[p + ".mlp.0.bias"])
        self.mlp2_w = nn.Parameter(w[p + ".mlp.2.weight"])
        self.mlp2_b = nn.Parameter(w[p + ".mlp.2.bias"])
        self.ada_w = nn.Parameter(w[p + ".ada.1.weight"])  # torch [3W, W]
        self.ada_b = nn.Parameter(w[p + ".ada.1.bias"])


class MiniBackbone(nn.Module):
    def __init__(self, w, hp):
        super().__init__()
        self.hp = hp
        self.emb = nn.Parameter(w["emb.weight"])  # torch [4183, 512]
        self.inp = nn.Parameter(w["inp.weight"])  # torch [512, 96]
        self.bos = nn.Parameter(w["bos"])  # [512]
        self.ln_w = nn.Parameter(w["ln.weight"])
        self.ln_b = nn.Parameter(w["ln.bias"])
        self.zproj = nn.Parameter(w["zproj.weight"])  # torch [128, 512]
        self.ev_w = nn.Parameter(w["ev.weight"])  # torch [111, 128]
        self.ev_b = nn.Parameter(w["ev.bias"])
        self.blocks = nn.ModuleList(
            [Block(w, i, hp["d"], hp["heads"]) for i in range(hp["layers"])]
        )
        self.loop_gate = w.get("loop_gate")  # [n_gates] or None
        self.schedule = hp["schedule"]  # [(block, pass), ...]
        # Flow head
        self.h_inp_w = nn.Parameter(w["head.inp.weight"])  # torch [512, 96]
        self.h_inp_b = nn.Parameter(w["head.inp.bias"])
        self.h_cond_w = nn.Parameter(w["head.cond.weight"])  # torch [512, 128]
        self.h_cond_b = nn.Parameter(w["head.cond.bias"])
        self.h_fada_w = nn.Parameter(w["head.fada.1.weight"])  # torch [2W, W]
        self.h_fada_b = nn.Parameter(w["head.fada.1.bias"])
        self.h_out_w = nn.Parameter(w["head.out.weight"])  # torch [96, 512]
        self.h_out_b = nn.Parameter(w["head.out.bias"])
        self.hblocks = nn.ModuleList([HeadBlock(w, i) for i in range(hp["head_depth"])])
        self.time_emb = _compute_time_emb(w, hp)  # [S, W] buffer-like tensor
        # Frames
        self.fr_mean = nn.Parameter(w["frames.mean"])  # [512]
        self.fr_down = nn.Parameter(w["frames.down_t"])  # torch [96, 512]
        self.fr_up = nn.Parameter(w["frames.up_t"])  # torch [512, 96]

    # ------------------------------------------------------------- blocks

    def _block_forward(self, blk, x, pos, kv):
        """x [1, T, d] (batch 1); kv = (k_cache [1,H,P,dh], v_cache) or None.
        Returns (out, k_new, v_new). pos: absolute positions [T]."""
        d, dh, heads = blk.dim, blk.dh, blk.heads
        h = layer_norm(x, blk.ln1_w, blk.ln1_b)
        qkv = F.linear(h, blk.qkv)
        b, t, _ = x.shape
        q = qkv[..., :d].view(b, t, heads, dh)
        k = qkv[..., d : 2 * d].view(b, t, heads, dh)
        v = qkv[..., 2 * d :].view(b, t, heads, dh)
        half = dh // 2
        inv = (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half)).to(x.device)
        q = rope_half(q, pos, inv, time_dim=1)
        k = rope_half(k, pos, inv, time_dim=1)
        kh, vh = k.transpose(1, 2), v.transpose(1, 2)
        if kv is not None and kv[0] is not None:
            kh = torch.cat([kv[0], kh], dim=2)
            vh = torch.cat([kv[1], vh], dim=2)
        qh = q.transpose(1, 2)
        scores = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(dh)
        # causal mask over total length
        total = kh.shape[2]
        start = total - t
        idx_q = torch.arange(start, start + t, device=x.device).unsqueeze(1)
        idx_k = torch.arange(total, device=x.device).unsqueeze(0)
        mask = torch.where(
            idx_k <= idx_q,
            torch.zeros((), dtype=x.dtype, device=x.device),
            torch.full((), float("-inf"), dtype=x.dtype, device=x.device),
        )
        attn = torch.softmax(scores + mask.view(1, 1, t, total).float(), dim=-1).to(x.dtype)
        a = torch.matmul(attn, vh).transpose(1, 2).reshape(b, t, d)
        x = x + F.linear(a, blk.o)
        h = layer_norm(x, blk.ln2_w, blk.ln2_b)
        f = gelu_tanh(F.linear(h, blk.w1))
        x = x + F.linear(f, blk.w2)
        return x, (kh, vh)

    def run_branch(self, ids, xs=None, bos_mask=None, kv_states=None, pos0=0):
        """Run one branch segment through the scheduled blocks.

        ids: [T] int64 token ids (FRAME_IN positions may be 0 with xs given).
        xs: [T, 96] frame inputs or None.
        bos_mask: [T] bool, add bos embedding where True.
        kv_states: list per app index... NOTE KV is per *block*, but schedule
        revisits blocks (loop pass): native stores KV per scheduled app index
        (k_[l] indexed by app position l, see Branch.reserve: L = schedule.size()).
        Returns (z [128], kv_states, total_len).
        """
        t = len(ids)
        x = self.emb[ids]  # [T, d]
        if xs is not None:
            x = x + F.linear(xs.float(), self.inp)
        if bos_mask is not None:
            x = x + bos_mask.float().unsqueeze(-1) * self.bos
        x = x.unsqueeze(0)  # [1, T, d]
        pos = torch.arange(pos0, pos0 + t)
        if kv_states is None:
            kv_states = [None] * len(self.schedule)
        x0 = u = None
        apps = self.schedule
        for app_i, (blk_idx, p) in enumerate(apps):
            if p >= 0 and (app_i == 0 or apps[app_i - 1][1] != p):
                x0 = x
                u = x
            blk = self.blocks[blk_idx]
            x, kv_states[app_i] = self._block_forward(blk, x, pos, kv_states[app_i])
            if p >= 0 and (app_i + 1 == len(apps) or apps[app_i + 1][1] != p):
                gate = float(self.loop_gate[p]) if self.loop_gate is not None else 0.0
                x = x0 + gate * (x - u)
        last = layer_norm(x[:, -1], self.ln_w, self.ln_b)
        z = F.linear(last, self.zproj)[0]
        return z, kv_states, pos0 + t

    # ------------------------------------------------------------ flow head

    def event_logits(self, zg, zc):
        """zg/zc [128] -> (lg, lc) [111] each (ev head applied to both)."""
        return F.linear(zg, self.ev_w, self.ev_b), F.linear(zc, self.ev_w, self.ev_b)

    def flow(self, zg, x0):
        """FlowHead::flow: zg [128], x0 [96] (noise*temp) -> x [96] after S Euler steps."""
        hp = self.hp
        W = hp["head_width"]
        S = hp["steps"]
        cz = F.linear(zg, self.h_cond_w, self.h_cond_b)
        sy = F.silu(self.time_emb + cz.unsqueeze(0))  # [S, W]
        # Per-step conditioning: ada = [shift(W), scale_raw(W), gate(W)];
        # C++ applies ggml_scale_bias(..., 1.0, 1.0) to the scale slice, i.e.
        # effective scale = scale_raw + 1. Final fada: [shift(W), scale_raw(W)]
        # with scale = scale_raw + 1 as well.
        x = x0
        for i in range(S):
            h = F.linear(x, self.h_inp_w, self.h_inp_b)
            sy_i = sy[i]
            for blk in self.hblocks:
                a = F.linear(sy_i, blk.ada_w, blk.ada_b)  # [3W]: shift, scale, gate parts
                sh = a[:W]
                sc = a[W : 2 * W] + 1.0
                g = a[2 * W :]
                t = F.layer_norm(h, (h.shape[-1],), blk.ln_w, blk.ln_b, 1e-6)
                t = t * sc + sh
                t = F.silu(F.linear(t, blk.mlp0_w, blk.mlp0_b))
                t = F.linear(t, blk.mlp2_w, blk.mlp2_b)
                h = h + g * t
            f = F.linear(sy_i, self.h_fada_w, self.h_fada_b)  # [2W]
            f_sh, f_sc = f[:W], f[W:] + 1.0
            o = F.layer_norm(h, (h.shape[-1],), None, None, 1e-6) * f_sc + f_sh
            v = F.linear(o, self.h_out_w, self.h_out_b)
            x = x + v / float(S)
        return x

    # --------------------------------------------------------------- frames

    def x_of_y(self, y):
        """y [n, 512] -> x [n, 96]: ((y-mean) @ down_t) / scale. (frame_dots in
        double; float32 here — harness gate tolerances cover it.)"""
        return ((y - self.fr_mean) @ self.fr_down.t()) / self.hp["frames_scale"]

    def y_of_x(self, x):
        return self.fr_mean + (x * self.hp["frames_scale"]) @ self.fr_up.t()

    def post(self, y):
        """post(): affine rescale in x-space via down/up round trip."""
        if not self.hp.get("post_a"):
            return y
        xs = (y - self.fr_mean) @ self.fr_down.t()
        dx = self.hp["_post_a_t"] * xs + self.hp["_post_b_t"] - xs
        return y + dx @ self.fr_up.t()


def _compute_time_emb(w, hp):
    """Mirror compute_time_emb: per-step s: t=s/S, [cos,sin] -> mlp0(silu) ->
    mlp2 -> standardize (biased? uses W-1 Bessel) * alpha."""
    freq = w["head.times.0.freq"]
    w0, b0 = w["head.times.0.mlp.0.weight"], w["head.times.0.mlp.0.bias"]
    w2, b2 = w["head.times.0.mlp.2.weight"], w["head.times.0.mlp.2.bias"]
    alpha = w["head.times.0.mlp.3.alpha"]
    S, W = hp["steps"], hp["head_width"]
    rows = []
    for s in range(S):
        t = s / S
        angles = t * freq
        inp = torch.cat([torch.cos(angles), torch.sin(angles)])
        h1 = F.silu(F.linear(inp, w0, b0))
        h2 = F.linear(h1, w2, b2)
        mean = h2.mean()
        var = ((h2 - mean) ** 2).sum() / (W - 1)
        den = torch.sqrt(var + 1e-5)
        rows.append(h2 * alpha / den)
    return torch.stack(rows)


# ------------------------------------------------------------------- loader


def _schedule_from_loop(a, b, n, use, mode, layers=9):
    apps = []
    if mode == "each":
        for i in range(layers):
            apps.append((i, -1))
            if a <= i < b:
                for k in range(use):
                    apps.append((i, (i - a) * n + k))
    else:  # range
        for i in range(b):
            apps.append((i, -1))
        for p in range(use):
            for i in range(a, b):
                apps.append((i, p))
        for i in range(b, layers):
            apps.append((i, -1))
    return apps


def load_backbone_weights(path):
    """GGUF -> torch-layout weights dict (dequant Q8_0 via minidec loader style)."""
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from minidec_torch import _dequant_q8_0  # reuse verified dequantizer
    from gguf import GGUFReader

    reader = GGUFReader(path)
    raw = {}
    for t in reader.tensors:
        raw[t.name] = (t.data, list(t.shape), str(getattr(t.tensor_type, "name", t.tensor_type)))

    def as_np(name):
        data, ne, qt = raw[name]
        if qt == "Q8_0":
            return _dequant_q8_0(
                (
                    np.asarray(data).tobytes()
                    if not isinstance(data, (bytes, bytearray))
                    else bytes(data)
                ),
                ne,
            )
        arr = np.asarray(data, dtype=np.float32)
        exp = tuple(reversed(ne))
        assert arr.shape == exp, f"{name}: {arr.shape} != {exp}"
        return arr

    def f32(name):
        return torch.from_numpy(np.ascontiguousarray(as_np(name)).copy())

    def kv(key, cast=str):
        field = reader.fields[key]
        c = field.contents
        vals = c() if callable(c) else c
        if isinstance(vals, (str, bytes, int, float, bool)):
            vals = [vals]
        return [cast(v) for v in vals]

    hp = {
        "tok_vocab": int(kv("minitts.tok_vocab", int)[0]),
        "xdim": int(kv("minitts.xdim", int)[0]),
        "d": int(kv("minitts.d", int)[0]),
        "layers": int(kv("minitts.layers", int)[0]),
        "heads": int(kv("minitts.heads", int)[0]),
        "ffn": int(kv("minitts.ffn", int)[0]),
        "head_depth": int(kv("minitts.head_depth", int)[0]),
        "head_width": int(kv("minitts.head_width", int)[0]),
        "z_dim": int(kv("minitts.z_dim", int)[0]),
        "table": int(kv("minitts.table_size", int)[0]),
        "lang0": int(kv("minitts.ids.lang0", int)[0]),
        "text_unit": int(kv("minitts.ids.text_unit", int)[0]),
        "timestamps": int(kv("minitts.ids.timestamps", int)[0]),
        "ev0": int(kv("minitts.ids.ev0", int)[0]),
        "n_ipa": (
            int(kv("minitts.ids.n_ipa", int)[0]) if "minitts.ids.n_ipa" in reader.fields else 0
        ),
        "languages": kv("minitts.languages", str),
        "frames_scale": float(kv("minitts.frames.scale", float)[0]),
        "steps": int(kv("minitts.settings.steps", int)[0]),
        "temp": float(kv("minitts.settings.temp", float)[0]),
        "text": float(kv("minitts.settings.text", float)[0]),
        "voice": float(kv("minitts.settings.voice", float)[0]),
        "ref_gap": (
            bool(kv("minitts.settings.ref_gap")[0])
            if "minitts.settings.ref_gap" in reader.fields
            else False
        ),
        "dur_floor": (
            int(kv("minitts.settings.dur_floor", int)[0])
            if "minitts.settings.dur_floor" in reader.fields
            else 0
        ),
        "event_temp": (
            float(kv("minitts.settings.event_temp", float)[0])
            if "minitts.settings.event_temp" in reader.fields
            else 1.0
        ),
        "max_frames_cap": int(kv("minitts.settings.max_frames_cap", int)[0]),
        "r50": [float(x) for x in kv("minitts.settings.r50", float)],
    }
    # loop schedule
    if "minitts.loop.a" in reader.fields:
        a = int(kv("minitts.loop.a", int)[0])
        b = int(kv("minitts.loop.b", int)[0])
        n = int(kv("minitts.loop.n", int)[0])
        use = int(kv("minitts.loop.use", int)[0])
        mode = kv("minitts.loop.mode", str)[0]
        hp["schedule"] = _schedule_from_loop(a, b, n, use, mode, hp["layers"])
    else:
        hp["schedule"] = [(i, -1) for i in range(hp["layers"])]
    if "minitts.post.a" in reader.fields:
        hp["post_a"] = [float(x) for x in kv("minitts.post.a", float)]
        hp["_post_a_t"] = torch.tensor(hp["post_a"], dtype=torch.float32)
        hp["_post_b_t"] = torch.tensor(
            [float(x) for x in kv("minitts.post.b", float)], dtype=torch.float32
        )

    w = {}
    # Linears: numpy [out, in] == torch layout.
    linear_names = [
        "inp.weight",
        "zproj.weight",
        "ev.weight",
        "head.inp.weight",
        "head.cond.weight",
        "head.fada.1.weight",
        "head.out.weight",
        "frames.down_t",
        "frames.up_t",
        "head.times.0.mlp.0.weight",
        "head.times.0.mlp.2.weight",
        "loop_gate",
    ]
    for i in range(hp["layers"]):
        linear_names += [
            f"blocks.{i}.qkv.weight",
            f"blocks.{i}.o.weight",
            f"blocks.{i}.w1.weight",
            f"blocks.{i}.w2.weight",
        ]
    for i in range(hp["head_depth"]):
        linear_names += [
            f"head.blocks.{i}.mlp.0.weight",
            f"head.blocks.{i}.mlp.2.weight",
            f"head.blocks.{i}.ada.1.weight",
        ]
    for name in linear_names:
        if name in raw:
            w[name] = f32(name)
    # Embedding: GGUF [512, 4183] -> numpy [4183, 512] == torch rows.
    w["emb.weight"] = f32("emb.weight")
    # Vectors.
    vec_names = [
        "bos",
        "ln.weight",
        "ln.bias",
        "ev.bias",
        "head.inp.bias",
        "head.cond.bias",
        "head.fada.1.bias",
        "head.out.bias",
        "frames.mean",
        "head.times.0.freq",
        "head.times.0.mlp.0.bias",
        "head.times.0.mlp.2.bias",
        "head.times.0.mlp.3.alpha",
    ]
    for i in range(hp["layers"]):
        vec_names += [
            f"blocks.{i}.ln1.weight",
            f"blocks.{i}.ln1.bias",
            f"blocks.{i}.ln2.weight",
            f"blocks.{i}.ln2.bias",
        ]
    for i in range(hp["head_depth"]):
        vec_names += [
            f"head.blocks.{i}.ln.weight",
            f"head.blocks.{i}.ln.bias",
            f"head.blocks.{i}.mlp.0.bias",
            f"head.blocks.{i}.mlp.2.bias",
            f"head.blocks.{i}.ada.1.bias",
        ]
    for name in vec_names:
        w[name] = f32(name)
    return w, hp


def build_backbone(gguf_path):
    w, hp = load_backbone_weights(gguf_path)
    model = MiniBackbone(w, hp)
    model.eval()
    return model
