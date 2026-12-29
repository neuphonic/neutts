"""NeuTTS voice encoder (voiceenc) re-implemented in PyTorch.

Faithful port of runtime/src/runtime/models/minitts/voice_encoder.cpp:
- Encoder SEANet: conv0(k, s=1) -> stages x5 { ELU residual (res1,res2 ELU
  sandwich) -> strided down conv (ratios [4,4,5,6,8]) } -> ELU -> last conv.
  Strided convs are implemented as im2col matmuls in C++; here plain
  nn.Conv1d with causal left-pad (k-stride zeros), matching their framing.
- Transformer: 8 layers, LayerNorm(eps from GGUF), fused QKV + half-split
  RoPE, windowed (250) causal attention, GELU-erf FFN, ls scales.
- Head: concat [x0 repeated, x] (4*dim per frame) -> down.weight [512, 4*dim]
  -> y latents [frames, 512].

Input framing (C++ seanet()): convs operate on the WHOLE padded signal
(context frames of zeros prepended per chunk in streaming; batch mode here
prepends `context` zeros once — encode() chunks with `context_` frames of
left context per 12-frame chunk; batch equivalent: zero-pad left by
context_*spf samples and run once).
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _ln(x, w, b, eps):
    # Constant normalized_shape (512) — dynamic x.shape reads break ONNX tracing.
    return F.layer_norm(x, (512,), w, b, eps)


class StridedConv(nn.Module):
    """C++ conv via view+matmul: causal, left-pad (k-stride) zeros, stride s.
    Implemented with F.conv1d directly (nn.Conv1d module tracing fights the
    ONNX exporter via dynamic shape reads)."""

    def __init__(self, weight_torch, bias, stride=1):
        super().__init__()
        cout, cin, k = weight_torch.shape
        self.weight = nn.Parameter(weight_torch.clone())
        self.bias = nn.Parameter(bias.clone()) if bias is not None else None
        self.k = int(k)
        self.stride = int(stride)

    def forward(self, x):
        pad = self.k - self.stride
        if pad > 0:
            x = F.pad(x, (pad, 0))
        return F.conv1d(x, self.weight, self.bias, stride=self.stride)


class EncLayer(nn.Module):
    def __init__(self, w, idx, dim=512, heads=8, eps=1e-5):
        super().__init__()
        p = f"tf.{idx}"
        self.n1 = nn.Parameter(w[p + ".n1"])
        self.n1b = nn.Parameter(w[p + ".n1b"])
        self.qkv = nn.Parameter(w[p + ".qkv"])
        self.o = nn.Parameter(w[p + ".o"])
        self.ls1 = nn.Parameter(w[p + ".ls1"])
        self.n2 = nn.Parameter(w[p + ".n2"])
        self.n2b = nn.Parameter(w[p + ".n2b"])
        self.fc1 = nn.Parameter(w[p + ".fc1"])
        self.fc2 = nn.Parameter(w[p + ".fc2"])
        self.ls2 = nn.Parameter(w[p + ".ls2"])
        self.eps = eps
        self.dim, self.heads = dim, heads
        self.dh = dim // heads


def _rope_half(x, pos, inv_freq, time_dim=1):
    half = x.shape[-1] // 2
    angles = pos.float().unsqueeze(-1) * inv_freq
    view = [1] * x.dim()
    view[time_dim % x.dim()] = x.shape[time_dim]
    view[-1] = half
    cos = torch.cos(angles).view(view)
    sin = torch.sin(angles).view(view)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class VoiceEncoder(nn.Module):
    """Batch encoder: pcm [n] -> y [frames, 512]."""

    def __init__(self, weights, meta):
        super().__init__()
        self.meta = meta
        self.conv0 = StridedConv(weights["conv0.weight"], weights["conv0.bias"], 1)
        self.stages = nn.ModuleList()
        ratios = meta["ratios"]
        idx = 1
        for s, r in enumerate(ratios):
            res1 = StridedConv(weights[f"st{s}.res1.weight"], weights[f"st{s}.res1.bias"], 1)
            res2 = StridedConv(weights[f"st{s}.res2.weight"], weights[f"st{s}.res2.bias"], 1)
            down = StridedConv(weights[f"st{s}.down.weight"], weights[f"st{s}.down.bias"], r)
            self.stages.append(nn.ModuleList([res1, res2, down]))
            idx += 3
        self.last = StridedConv(weights["last.weight"], weights["last.bias"], 1)
        self.layers = nn.ModuleList(
            [
                EncLayer(weights, i, meta["dim"], meta["heads"], meta["eps"])
                for i in range(meta["layers"])
            ]
        )
        self.down_w = nn.Parameter(weights["down.weight"])  # torch [512, 4*dim]
        self.spf = meta["spf"]
        self.context_frames = meta["context_frames"]

    def seanet_batch(self, pcm):
        """pcm [N] -> x [2*frames, dim] (context-skipped like C++ chunking:
        prepend context_frames*spf zeros, run, drop first context output)."""
        x = pcm.view(1, 1, -1)
        x = self.conv0(x)
        for res1, res2, down in self.stages:
            x = x + res2(F.elu(res1(F.elu(x))))
            x = down(F.elu(x))
        x = self.last(F.elu(x))  # [1, dim, T2out]
        return x

    def forward(self, pcm):
        frames = (pcm.shape[-1] + self.spf - 1) // self.spf
        total = frames * self.spf
        if pcm.shape[-1] < total:
            pcm = F.pad(pcm, (0, total - pcm.shape[-1]))
        # Batch equivalent of C++ chunked encode(): causal convs left-pad
        # (k-stride) zeros per conv (StridedConv); chunk boundaries in C++
        # supply real left context = the continuous signal itself here.
        # NO global zero prepend (that double-pads with per-conv pads).
        x = self.seanet_batch(pcm)
        x = x[:, :, : 2 * frames]  # [1, dim, 2*frames]
        return self.transformer(x, frames)

    def transformer(self, x, frames):
        dim = self.meta["dim"]
        heads = self.meta["heads"]
        dh = dim // heads
        window = self.meta["window"]
        xt = x.permute(0, 2, 1)  # [1, 2F, dim]
        T = xt.shape[1]
        pos = torch.arange(T)
        half = dh // 2
        inv = (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half)).to(xt.device)
        idx_q = torch.arange(T).unsqueeze(1)
        idx_k = torch.arange(T).unsqueeze(0)
        diff = idx_q - idx_k
        mask = torch.where(
            (diff >= 0) & (diff < window),
            torch.zeros((), dtype=xt.dtype, device=xt.device),
            torch.full((), float("-inf"), dtype=xt.dtype, device=xt.device),
        )
        for L in self.layers:
            h = _ln(xt, L.n1, L.n1b, L.eps)
            qkv = F.linear(h, L.qkv)
            q = qkv[..., :dim].view(1, T, heads, dh)
            k = qkv[..., dim : 2 * dim].view(1, T, heads, dh)
            v = qkv[..., 2 * dim :].view(1, T, heads, dh)
            q = _rope_half(q, pos, inv)
            k = _rope_half(k, pos, inv)
            qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            scores = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(dh)
            attn = torch.softmax(scores + mask.view(1, 1, T, T).float(), dim=-1).to(xt.dtype)
            a = torch.matmul(attn, vh).transpose(1, 2).reshape(1, T, dim)
            xt = xt + F.linear(a, L.o) * L.ls1
            h = _ln(xt, L.n2, L.n2b, L.eps)
            h = F.gelu(F.linear(h, L.fc1), approximate="none")  # erf GELU
            xt = xt + F.linear(h, L.fc2) * L.ls2
        # head: concat [x0 repeated x2, x] pairs -> [frames, 4*dim] -> down
        pairs = xt.view(1, frames, 2, dim)
        x0 = pairs[:, :, 0:1].expand(-1, -1, 2, -1)
        head_in = torch.cat([x0, pairs], dim=2).reshape(1, frames, 4 * dim)
        return F.linear(head_in, self.down_w)


# ------------------------------------------------------------------- loader


def load_encoder_weights(path):
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from minidec_torch import _dequant_q8_0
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

    def kv(key, cast=str):
        field = reader.fields[key]
        c = field.contents
        vals = c() if callable(c) else c
        if isinstance(vals, (str, bytes, int, float, bool)):
            vals = [vals]
        return [cast(v) for v in vals]

    meta = {
        "dim": int(kv("voiceenc.dim", int)[0]),
        "heads": int(kv("voiceenc.heads", int)[0]),
        "window": int(kv("voiceenc.window", int)[0]),
        "sr": int(kv("voiceenc.sample_rate", int)[0]),
        "eps": float(kv("voiceenc.norm_eps", float)[0]),
        "ratios": [int(x) for x in kv("voiceenc.ratios", int)],
        "layers": int(kv("voiceenc.layers", int)[0]),
    }
    # numpy scalars from GGUF leak into shape math downstream; coerce now.
    meta = {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in meta.items()}

    # spf and context per C++ constructor math
    def conv_shape(name):
        _d, ne, _q = raw[name]
        return [int(x) for x in ne]  # [k*cin, cout] ne order; coerce numpy/float leaks

    convs = []
    ch = 1
    hop = 1
    context = 0
    ne0 = conv_shape("conv0.weight")
    k0 = ne0[0] // 1
    convs.append((k0, 1))
    context = k0 - 1
    ch = ne0[1]
    for s, r in enumerate(meta["ratios"]):
        ne1 = conv_shape(f"st{s}.res1.weight")
        k1 = ne1[0] // ch
        mid = ne1[1]
        ne2 = conv_shape(f"st{s}.res2.weight")
        k2 = ne2[0] // mid
        assert ne2[1] == ch
        context += (k1 - 1) * hop
        ned = conv_shape(f"st{s}.down.weight")
        kd = ned[0] // ch
        context += (kd - r) * hop
        hop *= r
        ch = ned[1]
        convs += [(k1, 1), (k2, 1), (kd, r)]
    nel = conv_shape("last.weight")
    kl = nel[0] // ch
    context += (kl - 1) * hop
    convs.append((kl, 1))
    spf = 2 * hop
    meta["spf"] = spf
    meta["context_frames"] = (context + spf - 1) // spf
    meta["conv_kernels"] = convs

    w = {}

    def put_linear(name):
        w[name] = torch.from_numpy(np.ascontiguousarray(as_np(name)).copy())

    def put_conv(name, cin):
        # GGUF weight [k*cin, cout] -> numpy [cout, k*cin] -> torch [cout, cin, k]
        # im2col order in C++: view [k*cin, T/s] with k-major (ggml ne0=k*cin
        # contiguous: element (tap*cin + c)). nn.Conv1d wants [cout, cin, k]:
        # numpy [cout, k*cin] -> [cout, k, cin] -> permute.
        cin = int(cin)
        arr = as_np(name)  # numpy [cout, k*cin]
        cout, kcin = int(arr.shape[0]), int(arr.shape[1])
        k = kcin // cin
        t = arr.reshape(cout, k, cin).transpose(0, 2, 1)  # [cout, cin, k]
        w[name] = torch.from_numpy(np.ascontiguousarray(t).copy())

    put_conv("conv0.weight", 1)
    ch = raw["conv0.weight"][1][1]
    for s, r in enumerate(meta["ratios"]):
        put_conv(f"st{s}.res1.weight", ch)
        mid = raw[f"st{s}.res1.weight"][1][1]
        put_conv(f"st{s}.res2.weight", mid)
        put_conv(f"st{s}.down.weight", ch)
        ch = raw[f"st{s}.down.weight"][1][1]
    put_conv("last.weight", ch)
    for name in ("conv0.bias", "last.bias") + tuple(
        f"st{s}.{part}.bias"
        for s in range(len(meta["ratios"]))
        for part in ("res1", "res2", "down")
    ):
        w[name] = torch.from_numpy(np.ascontiguousarray(as_np(name)).copy())
    for layer_i in range(meta["layers"]):
        for suffix in ("qkv", "o", "fc1", "fc2"):
            put_linear(f"tf.{layer_i}.{suffix}")
        for suffix in ("n1", "n1b", "ls1", "n2", "n2b", "ls2"):
            w[f"tf.{layer_i}.{suffix}"] = torch.from_numpy(
                np.ascontiguousarray(as_np(f"tf.{layer_i}.{suffix}")).copy()
            )
    put_linear("down.weight")
    return w, meta


def build_encoder(gguf_path):
    w, meta = load_encoder_weights(gguf_path)
    model = VoiceEncoder(w, meta)
    model.eval()
    return model
