"""NeuTTS Mini 1 decoder (minidec) re-implemented in PyTorch (batch reference).

Faithful port of runtime/src/runtime/models/minitts/minidec.cpp + ops.cpp:
- latent_in:  z = y @ W_inv ; inp = ((z @ W_rvq) - mean) / std     (per-frame)
- input proj: x = inp @ W_inp + b                                    [B,n,512]
- input x2 upsample (overlap-add): Z3[c][j][t] = x[t,c] * up[c, j],
  j in 0..3, out[t*2+i] = Z3[i][t] + Z3[2+i][t-1] + up_b  (t=0: prev=0)
- 2 transformer layers: RMSNorm + fused QKV + half-split RoPE, sliding
  window (96 steps of the 2n stream) attention, gated GELU FFN, ls scales,
  final RMSNorm. Batch mode attends over the whole 2n stream with the
  causal window mask (identical math to the streaming KV-cache path).
- SEANet: conv0(k3) -> 4 stages { Snake -> linear upsample+overlap-add
  (ratios 8,6,5,4) -> 3 residual blocks (Snake, conv k3 dil 1/3/9, Snake,
  pointwise) } -> Snake -> out conv(k7) -> tanh. 1920 samples / frame.

GGUF layout notes (verified against tensor shapes in the GGUF):
- gguf-py exposes arrays in numpy order = reversed ne order.
- Linear weights are stored [in, out] (ne0=in). PyTorch F.linear wants
  [out, in], so loader transposes: W_torch = W_gguf.T (numpy [out, in]).
- Conv weights stored [cin, cout, k] (ne0..ne2); nn.Conv1d wants
  [cout, cin, k] -> transpose (1, 0, 2) in numpy terms.
- Pointwise conv2 stored [cin, cout] -> treated as linear [out, in] = T.
- up.weight stage tensors stored [cin, 2*r*cout]; applied as
  z[t] = x[t] @ W  -> [T, 2*r*cout], reshaped [cout, 2r, T] in ggml order.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- primitives


def snake(x, alpha, inv):
    """x [B,C,T]; alpha/inv [C]. out = x + inv * sin(alpha*x)^2"""
    s = torch.sin(alpha.view(1, -1, 1) * x)
    return x + inv.view(1, -1, 1) * s * s


def rms_norm(x, weight, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


def rope_half(x, pos, inv_freq, time_dim=-2):
    """x [..., T, D] with time axis `time_dim`; pos [T]; inv_freq [D/2].

    Half-split RoPE (ops.cpp): out1 = x1*cos - x2*sin; out2 = x1*sin + x2*cos
    where x1/x2 are the first/second halves of the last dim.
    """
    half = x.shape[-1] // 2
    angles = pos.float().unsqueeze(-1) * inv_freq  # [T, half]
    # Build broadcast view: all dims 1 except time_dim -> T, last -> half.
    view = [1] * x.dim()
    view[time_dim % x.dim()] = x.shape[time_dim]
    view[-1] = half
    cos = torch.cos(angles).view(view)
    sin = torch.sin(angles).view(view)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def overlap_add(z, tail, bias):
    """z: [B, C, 2r, T] (ggml [C, 2r, T]); tail: [B, C, r] previous overlap.

    out[:, :, t*r+i] = z[:, :, i, t] + (z[:, :, r+i, t-1] or tail) (+bias)
    Returns (out [B, C, r*T], new_tail [B, C, r]).
    """
    r2, t = z.shape[2], z.shape[3]
    r = r2 // 2
    first = z[:, :, :r, 0] + tail
    parts = [first.unsqueeze(-1)]
    if t > 1:
        parts.append(z[:, :, :r, 1:] + z[:, :, r:, :-1])
    out = torch.cat(parts, dim=-1) if t > 1 else first.unsqueeze(-1)
    if bias is not None:
        out = out + bias.view(1, -1, 1, 1)
    # ggml output layout is [C, r*T] with t-major flattening: (t, i) at t*r+i.
    # Our tensor is [B, C, r, T] -> permute to [B, C, T, r] before flattening.
    out = out.permute(0, 1, 3, 2).reshape(z.shape[0], z.shape[1], r * t)
    return out, z[:, :, r:, -1]


# ------------------------------------------------------------------ modules


class Conv1d(nn.Module):
    """nn.Conv1d from a GGUF [cin, cout, k] weight (loader supplies torch layout)."""

    def __init__(self, weight_torch, bias, dilation=1):
        super().__init__()
        cout, cin, k = weight_torch.shape
        self.conv = nn.Conv1d(cin, cout, k, dilation=dilation, bias=bias is not None)
        with torch.no_grad():
            self.conv.weight.copy_(weight_torch)
            if bias is not None:
                self.conv.bias.copy_(bias)
        self.k, self.dil, self.cin = k, dilation, cin

    def forward(self, x):
        # Causal conv (C++ prepends history): left-pad (k-1)*dil zeros.
        pad = (self.k - 1) * self.dil
        if pad > 0:
            x = F.pad(x, (pad, 0))
        return self.conv(x)


class ResBlock(nn.Module):
    def __init__(self, w, prefix, dilation):
        super().__init__()
        self.a1_alpha = nn.Parameter(w[prefix + ".a1.alpha"])
        self.a1_inv = nn.Parameter(w[prefix + ".a1.inv"])
        self.c1 = Conv1d(w[prefix + ".conv1.weight"], w[prefix + ".conv1.bias"], dilation)
        self.a2_alpha = nn.Parameter(w[prefix + ".a2.alpha"])
        self.a2_inv = nn.Parameter(w[prefix + ".a2.inv"])
        self.w2 = nn.Parameter(w[prefix + ".conv2.weight"])  # torch [out, in]
        self.b2 = nn.Parameter(w[prefix + ".conv2.bias"])

    def forward(self, x):
        y = snake(x, self.a1_alpha, self.a1_inv)
        y = self.c1(y)
        y = snake(y, self.a2_alpha, self.a2_inv)
        y = F.linear(y.transpose(1, 2), self.w2).transpose(1, 2) + self.b2.view(1, -1, 1)
        return x + y


class Stage(nn.Module):
    def __init__(self, w, idx, ratio, cin, cout, extra_res=2):
        super().__init__()
        p = f"st{idx}"
        self.act_alpha = nn.Parameter(w[p + ".act.alpha"])
        self.act_inv = nn.Parameter(w[p + ".act.inv"])
        self.up_w = nn.Parameter(w[p + ".up.weight"])  # torch [out=2*r*cout, in=cin]
        self.up_b = nn.Parameter(w[p + ".up.bias"])
        self.r, self.cin, self.cout = ratio, cin, cout
        self.res = nn.ModuleList()
        dil = 1
        for u in range(1 + extra_res):
            self.res.append(ResBlock(w, f"{p}.res{u}", dil))
            dil *= 3

    def forward(self, x):
        x = snake(x, self.act_alpha, self.act_inv)  # [B, cin, T]
        z = F.linear(x.transpose(1, 2), self.up_w)  # [B, T, 2*r*cout]
        b, t = z.shape[0], z.shape[1]
        # ggml reshape [cout, 2r, T]: flat index within t is c + cout*j
        # (cout fastest), NOT c*2r + j. View as [B, T, 2r, cout] then permute.
        z3 = z.view(b, t, 2 * self.r, self.cout).permute(0, 3, 2, 1).contiguous()
        tail = torch.zeros(b, self.cout, self.r, dtype=z3.dtype, device=z3.device)
        x, _ = overlap_add(z3, tail, self.up_b)
        for block in self.res:
            x = block(x)
        return x


class TFBlock(nn.Module):
    def __init__(self, w, idx, dim=512, heads=8):
        super().__init__()
        p = f"tf.{idx}"
        self.n1 = nn.Parameter(w[p + ".n1"])
        self.n2 = nn.Parameter(w[p + ".n2"])
        self.qkv = nn.Parameter(w[p + ".qkv"])  # torch [3*dim, dim]
        self.o = nn.Parameter(w[p + ".o"])  # torch [dim, dim]
        self.w1g = nn.Parameter(w[p + ".w1g"])  # torch [ff, dim]
        self.w1u = nn.Parameter(w[p + ".w1u"])
        self.w2 = nn.Parameter(w[p + ".w2"])  # torch [dim, ff]
        self.ls1 = nn.Parameter(w[p + ".ls1"])
        self.ls2 = nn.Parameter(w[p + ".ls2"])
        self.dim, self.heads = dim, heads
        self.dh = dim // heads

    def forward(self, x, pos, mask):
        b, t2, _ = x.shape
        h = rms_norm(x, self.n1)
        qkv = F.linear(h, self.qkv)
        q = qkv[..., : self.dim].view(b, t2, self.heads, self.dh)
        k = qkv[..., self.dim : 2 * self.dim].view(b, t2, self.heads, self.dh)
        v = qkv[..., 2 * self.dim :].view(b, t2, self.heads, self.dh)
        half = self.dh // 2
        inv = (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half)).to(x.device)
        q = rope_half(q, pos, inv, time_dim=1)
        k = rope_half(k, pos, inv, time_dim=1)
        qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        scores = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(self.dh)
        scores = scores + mask.view(1, 1, t2, t2)
        attn = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        a = torch.matmul(attn, vh).transpose(1, 2).reshape(b, t2, self.dim)
        x = x + F.linear(a, self.o) * self.ls1
        h = rms_norm(x, self.n2)
        # C++ line 744: ggml_silu(w1g) * w1u  (SiLU-gated FFN, NOT GELU)
        gu = F.silu(F.linear(h, self.w1g)) * F.linear(h, self.w1u)
        x = x + F.linear(gu, self.w2) * self.ls2
        return x


class MiniDec(nn.Module):
    """Batch decoder. forward(y [B,n,512]) -> (audio [B, n*1920], z, inp)."""

    DIM = 512
    HEADS = 8
    WINDOW = 96
    SPF = 1920

    def __init__(self, w):
        super().__init__()
        self.winv = nn.Parameter(w["latent.winv"])  # torch [512, 512] (out, in)
        self.w_rvq = nn.Parameter(w["latent.w_rvq"])  # torch [512, 512]
        self.nmean = nn.Parameter(w["norm.mean"])
        self.nstd = nn.Parameter(w["norm.std"])
        self.inp_w = nn.Parameter(w["inp.weight"])  # torch [dim, d]
        self.inp_b = nn.Parameter(w["inp.bias"])
        self.up_w = nn.Parameter(w["up.weight"])  # torch [dim, 4] (out=4 rows? see loader)
        self.up_b = nn.Parameter(w["up.bias"])
        self.tf_norm = nn.Parameter(w["tf.norm"])
        self.blocks = nn.ModuleList([TFBlock(w, i) for i in range(2)])
        self.conv0 = Conv1d(w["conv0.weight"], w["conv0.bias"], dilation=1)
        ratios = [8, 6, 5, 4]
        widths = [256, 128, 64, 32]
        cins = [512, 256, 128, 64]
        self.stages = nn.ModuleList([Stage(w, s, ratios[s], cins[s], widths[s]) for s in range(4)])
        self.out_alpha = nn.Parameter(w["out.act.alpha"])
        self.out_inv = nn.Parameter(w["out.act.inv"])
        self.out_conv = Conv1d(w["out.conv.weight"], w["out.conv.bias"], dilation=1)

    def latent_in(self, y):
        z = F.linear(y, self.winv)
        inp = (F.linear(z, self.w_rvq) - self.nmean) / self.nstd
        return z, inp

    def transformer_batch(self, inp):
        """Transformer-only forward (for native bisection). inp [B,n,512] ->
        x [B, 2n, dim] (returned in [B, dim, 2n] ggml layout when .tf_dump)."""
        b, n, _ = inp.shape
        x = F.linear(inp, self.inp_w) + self.inp_b
        xf = x.permute(0, 2, 1)
        factor = self.up_w.view(1, self.DIM, 4)
        z3 = xf.unsqueeze(2) * factor.unsqueeze(-1)
        tail = torch.zeros(b, self.DIM, 2, dtype=x.dtype, device=x.device)
        x, _ = overlap_add(z3, tail, self.up_b)
        x = x.permute(0, 2, 1)
        t2 = 2 * n
        pos = torch.arange(t2, device=x.device)
        idx = torch.arange(t2, device=x.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        mask = torch.where(
            (diff >= 0) & (diff < self.WINDOW),
            torch.zeros((), dtype=x.dtype, device=x.device),
            torch.full((), float("-inf"), dtype=x.dtype, device=x.device),
        )
        for block in self.blocks:
            x = block(x, pos, mask)
        x = rms_norm(x, self.tf_norm)
        return x

    def forward(self, y):
        b, n, _ = y.shape
        z, inp = self.latent_in(y)
        x = F.linear(inp, self.inp_w) + self.inp_b  # [B, n, 512]
        # input x2 overlap-add upsample: factor[c, j], j=0..3 (up_w rows=4)
        xf = x.permute(0, 2, 1)  # [B, 512, n]
        # up_w torch layout: [dim=512, 4] factor[c, j]; Z3 = x * up -> [B, dim, 4, n]
        factor = self.up_w.view(1, self.DIM, 4)
        z3 = xf.unsqueeze(2) * factor.unsqueeze(-1)  # [B, dim, 4, n]
        tail = torch.zeros(b, self.DIM, 2, dtype=x.dtype, device=x.device)
        x, _ = overlap_add(z3, tail, self.up_b)  # [B, dim, 2n]
        x = x.permute(0, 2, 1)  # [B, 2n, dim]
        t2 = 2 * n
        pos = torch.arange(t2, device=x.device)
        idx = torch.arange(t2, device=x.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # [i, j]: pos_i - pos_j
        mask = torch.where(
            (diff >= 0) & (diff < self.WINDOW),
            torch.zeros((), dtype=x.dtype, device=x.device),
            torch.full((), float("-inf"), dtype=x.dtype, device=x.device),
        )
        for block in self.blocks:
            x = block(x, pos, mask)
        x = rms_norm(x, self.tf_norm)  # [B, 2n, dim]
        x = x.permute(0, 2, 1)  # [B, dim, 2n]
        x = self.conv0(x)
        for stage in self.stages:
            x = stage(x)
        x = snake(x, self.out_alpha, self.out_inv)
        x = self.out_conv(x)
        audio = torch.tanh(x).squeeze(1)  # [B, T]
        return audio, z, inp


# ------------------------------------------------------------------- loader


def _dequant_q8_0(data_bytes, shape_ne):
    """Dequantize a Q8_0 ggml tensor (ne-order shape) to numpy float32 in
    numpy (reversed-ne) layout, matching gguf-py conventions."""
    import gguf as _gguf  # noqa: F401  (ensures reader types available)
    from gguf.quants import dequantize

    ne = list(shape_ne)  # [ne0, ne1, ...]
    qtype = _gguf.GGMLQuantizationType.Q8_0
    arr = np.frombuffer(data_bytes, dtype=np.uint8)
    out = dequantize(arr, qtype)
    npy_shape = tuple(reversed(ne))  # gguf-py numpy order
    return out.reshape(npy_shape).astype(np.float32)


def load_gguf_weights(path):
    """Load decoder GGUF -> dict of torch tensors in PyTorch layout.

    Numpy arrays from gguf-py are in reversed-ne order:
    - linear [ne0=in, ne1=out] stored -> numpy [out, in]  == torch F.linear
      weight layout already! (gguf-py reverses, giving [out, in].)
    - conv [ne0=cin, ne1=cout, ne2=k] -> numpy [k, cout, cin];
      nn.Conv1d wants [cout, cin, k] -> permute (1, 2, 0... ) careful below.
    - pointwise [cin, cout] -> numpy [cout, cin] == torch layout.
    We verify every shape in code (asserts) so mistakes fail loudly.
    """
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
        # F32: gguf-py already returns float array in numpy (reversed-ne) order.
        arr = np.asarray(data, dtype=np.float32)
        exp = tuple(reversed(ne))
        assert arr.shape == exp, f"{name}: shape {arr.shape} != expected {exp}"
        return arr

    w = {}
    # Linears: numpy [out, in] == torch layout directly.
    for name in (
        "latent.winv",
        "latent.w_rvq",
        "inp.weight",
        "tf.0.qkv",
        "tf.0.o",
        "tf.0.w1g",
        "tf.0.w1u",
        "tf.0.w2",
        "tf.1.qkv",
        "tf.1.o",
        "tf.1.w1g",
        "tf.1.w1u",
        "tf.1.w2",
        "st0.res0.conv2.weight",
        "st0.res1.conv2.weight",
        "st0.res2.conv2.weight",
        "st1.res0.conv2.weight",
        "st1.res1.conv2.weight",
        "st1.res2.conv2.weight",
        "st2.res0.conv2.weight",
        "st2.res1.conv2.weight",
        "st2.res2.conv2.weight",
        "st3.res0.conv2.weight",
        "st3.res1.conv2.weight",
        "st3.res2.conv2.weight",
    ):
        w[name] = torch.from_numpy(np.ascontiguousarray(as_np(name)))
    # Stage up-projections: numpy [2*r*cout, cin] == torch linear layout.
    for s in range(4):
        w[f"st{s}.up.weight"] = torch.from_numpy(np.ascontiguousarray(as_np(f"st{s}.up.weight")))
    # up.weight (input x2): GGUF [512, 4] -> numpy [4, 512]; we need factor[dim, j].
    up_np = as_np("up.weight")  # [4, 512]
    assert up_np.shape == (4, 512), up_np.shape
    w["up.weight"] = torch.from_numpy(np.ascontiguousarray(up_np.T.copy()))  # [512, 4]
    # Convs: numpy [k, cout, cin] -> torch [cout, cin, k] via permute (1, 2, 0).
    conv_names = ["conv0.weight", "out.conv.weight"] + [
        f"st{s}.res{u}.conv1.weight" for s in range(4) for u in range(3)
    ]
    for name in conv_names:
        arr = as_np(name)  # [k, cout, cin]
        w[name] = torch.from_numpy(np.ascontiguousarray(arr.transpose(1, 2, 0)))
    # Vectors / scalars: copy as-is.
    for name, (_data, _ne, _qt) in raw.items():
        if name not in w:
            w[name] = torch.from_numpy(np.ascontiguousarray(as_np(name)))
    return w


def build_decoder(gguf_path):
    weights = load_gguf_weights(gguf_path)
    model = MiniDec(weights)
    model.eval()
    return model
