"""Export small NeuTTS ONNX graphs: flow head, event head, voice encoder.

Usage (in .venv_onnx):
    python export_heads.py --backbone <backbone.gguf> --encoder <encoder.gguf> --out <dir>

Graphs:
  flow_head.onnx   : zg [128], x0 [96] -> x [96]     (4 Euler steps baked in)
  event_head.onnx  : zg [128], zc [128] -> lg [111], lc [111]
  voice_encoder.onnx: pcm [N] -> y [frames, 512]      (fixed N=96000, 50 frames)
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minibackbone_torch import build_backbone  # noqa: E402
from voiceenc_torch import build_encoder  # noqa: E402


class FlowWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, zg, x0):
        return self.model.flow(zg, x0)


class EventWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, zg, zc):
        lg, lc = self.model.event_logits(zg, zc)
        return lg, lc


class EncoderWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pcm):
        return self.model(pcm)


def export_graph(wrapper, args, inputs, input_names, output_names, path):
    wrapper.eval()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            args,
            path,
            input_names=input_names,
            output_names=output_names,
            opset_version=17,
            do_constant_folding=True,
        )
    print(f"exported {path} ({os.path.getsize(path) / 1048576:.1f} MB)")


def parity(wrapper_forward, inputs_np, onnx_path, input_names):
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    feeds = {n: v for n, v in zip(input_names, inputs_np)}
    outs = sess.run(None, feeds)
    with torch.no_grad():
        ref = wrapper_forward(*[torch.from_numpy(v) for v in inputs_np])
    refs = ref if isinstance(ref, (tuple, list)) else (ref,)
    for name, o, r in zip(["out%d" % i for i in range(len(outs))], outs, refs):
        d = np.abs(o - r.numpy())
        print(f"  {name}: max|diff| {d.max():.2e} mean|diff| {d.mean():.2e}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    backbone = build_backbone(args.backbone)

    # --- flow head ---
    flow_w = FlowWrapper(backbone)
    zg = torch.randn(128) * 2.0
    x0 = torch.randn(96) * 0.5
    export_graph(
        flow_w, (zg, x0), None, ["zg", "x0"], ["x"], os.path.join(args.out, "flow_head.onnx")
    )
    print("flow parity:")
    parity(
        flow_w.forward,
        [zg.numpy(), x0.numpy()],
        os.path.join(args.out, "flow_head.onnx"),
        ["zg", "x0"],
    )

    # --- event head ---
    ev_w = EventWrapper(backbone)
    zc = torch.randn(128) * 2.0
    export_graph(
        ev_w, (zg, zc), None, ["zg", "zc"], ["lg", "lc"], os.path.join(args.out, "event_head.onnx")
    )
    print("event parity:")
    parity(
        ev_w.forward,
        [zg.numpy(), zc.numpy()],
        os.path.join(args.out, "event_head.onnx"),
        ["zg", "zc"],
    )

    # --- voice encoder (fixed 50-frame input: 96000 samples) ---
    encoder = build_encoder(args.encoder)
    enc_w = EncoderWrapper(encoder)
    pcm = (torch.randn(96000) * 0.1).float()
    export_graph(enc_w, (pcm,), None, ["pcm"], ["y"], os.path.join(args.out, "voice_encoder.onnx"))
    print("encoder parity:")
    parity(enc_w.forward, [pcm.numpy()], os.path.join(args.out, "voice_encoder.onnx"), ["pcm"])


if __name__ == "__main__":
    main()
