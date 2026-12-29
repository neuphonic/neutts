"""Export the MiniDec torch decoder to ONNX + verify torch<->ONNX parity.

Usage (in .venv_onnx):
    python export_minidec.py --gguf <decoder.gguf> --out <dir>

Exports a *batch* decoder graph: input latents y [N, 512] (fixed N via
--frames, default 375 = max utterance) -> audio [N*1920].
Also writes golden reference tensors (random latents, seed 0) for regression.

NOTE: fixed-frame export is V1. A streaming/stateful export (KV+hist state
in/out, like Pocket's flow state manifest) is Phase 1b if the hybrid driver
needs chunked decoding; batch mode suffices for VibeType's grouped playback.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minidec_torch import build_decoder  # noqa: E402


class DecoderExportWrapper(torch.nn.Module):
    """Batch decoder: y [N,512] -> audio [N*1920]. Torch-only tensors."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, y):
        audio, _z, _inp = self.model(y.unsqueeze(0))
        return audio.squeeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=375)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    model = build_decoder(args.gguf)
    model.eval()

    wrapper = DecoderExportWrapper(model)
    wrapper.eval()
    dummy = torch.randn(args.frames, 512)
    onnx_path = os.path.join(args.out, "minidec_batch.onnx")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            onnx_path,
            input_names=["latents"],
            output_names=["audio"],
            opset_version=17,
            do_constant_folding=True,
        )
    print(f"exported {onnx_path} ({os.path.getsize(onnx_path) / 1048576:.1f} MB)")

    # Golden reference + parity check (torch vs ONNX Runtime).
    import onnxruntime as ort

    torch.manual_seed(0)
    y = torch.randn(args.frames, 512) * 0.5
    with torch.no_grad():
        ref_torch, _z, _inp = model(y.unsqueeze(0))
    ref_torch = ref_torch[0].numpy()
    np.savez_compressed(
        os.path.join(args.out, "golden_ref.npz"),
        latents=y.numpy(),
        audio_torch=ref_torch,
        frames=args.frames,
    )

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"latents": y.numpy()})[0]
    diff = np.abs(out - ref_torch)
    print(
        f"torch vs ONNX: len torch={len(ref_torch)} onnx={len(out)} "
        f"max|diff|={diff.max():.2e} mean|diff|={diff.mean():.2e}"
    )
    print(
        f"audio rms={float(np.sqrt((ref_torch**2).mean())):.4f} "
        f"peak={float(np.abs(ref_torch).max()):.4f}"
    )
    print(f"golden ref saved: {os.path.join(args.out, 'golden_ref.npz')}")


if __name__ == "__main__":
    main()
