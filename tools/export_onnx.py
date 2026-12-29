"""Export NeuTTS Mini 1 GGUF weights to an ONNX bundle for NeuTTSMiniOnnx.

    python tools/export_onnx.py --gguf-dir models/neutts --out models/neutts_onnx

Requires torch + gguf + onnx (export-time only; inference needs just
onnxruntime + sentencepiece). Exports: backbone step/prefill graphs, flow
and event heads, decoder batch graph, voice encoder, SPM model, frame
tensors, runtime.json — then INT8-quantizes the matmul-heavy graphs
(conv graphs stay fp32: the CPU EP lacks ConvInteger).
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf-dir", required=True, help="folder with the three GGUFs")
    ap.add_argument("--out", required=True, help="output bundle folder")
    ap.add_argument("--cap", type=int, default=1024, help="backbone KV capacity")
    ap.add_argument("--seq", type=int, default=512, help="prefill max sequence length")
    ap.add_argument("--no-quantize", action="store_true", help="keep fp32 graphs only")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    backbone_gguf = os.path.join(args.gguf_dir, "neutts-backbone-q8_0.gguf")
    decoder_gguf = os.path.join(args.gguf_dir, "neutts-decoder-q8_0.gguf")
    encoder_gguf = os.path.join(args.gguf_dir, "neutts-voice-encoder-q8_0.gguf")
    for p in (backbone_gguf, decoder_gguf, encoder_gguf):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p} (download the gated GGUFs first)")

    # 1) SPM model
    from onnx_export.spm_extract import extract

    extract(backbone_gguf, os.path.join(args.out, "minitts_spm.model"))

    # 2) frames tensors + runtime.json
    import numpy as np

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "onnx_export"))
    from minibackbone_torch import load_backbone_weights

    w, hp = load_backbone_weights(backbone_gguf)
    save = {
        "mean": w["frames.mean"].numpy(),
        "down_t": w["frames.down_t"].numpy(),
        "up_t": w["frames.up_t"].numpy(),
    }
    if "_post_a_t" in hp:
        save["post_a"] = hp["_post_a_t"].numpy()
        save["post_b"] = hp["_post_b_t"].numpy()
    np.savez(os.path.join(args.out, "frames.npz"), **save)
    runtime = {
        k: hp[k]
        for k in (
            "lang0",
            "text_unit",
            "timestamps",
            "ev0",
            "xdim",
            "z_dim",
            "d",
            "heads",
            "languages",
            "frames_scale",
            "steps",
            "temp",
            "text",
            "voice",
            "ref_gap",
            "dur_floor",
            "event_temp",
            "max_frames_cap",
            "r50",
        )
    }
    runtime["apps"] = len(hp["schedule"])
    runtime["schedule"] = [[int(a), int(b)] for a, b in hp["schedule"]]
    with open(os.path.join(args.out, "runtime.json"), "w", encoding="utf-8") as f:
        json.dump(runtime, f, indent=1)

    # 3) graphs (decoder, heads+encoder, backbone step, backbone prefill)
    import subprocess

    here = os.path.dirname(os.path.abspath(__file__))
    py = sys.executable
    cmds = [
        [
            py,
            os.path.join(here, "onnx_export", "export_minidec.py"),
            "--gguf",
            decoder_gguf,
            "--out",
            args.out,
        ],
        [
            py,
            os.path.join(here, "onnx_export", "export_heads.py"),
            "--backbone",
            backbone_gguf,
            "--encoder",
            encoder_gguf,
            "--out",
            args.out,
        ],
        [
            py,
            os.path.join(here, "onnx_export", "export_backbone_step.py"),
            "--gguf",
            backbone_gguf,
            "--out",
            args.out,
            "--cap",
            str(args.cap),
        ],
        [
            py,
            os.path.join(here, "onnx_export", "export_backbone_prefill.py"),
            "--gguf",
            backbone_gguf,
            "--out",
            args.out,
            "--seq",
            str(args.seq),
            "--cap",
            str(args.cap),
        ],
    ]
    # Exporters insert their own dir on sys.path; run from tools/onnx_export.
    for cmd in cmds:
        print(">", " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, cwd=os.path.join(here, "onnx_export"), check=True)

    # 4) INT8 dynamic quantization for matmul-heavy graphs only.
    if not args.no_quantize:
        from onnxruntime.quantization import quantize_dynamic, QuantType

        for name in (f"backbone_step_cap{args.cap}.onnx", "flow_head.onnx"):
            src = os.path.join(args.out, name)
            if os.path.exists(src):
                quantize_dynamic(
                    src, src.replace(".onnx", "_int8.onnx"), weight_type=QuantType.QInt8
                )
                print(f"quantized {name} -> {name.replace('.onnx', '_int8.onnx')}")
        for name in (f"backbone_prefill_seq{args.seq}_cap{args.cap}.onnx",):
            src = os.path.join(args.out, name)
            if os.path.exists(src):
                quantize_dynamic(
                    src, src.replace(".onnx", "_int8.onnx"), weight_type=QuantType.QInt8
                )
                print(f"quantized {name} -> {name.replace('.onnx', '_int8.onnx')}")

    print(f"\nbundle ready in {args.out}")
    print("use with: NeuTTSMiniOnnx(%r)" % args.out)


if __name__ == "__main__":
    main()
