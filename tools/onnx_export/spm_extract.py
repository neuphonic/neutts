"""Extract the Mini 1 SentencePiece model from the backbone GGUF.

Reads minitts.spm.{pieces,scores,types,unk_id,byte_fallback,normalizer,...}
from the GGUF KV store and writes a standard SentencePiece .model file
usable by the sentencepiece Python package (same unigram algorithm as the
native neurun::UnigramTokenizer).

Usage (in .venv_onnx):
    python spm_extract.py --gguf <backbone.gguf> --out <dir>
"""

import argparse
import os

from gguf import GGUFReader

# SentencePiece piece types: 1=NORMAL 2=UNKNOWN 3=CONTROL 4=USER_DEFINED 5=UNUSED 6=BYTE
_SPM_TYPE_NAMES = {
    1: "NORMAL",
    2: "UNKNOWN",
    3: "CONTROL",
    4: "USER_DEFINED",
    5: "UNUSED",
    6: "BYTE",
}


def _contents(field):
    """gguf-py ReaderField.contents() -> parsed list (verified API)."""
    c = field.contents
    return c() if callable(c) else c


def _kv_str_array(reader, key):
    return [
        x.decode("utf-8", "replace") if isinstance(x, (bytes, bytearray)) else str(x)
        for x in _contents(reader.fields[key])
    ]


def _kv_float_array(reader, key):
    return [float(x) for x in _contents(reader.fields[key])]


def _kv_int_array(reader, key):
    return [int(x) for x in _contents(reader.fields[key])]


def extract(gguf_path, out_path):
    reader = GGUFReader(gguf_path)
    pieces = _kv_str_array(reader, "minitts.spm.pieces")
    scores = _kv_float_array(reader, "minitts.spm.scores")
    types = _kv_int_array(reader, "minitts.spm.types")
    print(f"pieces={len(pieces)} scores={len(scores)} types={len(types)}")
    assert len(pieces) == len(scores) == len(types), (len(pieces), len(scores), len(types))

    from sentencepiece import sentencepiece_model_pb2 as spm_pb2

    model = spm_pb2.ModelProto()
    for piece, score, ptype in zip(pieces, scores, types):
        sp = model.pieces.add()
        sp.piece = piece
        sp.score = float(score)
        sp.type = int(ptype)
    m = model.trainer_spec
    m.model_prefix = "extracted"
    m.model_type = spm_pb2.TrainerSpec.UNIGRAM
    m.vocab_size = len(pieces)
    model.normalizer_spec.name = "identity"
    model.normalizer_spec.remove_extra_whitespaces = False
    model.normalizer_spec.escape_whitespaces = True
    model.normalizer_spec.add_dummy_prefix = False
    # Byte fallback is a trainer-level flag in this protobuf version.
    if hasattr(m, "byte_fallback"):
        m.byte_fallback = True
    with open(out_path, "wb") as f:
        f.write(model.SerializeToString())
    print(f"wrote {out_path} ({os.path.getsize(out_path) / 1024:.0f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    extract(args.gguf, args.out)


if __name__ == "__main__":
    main()
