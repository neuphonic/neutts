"""NeuTTS Mini 1 on ONNX Runtime (experimental backend).

Same model, different runtime: the gated GGUF weights are exported to ONNX
graphs once (see ``python -m neutts.export_onnx``) and inference then runs
purely on ONNX Runtime — no native ``neutts.dll`` and no PyTorch needed.
Verification vs the native engine: decoder SNR 37.5 dB, prefill z corr
0.9999, free-running generation corr 0.993 (residual = Q8 dequant noise).

Honest trade-offs vs :class:`~neutts.neutts_mini.NeuTTSMini`:
- Speed: the ONNX step graph copies KV state per step, so it runs roughly
  10-25x slower than the native engine (RTF ~3 vs ~0.13). The native engine
  remains the right default; this backend exists for portability/packaging
  (no per-OS native binary) and future WASM/browser use.
- Word timings and voice cloning are not wired up yet (cloned .mtv voices
  created with the native engine play back fine).

Usage mirrors NeuTTSMini::

    from neutts import NeuTTSMiniOnnx
    tts = NeuTTSMiniOnnx("path/to/onnx_bundle")
    wav = tts.infer("Hello from ONNX.", speaker="amelia")
"""

import os
from pathlib import Path

import numpy as np

from ._onnx_frontend import is_nonspeech, normalise_english, whitespace_units
from ._onnx_runtime import NeuTTSOnnxRuntime, load_mtv, text_ids

SPEAKERS = (
    "amelia",
    "oscar",  # en
    "jonas",
    "lena",
    "felix",  # de
    "lucia",
    "carmen",
    "diego",  # es
    "camille",
    "chloe",
    "louis",  # fr
    "giulia",
    "marco",  # it
    "haruka",
    "kenji",  # ja
    "minji",
    "junho",  # ko
    "rafael",
    "beatriz",  # pt
    "wei",
    "mei",
    "hao",  # zh
)

_SENTENCE_SPLIT = "!.?"


def _split_sentences(text):
    parts = []
    cur = ""
    for ch in text:
        cur += ch
        if ch in _SENTENCE_SPLIT:
            parts.append(cur.strip())
            cur = ""
    if cur.strip():
        parts.append(cur.strip())
    return [p for p in parts if p] or [text]


class NeuTTSMiniOnnx:
    """NeuTTS Mini 1 via ONNX Runtime graphs.

    Args:
        bundle_dir: folder with the exported graphs (backbone_step*.onnx,
            backbone_prefill*.onnx (optional), flow_head.onnx,
            event_head.onnx, minidec_batch.onnx, voice_encoder.onnx,
            minitts_spm.model, frames.npz, runtime.json). Produce it with
            ``python -m neutts.export_onnx --gguf-dir <dir> --out <dir>``.
        language: default language for infer() calls ("en").
        seed: pin every call (same semantics as NeuTTSMini).
        voices_dir: folder of custom .mtv voices (default: <bundle>/../neutts_voices
            is NOT used; pass models/neutts_voices explicitly if you have them).
    """

    def __init__(self, bundle_dir, language="en", seed=0, voices_dir=None):
        self.sample_rate = 24000
        self.bundle_dir = str(bundle_dir)
        self._runtime = NeuTTSOnnxRuntime(self.bundle_dir)
        self._seed = int(seed or 0)
        self.language = language
        self._voices_dir = (
            str(voices_dir) if voices_dir else os.path.join(self.bundle_dir, "voices")
        )
        self._voice_cache = {}

    # ------------------------------------------------------------- voices

    def _voice(self, speaker):
        if speaker in self._voice_cache:
            return self._voice_cache[speaker]
        name = speaker or "amelia"
        if name in SPEAKERS:
            import importlib.resources

            pkg = str(importlib.resources.files("neutts"))
            mtv = os.path.join(pkg, "voices", f"{name}.mtv")
            transcript = ""
            vj = os.path.join(pkg, "voices", "voices.json")
            if os.path.exists(vj):
                import json

                info = json.loads(Path(vj).read_text(encoding="utf-8")).get(name, {})
                transcript = info.get("transcript", "")
        else:
            mtv = os.path.join(self._voices_dir, f"{name}.mtv")
            if not os.path.exists(mtv):
                mtv = os.path.join(self._voices_dir, f"{name}.wav")
                raise FileNotFoundError(
                    f"voice {name!r} not found in {self._voices_dir} "
                    "(.mtv missing; create it with the native engine's add_voice)"
                )
            meta_path = os.path.join(self._voices_dir, f"{name}.json")
            transcript = ""
            if os.path.exists(meta_path):
                import json

                transcript = json.loads(Path(meta_path).read_text(encoding="utf-8")).get(
                    "transcript", ""
                )
        y, stream = load_mtv(mtv)
        entry = (y, stream, transcript.split() if transcript else [])
        self._voice_cache[speaker] = entry
        return entry

    # --------------------------------------------------------------- infer

    def infer(self, text, speaker=None, language=None):
        """Synthesize the whole text. Returns float32 mono samples @24kHz."""
        chunks = list(self.infer_stream(text, speaker=speaker, language=language))
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks)

    def infer_stream(self, text, speaker=None, language=None):
        """Yield audio sentence by sentence (batch synthesis per sentence)."""
        lang = language or self.language
        y, stream, voice_units = self._voice(speaker)
        hp = self._runtime.hp
        li = hp["languages"].index(lang) if lang in hp["languages"] else 0
        prefix = [hp["lang0"] + li, hp["timestamps"]]
        for sentence in _split_sentences(text):
            norm = normalise_english(sentence, locale=lang)
            units = whitespace_units(norm)
            if not units:
                continue
            text_all = text_ids(voice_units + units, self._runtime.spm, hp)
            n_target = sum(1 for u in units if not is_nonspeech(u))
            frames_x = self._runtime.generate_with_ids(
                prefix, text_all, y, stream, n_target, seed=self._seed
            )
            if len(frames_x):
                yield self._runtime.decode(frames_x)

    def add_voice(self, *args, **kwargs):
        raise NotImplementedError(
            "Voice cloning is not wired up in the ONNX backend yet: create the "
            ".mtv with the native NeuTTSMini.add_voice, then load it here via "
            "voices_dir."
        )

    def close(self):
        self._voice_cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
