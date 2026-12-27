"""Phonemizes the 1,044 sentences of ph_141.json the way neutts does and checks the output equals neutts 1.4.1's.

Usage: check_phonemes.py [--out <json>]. Needs phonemizer. Exit code 1 if any sentence differs.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import neutts_espeak_ng
from phonemizer.backend import EspeakBackend
from phonemizer.backend.espeak.wrapper import EspeakWrapper

LANGS = {"en": "en-us", "fr": "fr-fr", "de": "de", "es": "es"}

ap = argparse.ArgumentParser()
ap.add_argument("--out")
a = ap.parse_args()

lib, data = neutts_espeak_ng.get_library_path(), neutts_espeak_ng.get_data_path()
EspeakWrapper.set_library(lib)
os.environ["ESPEAK_DATA_PATH"] = data
if hasattr(EspeakWrapper, "set_data_path"):
    EspeakWrapper.set_data_path(data)
ref = json.load(open(Path(__file__).with_name("ph_141.json"), encoding="utf-8"))
res, bad = {}, 0
for lang, code in LANGS.items():
    g2p = EspeakBackend(language=code, preserve_punctuation=True, with_stress=True, words_mismatch="ignore",
                        language_switch="remove-flags")
    info = {"version": ".".join(map(str, g2p.version())), "library": str(EspeakWrapper.library()),
            "data_path": str(g2p._espeak.data_path)}
    texts = list(ref[lang])
    out = g2p.phonemize(texts)
    if lang == "fr":
        out = [p.replace("-", "") for p in out]
    res[lang] = {t: " ".join(p.split()) for t, p in zip(texts, out)}
    differ = sum(res[lang][t] != ref[lang][t] for t in texts)
    bad += differ
    ok = (info["version"] == "1.52.0.1" and Path(info["library"]).resolve() == Path(lib).resolve()
          and Path(info["data_path"]).resolve() == Path(data).resolve())
    bad += not ok
    print(f"{lang}: {differ} of {len(texts)} differ from 1.4.1; {info}")
if a.out:
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
print("PASS" if bad == 0 else "FAIL", f"({sys.platform}, Python {sys.version.split()[0]})")
sys.exit(bad != 0)
