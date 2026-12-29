"""NEUTTS_ONNX_BUNDLE names the exported ONNX bundle folder to test; without it, only the
checks that need no graphs run (frontend, RNG replica, grammar)."""

import os

import numpy as np
import pytest

from neutts import _onnx_frontend as fe
from neutts import _onnx_runtime as rt

BUNDLE = os.environ.get("NEUTTS_ONNX_BUNDLE")
needs_bundle = pytest.mark.skipif(not BUNDLE, reason="NEUTTS_ONNX_BUNDLE is not set")
TEXT = "It costs 5 dollars on May third."


# ---------------------------------------------------------------- frontend


def test_numbers():
    assert fe.expand_number_plain("2024") == "twenty twenty four"
    # 1000 < n < 3000 uses year-style high/low words (ExpandNumberMatch).
    assert fe.expand_number_plain("1234") == "twelve thirty four"
    assert fe.expand_number_plain("12345") == "twelve thousand, three hundred forty five"


def test_dates_and_times():
    assert fe.expand_months("May 3") == "May third"
    assert fe.normalise_times("at 3:30 PM") == "at three thirty P M"


def test_money():
    assert fe.expand_currency("costs $5 today") == "costs five dollars today"


def test_full_normalise_dictation_sentence():
    out = fe.normalise_english("It costs $5 on 3 May.")
    assert out == "It costs five dollars on May third."


def test_whitespace_units_and_nonspeech():
    assert fe.whitespace_units("a  b\tc") == ["a", "b", "c"]
    assert fe.is_nonspeech("!!!")
    assert not fe.is_nonspeech("word.")


# --------------------------------------------------------------------- RNG


def test_mt19937_64_msvc_vectors():
    # MSVC std::mt19937_64 seed 0 (tempering t=37 differs from canonical MT).
    g = rt._MT19937_64(0)
    assert [g.next() for _ in range(3)] == [
        2947667278772165694,
        18301848765998365067,
        729919693006235833,
    ]


def test_draws_reproducible():
    a = rt._Draws(0).q(5)
    b = rt._Draws(0).q(5)
    assert np.allclose(a, b)


# ----------------------------------------------------------------- grammar


def test_grammar_pause_forces_start():
    g = rt._Grammar(3, True, until=0.04)
    forced, _al = g.allowed(0)
    assert forced == rt.START0 + 2


def test_grammar_stress_allows_durations():
    g = rt._Grammar(3, False)
    g.advance(rt.START0 + 1, 0)
    forced, al = g.allowed(0)
    assert forced == -1
    assert all(al[rt.DUR0 + i] for i in range(1, 101))


# --------------------------------------------------------------- synth (gated)


@needs_bundle
def test_onnx_synth_runs():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("sentencepiece")
    from neutts import NeuTTSMiniOnnx

    tts = NeuTTSMiniOnnx(BUNDLE, seed=0)
    wav = tts.infer(TEXT, speaker="amelia")
    assert tts.sample_rate == 24000
    assert wav.dtype == np.float32
    assert len(wav) > 24000  # more than a second of audio
    assert np.isfinite(wav).all()
    assert 0.001 < float(np.sqrt((wav.astype(np.float64) ** 2).mean())) < 0.5


@needs_bundle
def test_onnx_stream_matches_infer():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("sentencepiece")
    from neutts import NeuTTSMiniOnnx

    tts = NeuTTSMiniOnnx(BUNDLE, seed=0)
    whole = tts.infer(TEXT, speaker="amelia")
    streamed = np.concatenate(list(tts.infer_stream(TEXT, speaker="amelia")))
    assert len(streamed) == len(whole)
