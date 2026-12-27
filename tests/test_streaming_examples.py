"""The streaming examples end with a message when something fails, instead of hanging."""

import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).parents[1]
# Stands in for PyAudio, and for the model: one chunk of audio, then an error.
STANDINS = """
import runpy, sys, types
import numpy as np
import neutts

stream = types.SimpleNamespace(write=lambda *_, **__: None)
audio = types.SimpleNamespace(open=lambda **_: stream)
sys.modules["pyaudio"] = types.SimpleNamespace(PyAudio=lambda: audio, paInt16=8)

class Model:
    SPEAKERS, EMOTIONS, sample_rate = ("emily",), ("neutral",), 24_000
    def __init__(self, **_): print("model loaded")
    def infer_stream(self, *_, **__):
        yield np.zeros(480, dtype=np.float32)
        raise RuntimeError("the generation failed")

neutts.NeuTTS = neutts.NeuTTS2E = Model
module, *sys.argv[1:] = sys.argv[1:]
runpy.run_module(module, run_name="__main__")
"""


def run(module, *args):
    command = [sys.executable, "-c", STANDINS, f"examples.{module}", "--input_text", "Hi", *args]
    env = {**os.environ, "NEUTTS_TELEMETRY": "0"}
    return subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("module", ["basic_streaming_example", "basic_streaming_example_emotions"])
def test_an_error_during_generation_ends_the_program(module):
    done = run(module)
    assert done.returncode == 1
    assert done.stderr.strip().endswith("RuntimeError: the generation failed")


def test_a_missing_reference_is_named_before_the_model_loads():
    done = run("basic_streaming_example", "--ref_codes", "no_such.pt")
    assert done.returncode == 1
    assert "No pre-encoded reference at 'no_such.pt'" in done.stderr.strip().splitlines()[-1]
    assert "model loaded" not in done.stdout
