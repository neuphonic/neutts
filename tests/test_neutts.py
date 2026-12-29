import os
import pickle
import subprocess
import sys
import threading
import types
import warnings
import torch
import numpy as np
import pytest
from neutts import NeuTTS, BACKBONE_LANGUAGE_MAP, _hub
from neutts import neutts as neutts_module

_ALL_BACKBONES = list(BACKBONE_LANGUAGE_MAP.keys())
_QUICK_BACKBONES = [
    "neuphonic/neutts-air",
    "neuphonic/neutts-air-q4-gguf",
]
_SLOW_BACKBONES = [b for b in _ALL_BACKBONES if b not in _QUICK_BACKBONES]
_SLOW_GGUF_BACKBONES = [b for b in _SLOW_BACKBONES if b.endswith("gguf")]
_QUICK_GGUF_BACKBONES = [b for b in _QUICK_BACKBONES if b.endswith("gguf")]

CODECS = [
    "neuphonic/neucodec",
    "neuphonic/distill-neucodec",
    "neuphonic/neucodec-onnx-decoder",
]


@pytest.fixture()
def reference_data() -> tuple[torch.Tensor, str]:
    ref_codes = torch.load("./samples/dave.pt")
    with open("./samples/dave.txt", "r") as f:
        ref_text = f.read()
    return ref_codes, ref_text


def _run_inference_test(backbone, codec, reference_data):
    """Loads a backbone+codec pair and validates the audio output."""
    ref_codes, ref_text = reference_data
    try:
        model = NeuTTS(
            backbone_repo=backbone,
            backbone_device="cpu",
            codec_repo=codec,
            codec_device="cpu",
        )
    except Exception as e:
        pytest.fail(f"Failed to load combination {backbone} + {codec}: {e}")

    audio = model.infer(text="Testing.", ref_codes=ref_codes, ref_text=ref_text)

    assert isinstance(audio, np.ndarray), "Output should be a numpy array"
    assert len(audio) > 0, "Generated audio should not be empty"
    assert not np.isnan(audio).any(), "Audio contains NaN values"
    assert audio.dtype in [np.float32, np.float64]

    print(f"Successfully generated {len(audio) / 24000:.2f}s of audio for {codec}")


def _run_streaming_test(backbone, codec, reference_data):
    """Loads a backbone+codec pair and validates streaming output."""
    ref_codes, ref_text = reference_data
    try:
        model = NeuTTS(
            backbone_repo=backbone,
            backbone_device="cpu",
            codec_repo=codec,
            codec_device="cpu",
        )
    except Exception as e:
        pytest.fail(f"Failed to load combination {backbone} + {codec}: {e}")

    gen = model.infer_stream(
        "This is a streaming test that should be comprised of multiple chunks.",
        ref_codes,
        ref_text,
    )

    chunks = []
    for chunk in gen:
        assert isinstance(chunk, np.ndarray)
        chunks.append(chunk)

    assert len(chunks) > 0, "Stream yielded no audio chunks"


@pytest.mark.parametrize("backbone", _QUICK_BACKBONES)
@pytest.mark.parametrize("codec", CODECS)
def test_model_loading_and_inference(backbone, codec, reference_data):
    _run_inference_test(backbone, codec, reference_data)


@pytest.mark.parametrize("backbone", _SLOW_BACKBONES)
@pytest.mark.parametrize("codec", CODECS)
def test_model_loading_and_inference_slow(backbone, codec, reference_data):
    if "RUN_SLOW" not in os.environ:
        pytest.skip("Skipping slow tests...")
    else:
        _run_inference_test(backbone, codec, reference_data)


@pytest.mark.parametrize("backbone", _QUICK_GGUF_BACKBONES)
@pytest.mark.parametrize("codec", CODECS)
def test_streaming_ggml(backbone, codec, reference_data):
    _run_streaming_test(backbone, codec, reference_data)


@pytest.mark.parametrize("backbone", _SLOW_GGUF_BACKBONES)
@pytest.mark.parametrize("codec", CODECS)
def test_streaming_ggml_slow(backbone, codec, reference_data):
    if "RUN_SLOW" not in os.environ:
        pytest.skip("Skipping slow tests...")
    else:
        _run_streaming_test(backbone, codec, reference_data)


@pytest.fixture(scope="module")
def watermarker():
    perth = neutts_module._load_watermarker()
    if perth is None:
        pytest.skip("Perth is not installed")
    return perth


def _model(watermarker, tokens, ref=60):
    """A NeuTTS that "generates" `tokens`: its codec gives 480 samples of noise per token."""
    tts = NeuTTS.__new__(NeuTTS)
    tts.watermarker, tts.sample_rate, tts.hop_length = watermarker, 24_000, 480
    tts.max_context = 2048
    tts.streaming_overlap_frames, tts.streaming_frames_per_chunk = 1, 25
    tts.streaming_lookforward, tts.streaming_lookback = 5, 50
    tts.streaming_stride_samples = 25 * 480
    tts._is_quantized_model, tts._is_onnx_codec, tts._seed = True, True, 0
    tts.input_format = "BPE"
    noise = np.random.default_rng(0).normal(0, 0.1, (1, 1, 480 * 2000)).astype(np.float32)
    tts.codec = types.SimpleNamespace(decode_code=lambda codes: noise[..., : 480 * codes.size])

    def backbone(prompt, stream=False, **_):
        pieces = [{"choices": [{"text": f"<|speech_{i}|>"}]} for i in range(tokens)]
        text = "".join(piece["choices"][0]["text"] for piece in pieces)
        return iter(pieces) if stream else {"choices": [{"text": text}]}

    backbone.reset = lambda: None
    tts.backbone, tts._llama_lock = backbone, threading.RLock()
    return tts, list(range(ref))


@pytest.mark.parametrize("tokens", [0, 1, 2, 3])
@pytest.mark.parametrize("ref", [1, 60])
def test_near_empty_audio_is_returned_with_a_warning(watermarker, tokens, ref):
    tts, ref_codes = _model(watermarker, tokens, ref)
    with pytest.warns(UserWarning, match=f"stopped early: {tokens * 0.02:.2f} s of audio"):
        audio = tts.infer("A whole sentence.", ref_codes, "ref")
    assert audio.shape == (480 * tokens,) and np.isfinite(audio).all()
    with pytest.warns(UserWarning, match=f"stopped early: {tokens * 0.02:.2f} s of audio"):
        chunks = list(tts.infer_stream("A whole sentence.", ref_codes, "ref"))
    assert all(np.isfinite(chunk).all() for chunk in chunks)


@pytest.mark.parametrize("tokens,text", [(10, "No."), (100, "A whole sentence.")])
def test_normal_audio_is_as_perth_marks_it(watermarker, tokens, text):
    tts, ref_codes = _model(watermarker, tokens)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        audio = tts.infer(text, ref_codes, "ref")
        list(tts.infer_stream(text, ref_codes, "ref"))
    noise = tts.codec.decode_code(np.zeros(tokens))[0, 0]
    assert np.array_equal(audio, watermarker.apply_watermark(noise, sample_rate=24_000))


@pytest.mark.parametrize(
    "allowed,files,threads",
    [
        (16, {}, (8, 16)),
        (16, {"cpu.max": "max 100000"}, (8, 16)),
        (16, {"cpu.max": "400000 100000"}, (4, 4)),
        (16, {"cpu.max": "50000 100000"}, (1, 1)),
        (16, {"cpu/cpu.cfs_quota_us": "250000", "cpu/cpu.cfs_period_us": "100000"}, (3, 3)),
        (16, {"cpu/cpu.cfs_quota_us": "-1", "cpu/cpu.cfs_period_us": "100000"}, (8, 16)),
        (4, {"cpu.max": "800000 100000"}, (2, 4)),
        (1, {}, (1, 1)),
    ],
)
def test_threads_fit_the_cpus_allowed(monkeypatch, tmp_path, allowed, files, threads):
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text + "\n")
    monkeypatch.setattr(neutts_module, "_CGROUP", tmp_path)
    monkeypatch.setattr(neutts_module.sys, "platform", "linux")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(allowed)), raising=False)
    assert neutts_module._n_threads() == threads


# llama_cpp's Llama needs its module to free the model, which a Python that shuts down has cleared.
_LLAMA_CPP = """
import time

class Llama:
    metadata, model_path, open = {"neuphonic.input_format": "BPE"}, "", True

    def __init__(self, **_):
        pass

    def reset(self):
        pass

    def __call__(self, *_, **__):
        while True:
            yield {"choices": [{"text": "<|speech_1|>"}]}

    def __del__(self):
        time.sleep(0)
        self.open = False
"""
_USES_LLAMA = """
import atexit, threading, time

@atexit.register  # before neutts is imported, so it runs after the package's own exit handler
def last():
    decoding = codec.decoding
    print("decoding:", decoding, "open:", tts.backbone.open, "samples:", len(next(stream())))

import numpy as np
from neutts import NeuTTS

class Codec:
    decoding = False

    def decode_code(self, codes):
        self.decoding = True
        time.sleep(0.3)
        self.decoding = False
        return np.zeros((1, 1, 480 * codes.size), np.float32)

tts = NeuTTS.__new__(NeuTTS)
tts._seed, tts.max_context, tts._llama_lock = 0, 2048, threading.RLock()
tts._read_gguf_array_meta = lambda _: {}
tts._load_backbone(__file__ + ".gguf", "cpu")
tts._ggml_prompt = lambda *_: ""
tts.watermarker, tts.hop_length, tts._is_onnx_codec = None, 480, True
tts.streaming_overlap_frames, tts.streaming_frames_per_chunk = 1, 25
tts.streaming_lookforward, tts.streaming_lookback = 5, 50
tts.streaming_stride_samples = 25 * 480
codec = tts.codec = Codec()
stream = lambda: tts._infer_stream_ggml([], "", "")
if %s:
    threading.Thread(target=lambda: list(stream()), daemon=True).start()
    while not codec.decoding:
        time.sleep(0.001)
"""


@pytest.mark.parametrize("streaming", [False, True])
def test_a_gguf_model_works_until_python_exits(tmp_path, streaming):
    """No traceback, no background thread in the decoder, and a model that still speaks."""
    (tmp_path / "llama_cpp.py").write_text(_LLAMA_CPP)
    script = tmp_path / "script.py"
    script.write_text(_USES_LLAMA % streaming)
    (tmp_path / "script.py.gguf").touch()
    path = os.pathsep.join([str(tmp_path), *sys.path])
    env = {**os.environ, "PYTHONPATH": path}
    run = subprocess.run([sys.executable, script], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines()[-1] == "decoding: False open: True samples: 12000"
    assert "Traceback" not in run.stderr and "Exception ignored" not in run.stderr


def test_a_model_can_be_pickled():
    tts = NeuTTS.__new__(NeuTTS)
    tts._llama_lock, tts._is_quantized_model, tts._seed = threading.RLock(), False, 7
    copy = pickle.loads(pickle.dumps(tts))
    assert copy._seed == 7 and copy._llama_lock is not tts._llama_lock


def test_a_drawn_seed_fits_32_bits(monkeypatch):
    monkeypatch.setattr("random.randint", lambda low, high: high)
    assert NeuTTS._call_seed(types.SimpleNamespace(_seed=None)) == 2**32 - 1


def test_every_model_has_a_release_commit():
    codecs = [*CODECS, "neuphonic/neucodec-onnx-decoder-int8"]
    emotions = [f"neuphonic/neutts-2e{kind}" for kind in ("", "-q4-gguf", "-q8-gguf")]
    for repo in [*_ALL_BACKBONES, *emotions, *codecs]:
        assert len(_hub.pinned(repo)) == 40, repo
        assert _hub.pinned(repo, "main") == "main"


def test_invalid_torch_device():
    with pytest.raises(ValueError, match="valid and available torch device"):
        NeuTTS(backbone_repo="neuphonic/neutts-air", backbone_device="gpu")
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="valid and available torch device"):
            NeuTTS(backbone_repo="neuphonic/neutts-air", backbone_device="cuda")


def test_onnx_codec_requires_cpu(tmp_path):
    with pytest.raises(ValueError, match="only currently run on CPU"):
        NeuTTS(
            backbone_repo="neuphonic/neutts-air-q4-gguf",
            codec_repo="neuphonic/neucodec-onnx-decoder",
            codec_device="mps",
        )

    onnx_path = tmp_path / "model.onnx"
    onnx_path.touch()
    with pytest.raises(ValueError, match="only currently run on CPU"):
        NeuTTS(
            backbone_repo="neuphonic/neutts-air-q4-gguf",
            codec_repo=str(onnx_path),
            codec_device="mps",
        )


class _TinyCodec(torch.nn.Module):
    def __init__(self, sample_rate, hop_length):
        super().__init__()
        self.fc_post_a = torch.nn.Linear(2, 2)


class _TinyDistillCodec(_TinyCodec):
    def __init__(self, sample_rate, hop_length):
        super().__init__(sample_rate, hop_length)
        self.fc_sq_prior = torch.nn.Linear(2, 2)


def _load_codec(codec_repo, codec_device="cpu"):
    tts = NeuTTS.__new__(NeuTTS)
    tts.sample_rate, tts.hop_length, tts._is_onnx_codec = 24_000, 480, False
    tts._load_codec(str(codec_repo), codec_device)
    return tts


@pytest.mark.parametrize("codec_class", [_TinyCodec, _TinyDistillCodec])
def test_torch_codec_loads_from_a_folder(monkeypatch, tmp_path, codec_class):
    monkeypatch.setattr(neutts_module, "NeuCodec", _TinyCodec)
    monkeypatch.setattr(neutts_module, "DistillNeuCodec", _TinyDistillCodec)
    weights = codec_class(24_000, 480).state_dict()
    torch.save(weights, tmp_path / "pytorch_model.bin")

    tts = _load_codec(tmp_path)
    assert type(tts.codec) is codec_class
    assert not tts.codec.training and not tts._is_onnx_codec
    loaded = tts.codec.state_dict()
    assert all(torch.equal(loaded[name], weights[name]) for name in weights)


def test_onnx_codec_loads_from_a_folder(monkeypatch, tmp_path):
    monkeypatch.setattr("neucodec.NeuCodecOnnxDecoder", lambda path: path)
    (tmp_path / "model.onnx").touch()

    tts = _load_codec(tmp_path)
    assert tts.codec == str(tmp_path / "model.onnx") and tts._is_onnx_codec
    with pytest.raises(ValueError, match="only currently run on CPU"):
        _load_codec(tmp_path, "mps")


def test_folder_without_a_codec_is_refused(tmp_path):
    with pytest.raises(ValueError, match="must hold model.onnx or pytorch_model.bin"):
        _load_codec(tmp_path)


def test_mini_loads_perth_after_an_older_model_did():
    from neutts import neutts, neutts_mini

    if neutts._load_watermarker() is None:
        pytest.skip("Perth is not installed or cannot load its watermarker")
    assert neutts_mini._load_watermarker(True) is not None
