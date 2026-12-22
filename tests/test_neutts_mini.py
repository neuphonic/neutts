"""NEUTTS_MINI_MODEL names the repo or local folder to test; without it, only the checks that need
no model run."""

import concurrent.futures
import contextlib
import io
import os
import pathlib
import re
import struct
import subprocess
import sys
import threading
import time
import types

import huggingface_hub
import numpy as np
import pytest
import soundfile
from huggingface_hub.errors import GatedRepoError

import neutts
from neutts import NeuTTSMini, _hub, _runtime

MODEL = os.environ.get("NEUTTS_MINI_MODEL")
TEXT = "It costs $5 on 3 May."
needs_model = pytest.mark.skipif(not MODEL, reason="NEUTTS_MINI_MODEL is not set")
SAMPLES = pathlib.Path(__file__).parents[1] / "samples"


@pytest.fixture(scope="module")
def tts():
    return NeuTTSMini(MODEL, neural_engine="off", seed=0, watermark=False)


def test_speakers():
    names = (
        "amelia oscar jonas lucia camille wei lena felix carmen diego chloe louis "
        "giulia marco haruka kenji minji junho rafael beatriz mei hao"
    )
    assert NeuTTSMini.SPEAKERS == tuple(names.split())


def test_other_class_points_here():
    pytest.importorskip("torch")
    pytest.importorskip("neucodec")
    with pytest.raises(ValueError, match="NeuTTSMini"):
        neutts.NeuTTS(backbone_repo="neuphonic/neutts-mini-1")


def test_import_leaves_torch_out():
    code = "import sys, neutts; sys.exit('torch' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("name", ["NeuTTS", "NeuTTS2E"])
def test_without_torch_says_what_to_install(monkeypatch, name):
    for module in ("neutts.neutts", "neutts.neutts_2e"):
        monkeypatch.delitem(sys.modules, module, raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match=r'pip install "neutts\[torch\]"'):
        getattr(neutts, name)


def test_missing_engine_says_so(monkeypatch):
    _runtime.load.cache_clear()
    monkeypatch.setattr(_runtime, "__file__", "/nowhere/_runtime.py")
    monkeypatch.setattr(_runtime.site, "getsitepackages", list)
    with pytest.raises(ImportError, match="Apple silicon"):
        NeuTTSMini()
    _runtime.load.cache_clear()


@pytest.mark.skipif(_runtime.sys.platform != "darwin", reason="macOS only")
def test_old_macos_says_so(monkeypatch):
    _runtime.load.cache_clear()
    monkeypatch.setattr(_runtime.platform, "mac_ver", lambda: ("12.6.1", ("", "", ""), "arm64"))
    with pytest.raises(ImportError, match="macOS 13"):
        NeuTTSMini()
    _runtime.load.cache_clear()


def refused(status):
    response = types.SimpleNamespace(status_code=status, headers={}, request=None)
    return GatedRepoError("gated", response=response)


@pytest.mark.parametrize("token, advice", [(None, "or set HF_TOKEN"), ("hf_x", "same account")])
def test_access_help(monkeypatch, token, advice):
    def snapshot_download(*_, **__):
        raise refused(403 if token else 401)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: token)
    monkeypatch.setattr(_hub.sys, "stdin", io.StringIO())
    with pytest.raises(PermissionError, match=f"huggingface.co/neuphonic/neutts-mini-1.*{advice}"):
        _hub.download("neuphonic/neutts-mini-1", ["a.gguf"], core_ml=False)


@pytest.mark.parametrize("core_ml", [True, False])
def test_core_ml_models_only_when_they_run(monkeypatch, core_ml):
    asked = []
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda repo, allow_patterns, revision: asked.extend(allow_patterns),
    )
    _hub.download("neuphonic/neutts-mini-1", ["a.gguf"], core_ml)
    assert asked == ["config.json", "a.gguf"] + (["*.mlmodelc/*"] if core_ml else [])


def test_no_core_ml_off_a_mac(monkeypatch):
    monkeypatch.setattr(_hub.sys, "platform", "linux")
    assert not _hub.core_ml_runs_here()


@needs_model
def test_bad_model_folders(tmp_path):
    with pytest.raises(FileNotFoundError, match="neutts-backbone"):
        NeuTTSMini(tmp_path)
    for name in (NeuTTSMini.BACKBONE_FILE, NeuTTSMini.DECODER_FILE):
        (tmp_path / name).write_bytes(b"not a model")
    with pytest.raises(RuntimeError):
        NeuTTSMini(tmp_path)


JAPANESE_VOICES = ["haruka", "kenji"]


@needs_model
@pytest.mark.parametrize(
    "speaker", [None, *(s for s in NeuTTSMini.SPEAKERS if s not in JAPANESE_VOICES)]
)
def test_inference(tts, speaker):
    audio = tts.infer("Testing.", speaker=speaker)
    assert isinstance(audio, np.ndarray) and audio.dtype == np.float32
    assert len(audio) > 0 and not np.isnan(audio).any()


@needs_model
@pytest.mark.parametrize("speaker", JAPANESE_VOICES)
def test_japanese_voices(japanese, speaker):
    assert len(japanese.infer("Testing.", speaker=speaker)) > 0


@needs_model
@pytest.mark.parametrize(
    "language,text", [("de", "Guten Tag."), ("fr", "Bonjour."), ("ko", "안녕하세요.")]
)
def test_languages(tts, language, text):
    assert len(tts.infer(text, language=language)) > 0


@pytest.fixture
def japanese(tts):
    try:
        tts._find_japanese()
    except FileNotFoundError:
        pytest.skip("no Japanese dictionary with this model")
    return tts


@needs_model
def test_japanese_is_spoken_word_by_word(japanese):
    audio, words = japanese.infer_with_words("今日はとても良い天気ですね。", language="ja")
    spoken = [w.text.strip(" 。") for w in words]
    assert spoken == ["きょー", "わ", "とても", "よい", "てんき", "です", "ね"]
    assert len(audio) / japanese.sample_rate > 1


def test_japanese_dictionary_comes_when_asked_for(monkeypatch, tmp_path):
    folder, asked = tmp_path / "0123abcd", []

    def snapshot_download(repo, allow_patterns, revision):
        asked.append((repo, allow_patterns, revision))
        (folder / "japanese").mkdir(parents=True)
        (folder / "japanese" / "sys.dic").touch()

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    tts = types.SimpleNamespace(_folder=folder, _repo="neuphonic/neutts-mini-1")
    for _ in range(2):
        NeuTTSMini._find_japanese(tts)
    assert asked == [("neuphonic/neutts-mini-1", ["config.json", "japanese/*"], "0123abcd")]


def test_local_folder_without_the_japanese_dictionary(tmp_path):
    tts = types.SimpleNamespace(_folder=tmp_path, _repo=str(tmp_path))
    with pytest.raises(
        FileNotFoundError, match="files of the folder `japanese` of huggingface.co/neuphonic"
    ):
        NeuTTSMini._find_japanese(tts)


@needs_model
def test_words(tts):
    audio, words = tts.infer_with_words(TEXT)
    spoken = [w.text.strip(".,") for w in words]
    assert spoken == ["It", "costs", "five", "dollars", "on", "May", "third"]
    assert all(0 <= w.start <= w.end <= len(audio) / tts.sample_rate + 0.1 for w in words)


@needs_model
@pytest.mark.parametrize(
    "language,spoken",
    [("en", "On third of May at two P M"), ("en-GB", "On third of May at fourteen hundred")],
)
def test_american_and_british_readings(tts, language, spoken):
    _, words = tts.infer_with_words("On 3 May at 14:00.", language=language)
    assert " ".join(w.text.strip(".,") for w in words) == spoken


@needs_model
def test_streaming_is_the_same_audio():
    tts = NeuTTSMini(MODEL, neural_engine="off", seed=1, watermark=False)
    whole, chunks = tts.infer(TEXT), list(tts.infer_stream(TEXT))
    assert len(chunks) > 1
    assert np.array_equal(np.concatenate(chunks), whole)


@needs_model
def test_streamed_words_are_the_words():
    tts = NeuTTSMini(MODEL, neural_engine="off", seed=1, watermark=False)
    whole, words = tts.infer_with_words(TEXT)
    pieces = list(tts.infer_stream_with_words(TEXT))
    chunks = list(tts.infer_stream(TEXT))
    assert [len(c) for c, _ in pieces] == [len(c) for c in chunks]
    assert np.array_equal(np.concatenate([c for c, _ in pieces]), whole)
    assert [w for _, ws in pieces for w in ws] == words


@needs_model
def test_watermark():
    if neutts.neutts_mini._load_watermarker(False) is None:
        pytest.skip("Perth is not installed or cannot load its watermarker")
    clean = NeuTTSMini(MODEL, neural_engine="off", seed=0, watermark=False)
    marked = NeuTTSMini(MODEL, neural_engine="off", seed=0, watermark=True)
    plain, wav = clean.infer(TEXT), marked.infer(TEXT)
    stream = np.concatenate(list(marked.infer_stream(TEXT)))
    detect = marked._watermarker.get_watermark
    assert marked.watermarked and not clean.watermarked and len(wav) == len(plain)
    assert not NeuTTSMini(MODEL, neural_engine="off", seed=0).watermarked
    assert detect(plain, 24_000).mean() < 0.5
    assert detect(wav, 24_000).mean() > 0.5 and detect(stream, 24_000).mean() > 0.5


@needs_model
def test_watermark_without_perth(monkeypatch):
    monkeypatch.setitem(sys.modules, "perth", None)
    assert not NeuTTSMini(MODEL, neural_engine="off", seed=0, watermark=None).watermarked
    with pytest.raises(ImportError, match=r"neutts\[watermark\]"):
        NeuTTSMini(MODEL, neural_engine="off", seed=0, watermark=True)


def test_perth_that_does_not_load_is_said(monkeypatch):
    def broken():
        raise ImportError("broken")

    monkeypatch.setattr(neutts.neutts_mini.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(neutts.neutts_mini, "_import_perth_watermarker", broken)
    with pytest.warns(UserWarning, match="Perth is installed but did not load"):
        assert neutts.neutts_mini._load_watermarker(False) is None


@pytest.mark.parametrize(
    "seed, error",
    [(-1, ValueError), (2**64, ValueError), (True, TypeError), (1.5, TypeError), ("7", TypeError)],
)
def test_seed_must_be_an_int(seed, error):
    with pytest.raises(error, match="seed must be"):
        NeuTTSMini(MODEL, neural_engine="off", seed=seed)


@pytest.mark.parametrize("watermark", [0, np.False_, "off"])
def test_watermark_must_be_none_or_a_bool(watermark):
    with pytest.raises(TypeError, match="watermark must be None, True or False"):
        NeuTTSMini(MODEL, neural_engine="off", seed=0, watermark=watermark)


def test_the_tail_perth_drops_stays_unmarked():
    model = types.SimpleNamespace(sample_rate=24_000)
    model._watermarker = types.SimpleNamespace(apply_watermark=lambda x, **_: x[:-150] * 0.5)
    wav = np.linspace(0.1, 0.2, 10_000, dtype=np.float32)
    out = NeuTTSMini._watermark(model, wav)
    assert len(out) == len(wav) and out.dtype == wav.dtype
    assert np.array_equal(out[:-150], wav[:-150] * 0.5) and np.array_equal(out[-150:], wav[-150:])


@needs_model
def test_models_made_on_two_threads_at_once():
    if neutts.neutts_mini._load_watermarker(False) is None:
        pytest.skip("Perth is not installed or cannot load its watermarker")
    made, errors = [], []

    def make():
        try:
            made.append(NeuTTSMini(MODEL, neural_engine="off", seed=0, watermark=None).watermarked)
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=make) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert made == [True, True] and not errors


@needs_model
@pytest.mark.parametrize(
    "text, language", [("こんにちは。", "ja"), ("안녕하세요.", "ko"), ("你好。", "zh")]
)
def test_text_in_another_script_names_its_language(tts, text, language):
    for call in (tts.infer, lambda *a: list(tts.infer_stream(*a))):
        with pytest.raises(ValueError, match=f'pass language="{language}"'):
            call(text)


@needs_model
def test_bad_requests(tts):
    for call in (tts.infer, tts.infer_stream):
        with pytest.raises(ValueError, match="Unknown speaker"):
            call("Testing.", speaker="dave")
        with pytest.raises(ValueError, match="Unsupported language"):
            call("Testing.", language="xx")
        with pytest.raises(TypeError):
            call(b"Testing.")
    with pytest.raises(ValueError):
        tts.infer("")
    with pytest.raises(ValueError):
        next(tts.infer_stream(""))
    with pytest.raises(ValueError, match="phoneme"):
        tts.infer("Please board the <phoneme:ʃɪp> now.")


LONG = "The quick brown fox jumps over the lazy dog. "


@needs_model
def test_text_too_long_for_one_call(tts):
    with pytest.raises(ValueError, match="too long"):
        tts.infer(LONG * 40)
    with pytest.raises(ValueError, match="too long"):
        next(tts.infer_stream(LONG * 40))
    with pytest.warns(UserWarning, match="30 s limit"):
        assert len(tts.infer(LONG * 13)) <= 30 * tts.sample_rate
    with pytest.warns(UserWarning, match="30 s limit"):
        list(tts.infer_stream(LONG * 13))


def recording(name):
    return SAMPLES / f"{name}.wav", (SAMPLES / f"{name}.txt").read_text(encoding="utf-8").strip()


@pytest.fixture
def cloner(tts):
    try:
        tts._find_encoder()
    except FileNotFoundError:
        pytest.skip("no voice encoder with this model")
    return tts


@needs_model
def test_cloning(cloner, tmp_path):
    wav, transcript = recording("dave")
    kept = tmp_path / "dave.mtv"
    cloner.add_voice("dave", wav, transcript, save_as=kept)
    cloned = cloner.infer(TEXT, speaker="dave")
    assert len(cloned) > 0 and not np.isnan(cloned).any()
    assert not np.array_equal(cloned, cloner.infer(TEXT, speaker="amelia"))
    cloner.add_voice("dave again", kept, transcript)
    assert np.array_equal(cloner.infer(TEXT, speaker="dave again"), cloned)


@needs_model
def test_cloning_from_samples_and_another_language(cloner):
    wav, transcript = recording("greta")
    samples, rate = soundfile.read(wav, dtype="float32")
    cloner.add_voice("greta", (samples, rate), transcript, language="de")
    assert len(cloner.infer("Guten Tag.", speaker="greta", language="de")) > 0
    assert len(cloner.infer("Testing.", speaker="greta")) > 0


@needs_model
def test_recordings_that_cannot_be_cloned(cloner):
    wav, transcript = recording("dave")
    samples, rate = soundfile.read(wav, dtype="float32")
    with pytest.raises(ValueError, match="built-in"):
        cloner.add_voice("amelia", wav, transcript)
    with pytest.raises(ValueError, match="Unsupported language"):
        cloner.add_voice("bad", wav, transcript, language="xx")
    with pytest.raises(ValueError, match="floats"):
        cloner.add_voice("bad", ((samples * 32767).astype(np.int16), rate), transcript)
    with pytest.raises(ValueError, match="between -1 and 1"):
        cloner.add_voice("bad", (samples * 32767, rate), transcript)
    with pytest.raises(ValueError, match="silent"):
        cloner.add_voice("bad", (samples[:3], 192000), "Hello.")
    for audio, text in (
        ((np.zeros(rate * 5, dtype=np.float32), rate), transcript),
        ((samples[: rate // 2], rate), transcript),
        ((samples, rate), ""),
    ):
        with pytest.raises((ValueError, RuntimeError)):
            cloner.add_voice("bad", audio, text)
    with pytest.raises(ValueError, match="Unknown speaker"):
        cloner.infer("Testing.", speaker="bad")


@needs_model
def test_odd_names_recordings_and_transcripts(cloner, tmp_path):
    wav, transcript = recording("dave")
    samples, rate = soundfile.read(wav, dtype="float32")
    for name, error in ((None, TypeError), (1, TypeError), ("", ValueError)):
        with pytest.raises(error, match="name"):
            cloner.add_voice(name, wav, transcript)
    for audio, error in (
        ((samples.reshape(1, 1, -1), rate), ValueError),
        ((np.zeros(0, dtype=np.float32), rate), ValueError),
        (samples, TypeError),
        (tmp_path / "missing.wav", FileNotFoundError),
    ):
        with pytest.raises(error):
            cloner.add_voice("odd", audio, transcript)
    with pytest.raises(FileNotFoundError, match="no folder"):
        cloner.add_voice("odd", wav, transcript, save_as=tmp_path / "missing" / "odd.mtv")
    with pytest.raises(ValueError, match='pass language="ja"'):
        cloner.add_voice("odd", wav, "今日はいい天気ですね。")
    with pytest.raises(ValueError, match="Unknown speaker"):
        cloner.infer("Testing.", speaker="odd")


@needs_model
def test_over_20_seconds_of_speech_is_refused(cloner):
    wav, transcript = recording("dave")
    samples, rate = soundfile.read(wav, dtype="float32")
    with pytest.raises(ValueError, match="at most 20"):
        cloner.add_voice("long", (np.concatenate([samples] * 4), rate), " ".join([transcript] * 4))


@needs_model
def test_a_transcript_far_longer_than_the_recording_is_refused(cloner):
    wav, transcript = recording("dave")
    with pytest.raises(ValueError, match="too many words"):
        cloner.add_voice("long", wav, " ".join([transcript] * 400))


@needs_model
def test_a_short_recording_is_cloned_with_a_warning(cloner):
    audio = cloner.infer("Hello there.", speaker="oscar")
    with pytest.warns(UserWarning, match="under 3 seconds"):
        cloner.add_voice("short", (audio, cloner.sample_rate), "Hello there.")
    assert len(cloner.infer(TEXT, speaker="short")) > 0


@needs_model
def test_a_long_recording_is_cloned_with_a_warning(cloner):
    parts = [recording(name) for name in ("jo", "paul")]
    audio = np.concatenate([soundfile.read(wav, dtype="float32")[0] for wav, _ in parts])
    with pytest.warns(UserWarning, match="long recording"):
        cloner.add_voice("long", (audio, 22050), " ".join(text for _, text in parts))
    assert len(cloner.infer(TEXT, speaker="long")) > 0


@needs_model
def test_a_transcript_that_does_not_fit_warns_about_the_timings(cloner):
    wav, _ = recording("dave")
    with pytest.warns(UserWarning, match="word timings may be off"):
        cloner.add_voice("no", wav, "No.")
    assert len(cloner.infer(TEXT, speaker="no")) > 0


@needs_model
def test_each_warning_is_said(cloner, monkeypatch):
    make = cloner._lib.neutts_voice_create_ex

    def every_warning(*args):
        status = make(*args)
        args[-1]._obj.value = 0b1111
        return status

    monkeypatch.setattr(cloner._lib, "neutts_voice_create_ex", every_warning)
    wav, transcript = recording("greta")
    with pytest.warns(UserWarning) as said:
        cloner.add_voice("greta", wav, transcript, language="de")
    assert len({str(w.message) for w in said}) == 4


VOICES_DIR = pathlib.Path(neutts.neutts_mini.__file__).parent / "voices"


@needs_model
def test_save_as_must_be_a_voice_file(tts, tmp_path):
    wav, transcript = recording("dave")
    with pytest.raises(ValueError, match=r"\.mtv"):
        tts.add_voice("dave", wav, transcript, save_as=tmp_path / "dave.voice")


@needs_model
def test_damaged_voice_files(tts, tmp_path):
    huge = tmp_path / "huge.mtv"  # its header asks for 10 GB
    huge.write_bytes(b"MTV1" + struct.pack("<III", 5_000_000, 512, 10) + bytes(1000))
    nan = tmp_path / "nan.mtv"
    good = bytearray((VOICES_DIR / "amelia.mtv").read_bytes())
    good[16:20] = struct.pack("<f", float("nan"))
    nan.write_bytes(good)
    for voice in (huge, nan):
        with pytest.raises((ValueError, RuntimeError), match="damaged"):
            tts.add_voice("bad", voice, "Testing.")


@needs_model
def test_remove_voice(tts, tmp_path):
    saved = tmp_path / "copy.mtv"
    saved.write_bytes((VOICES_DIR / "oscar.mtv").read_bytes())
    transcript = neutts.neutts_mini._VOICES["oscar"]["transcript"]
    tts.add_voice("copy", saved, transcript)
    tts.add_voice("copy", saved, transcript)  # replaces the first, which is closed
    assert len(tts.infer(TEXT, speaker="copy")) > 0
    unread = tts.infer_stream(TEXT, speaker="copy")  # takes its voice when first read
    tts.remove_voice("copy")
    assert "copy" not in tts._open_voices
    with pytest.raises(ValueError, match="Unknown speaker"):
        tts.infer(TEXT, speaker="copy")
    with pytest.raises(ValueError, match="Unknown speaker"):
        next(unread)
    assert len(tts.infer(TEXT)) > 0  # the stream that never started holds nothing
    for name in ("copy", "amelia"):
        with pytest.raises(ValueError, match="add_voice"):
            tts.remove_voice(name)


@needs_model
def test_closing_the_model_ends_a_stream():
    tts = NeuTTSMini(MODEL, neural_engine="off", seed=0)
    chunks = tts.infer_stream(TEXT * 10)
    next(chunks)
    tts.close()
    reader = threading.Thread(target=lambda: list(chunks), daemon=True)
    reader.start()
    reader.join(60)
    assert not reader.is_alive(), "the reader still waits for the end of the stream"


@needs_model
def test_stopping_a_stream(tts):
    chunks = tts.infer_stream(TEXT * 20)
    next(chunks)
    with pytest.raises(RuntimeError, match="stream is still open"):
        tts.infer("Testing.")
    chunks.close()
    assert len(tts.infer("Testing.")) > 0
    for _ in tts.infer_stream(TEXT * 20):
        break
    assert len(tts.infer("Testing.")) > 0


@needs_model
def test_threads_take_turns(tts):
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(len(tts.infer("Testing."))))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert len(results) == 4 and all(results)


@needs_model
def test_a_pool_thread_waits_for_a_stream_another_thread_reads(tts):
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        chunks = tts.infer_stream(TEXT * 3)
        pool.submit(next, chunks).result()
        other = pool.submit(tts.infer, "Testing.")  # on the thread that read the stream last
        time.sleep(0.5)
        assert len(list(chunks)) > 0
        assert len(other.result(60)) > 0


@needs_model
def test_a_pool_thread_waits_for_a_stream_it_did_not_open(tts):
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        chunks = tts.infer_stream(TEXT * 20)
        next(chunks)
        pool.submit(next, chunks).result()
        other = pool.submit(tts.infer, "Testing.")
        time.sleep(neutts.neutts_mini._OTHER_READER + 1)
        assert len(list(chunks)) > 0
        assert len(other.result(60)) > 0


@needs_model
def test_close():
    tts = NeuTTSMini(MODEL, neural_engine="off")
    next(tts.infer_stream(TEXT * 20))
    tts.close()
    tts.close()
    with pytest.raises(ValueError, match="closed"):
        tts.infer("Testing.")


@needs_model
def test_seed_semantics():
    unseeded = NeuTTSMini(MODEL, neural_engine="off", watermark=False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        takes = [unseeded.infer(TEXT) for _ in range(2)]
    seeds = [int(s) for s in re.findall(r"Using seed (\d+)", buf.getvalue())]
    assert len(set(seeds)) == 2
    assert not np.array_equal(takes[0], takes[1])
    # The first take of a newly loaded model comes back with its seed.
    recovered = NeuTTSMini(MODEL, neural_engine="off", seed=seeds[0], watermark=False)
    assert np.array_equal(recovered.infer(TEXT), takes[0])
