"""NEUTTS_MINI_MODEL names the repo or local folder to test; without it, only the checks that need
no model run."""

import concurrent.futures
import contextlib
import io
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
import threading
import time
import types
import warnings

import huggingface_hub
import huggingface_hub.constants
import numpy as np
import pytest

try:
    import httpx2 as httpx
except ImportError:
    import httpx
import soundfile
from huggingface_hub.errors import GatedRepoError

import neutts
from neutts import NeuTTSMini, _hub, _runtime

MODEL = os.environ.get("NEUTTS_MINI_MODEL")
TEXT = "It costs $5 on 3 May."
needs_model = pytest.mark.skipif(not MODEL, reason="NEUTTS_MINI_MODEL is not set")
SAMPLES = pathlib.Path(__file__).parents[1] / "samples"
VOICES_DIR = pathlib.Path(neutts.neutts_mini.__file__).parent / "voices"


@pytest.fixture(scope="module")
def tts():
    return NeuTTSMini(MODEL, neural_engine="off", seed=0, watermark=False)


def test_speakers():
    names = (
        "arthur nora jonas lena javier valeria camille louis elise giulia luca haruka ren "
        "minji junho rafael sofia wei lin jun"
    )
    assert NeuTTSMini.SPEAKERS == tuple(names.split())


def test_voices_of_earlier_versions():
    names = "amelia oscar lucia felix carmen diego chloe marco kenji beatriz mei hao"
    voices = neutts.neutts_mini._VOICES
    assert set(voices) - set(NeuTTSMini.SPEAKERS) == set(names.split())
    for name, info in voices.items():
        assert (VOICES_DIR / f"{name}.mtv").is_file()
        if "replaced_by" in info:
            assert info["replaced_by"] in NeuTTSMini.SPEAKERS
            assert voices[info["replaced_by"]]["language"] == info["language"]


@needs_model
def test_voices_of_earlier_versions_speak_with_a_warning(tts):
    with pytest.warns(FutureWarning, match="use 'nora'") as caught:
        assert len(tts.infer("Testing.", speaker="amelia")) > 0
        assert sum(map(len, tts.infer_stream("Testing.", speaker="amelia"))) > 0
    assert [w.filename for w in caught] == [__file__] * 2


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


@pytest.mark.parametrize(
    "machine, flags, hwcap, message",
    [
        ("x86_64", "fpu sse4_2 avx", 0, "no AVX2"),
        ("aarch64", "", 1 << 10, "no Armv8.2 dot product"),
    ],
)
def test_unsupported_processor_says_so_before_loading(
    monkeypatch, tmp_path, machine, flags, hwcap, message
):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(f"processor\t: 0\nflags\t\t: {flags}\n")
    (tmp_path / "libneutts.so").touch()
    _runtime.load.cache_clear()
    monkeypatch.setattr(_runtime, "__file__", str(tmp_path / "_runtime.py"))
    monkeypatch.setattr(_runtime.sys, "platform", "linux")
    monkeypatch.setattr(_runtime.platform, "machine", lambda: machine)
    monkeypatch.setattr(_runtime, "_CPUINFO", str(cpuinfo))
    monkeypatch.setattr(_runtime, "_linux_hwcap", lambda: hwcap)
    monkeypatch.setattr(_runtime.C, "CDLL", lambda *_: pytest.fail("the library was loaded"))
    with pytest.raises(RuntimeError, match=message):
        _runtime.load()
    _runtime.load.cache_clear()


def test_processor_with_avx2_passes(monkeypatch, tmp_path):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nflags\t\t: fpu avx avx2 fma f16c\n")
    monkeypatch.setattr(_runtime.sys, "platform", "linux")
    monkeypatch.setattr(_runtime.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(_runtime, "_CPUINFO", str(cpuinfo))
    assert _runtime._cpu_problem() is None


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


def nothing_cached(online):
    """A snapshot_download with an empty cache: every download is a call of `online`."""

    def snapshot_download(repo, allow_patterns, revision, local_files_only=False):
        if local_files_only:
            raise huggingface_hub.errors.LocalEntryNotFoundError("not cached")
        return online(repo, allow_patterns, revision)

    return snapshot_download


@pytest.mark.parametrize("core_ml", [True, False])
def test_core_ml_models_only_when_they_run(monkeypatch, core_ml):
    asked = []
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        nothing_cached(lambda repo, patterns, revision: asked.extend(patterns)),
    )
    _hub.download("neuphonic/neutts-mini-1", ["a.gguf"], core_ml)
    assert asked == ["config.json", "a.gguf", *_hub._LICENCES] + (
        ["*.mlmodelc/*"] if core_ml else []
    )


def test_downloads_are_of_the_release_commit(monkeypatch):
    asked = []
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        nothing_cached(lambda repo, patterns, revision: asked.append(revision)),
    )
    _hub.download("neuphonic/neutts-mini-1", ["a.gguf"], False)
    _hub.download("neuphonic/neutts-mini-1", ["a.gguf"], False, revision="main")
    _hub.download("someone/other", ["a.gguf"], False)
    assert asked == [_hub.RELEASE, "main", "main"]


def test_a_drawn_seed_fits_32_bits(monkeypatch):
    monkeypatch.setattr("random.randint", lambda low, high: high)
    assert NeuTTSMini._call_seed(types.SimpleNamespace(_seed=None)) == 2**32 - 1


def test_mini_passes_its_revision_on(monkeypatch, tmp_path):
    asked = []

    def download(repo, names, core_ml, revision=None):
        asked.append(revision)
        for name in names:
            (tmp_path / name).touch()
        return str(tmp_path)

    monkeypatch.setattr(_hub, "download", download)
    tts = NeuTTSMini.__new__(NeuTTSMini)
    tts._repo, tts._revision = "neuphonic/neutts-mini-1", "v1"
    tts._find_model(tts._repo, False)
    tts._find_encoder()
    assert asked == ["v1", "v1"]


def test_a_repo_needs_one_gguf(monkeypatch, tmp_path):
    asked = []

    def download(repo, patterns, revision):
        asked.append((repo, patterns, revision))
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", nothing_cached(download))
    monkeypatch.setattr(
        huggingface_hub, "list_repo_files", lambda repo, revision: ["README.md", "a.gguf", "b.gguf"]
    )
    with pytest.raises(ValueError, match="exactly one GGUF file. It holds: a.gguf, b.gguf"):
        _hub.download_gguf("someone/several-gguf")
    assert not asked
    (tmp_path / "nano.gguf").touch()
    repo = "neuphonic/neutts-nano-q4-gguf"
    assert _hub.download_gguf(repo) == str(tmp_path / "nano.gguf")
    assert _hub.download_gguf(repo, "main") == str(tmp_path / "nano.gguf")
    assert asked == [(repo, ["*.gguf"], _hub.pinned(repo)), (repo, ["*.gguf"], "main")]


def test_a_commit_on_disk_is_used_without_the_hub(monkeypatch, tmp_path):
    online = []

    def snapshot_download(repo, allow_patterns, revision, local_files_only=False):
        if not local_files_only:
            online.append(allow_patterns)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)

    def went_online(names=("a.gguf",), core_ml=False, revision=None):
        online.clear()
        assert _hub.download("neuphonic/neutts-mini-1", names, core_ml, revision) == str(tmp_path)
        return bool(online)

    (tmp_path / "config.json").touch()
    assert went_online()  # a.gguf is missing
    (tmp_path / "a.gguf").touch()
    assert not went_online()  # the licence files are missing, the model's are not
    assert went_online(names=("a.gguf", "encoder.gguf"))
    assert went_online(revision="main")  # a branch can move
    for name in _hub._CORE_ML:
        assert went_online(core_ml=True)
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    assert not went_online(core_ml=True)
    online.clear()
    assert _hub.download_gguf("neuphonic/neutts-nano-q4-gguf") == str(tmp_path / "a.gguf")
    assert not online


def test_a_cache_without_the_licence_files_opens_with_the_real_hub(monkeypatch, tmp_path):
    # as neutts 2.0 leaves it: the model's files, and the Hub's listing of every file at the commit
    names = ["config.json", NeuTTSMini.BACKBONE_FILE, NeuTTSMini.DECODER_FILE]
    listed = [*names, "LICENSE", "THIRD_PARTY_NOTICES.md", "licenses/Apache-2.0.txt"]
    repo = tmp_path / "models--neuphonic--neutts-mini-1"
    snapshot = repo / "snapshots" / _hub.RELEASE
    snapshot.mkdir(parents=True)
    for name in names:
        (snapshot / name).write_text("x")
    (repo / "trees").mkdir()
    files = {name: {"size": 1, "blob_id": "0" * 40} for name in listed}
    (repo / "trees" / f"{_hub.RELEASE}.json").write_text(
        json.dumps({"format_version": 1, "files": files})
    )
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    real = huggingface_hub.snapshot_download

    def snapshot_download(*args, local_files_only=False, **kwargs):
        assert local_files_only, "went online"
        return real(*args, local_files_only=True, **kwargs)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    folder = _hub.download(_hub.REPO, names[1:], False)
    assert pathlib.Path(folder) == snapshot


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize(
    "error",
    [
        huggingface_hub.errors.OfflineModeIsEnabled("offline"),
        httpx.ConnectError("no network"),
        huggingface_hub.errors.HfHubHTTPError(
            "down", response=types.SimpleNamespace(status_code=503, headers={}, request=None)
        ),
        huggingface_hub.errors.LocalEntryNotFoundError("listing names a missing file"),
    ],
    ids=["offline mode", "no network", "hub down", "offline listing"],
)
def test_without_a_connection_the_cached_files_are_used(monkeypatch, error, cached):
    def snapshot_download(repo, allow_patterns, revision, local_files_only=False):
        if not local_files_only:
            raise error
        if not cached:
            raise huggingface_hub.errors.LocalEntryNotFoundError("not cached")
        return f"cache/{revision}"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    if cached:
        folder = _hub.download("neuphonic/neutts-mini-1", ["a.gguf"], False)
        assert folder == f"cache/{_hub.RELEASE}"
    else:
        with pytest.raises(type(error), match=str(error)):
            _hub.download("neuphonic/neutts-mini-1", ["a.gguf"], False)


def test_a_refused_download_does_not_stop_a_cached_branch(monkeypatch, tmp_path):
    def snapshot_download(repo, allow_patterns, revision, local_files_only=False):
        if not local_files_only:
            response = types.SimpleNamespace(status_code=401, headers={}, request=None)
            raise huggingface_hub.errors.HfHubHTTPError("licence refused", response=response)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
    (tmp_path / "config.json").touch()
    with pytest.raises(PermissionError):  # a.gguf is missing
        _hub.download("neuphonic/neutts-mini-1", ["a.gguf"], False, "main")
    (tmp_path / "a.gguf").touch()
    assert _hub.download("neuphonic/neutts-mini-1", ["a.gguf"], False, "main") == str(tmp_path)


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


JAPANESE_VOICES = ["haruka", "ren"]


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


@pytest.fixture
def language_checker():
    lib = types.SimpleNamespace(neutts_supports_language=lambda model, code: code != b"af")
    tts = types.SimpleNamespace(_model=True, _lock=threading.Lock(), _lib=lib)
    return lambda language: NeuTTSMini._check_language(tts, language)


@pytest.mark.parametrize("language", ["en-ZA", "en-AU", "en-NZ", "en-IE", "en-IN", "EN_au"])
def test_day_first_english_readings(language_checker, language):
    assert language_checker(language) == "en-GB"


@pytest.mark.parametrize("language", ["en", "en-US", "en-GB", "en_gb", "fr-FR"])
def test_existing_readings(language_checker, language, recwarn):
    assert language_checker(language) == language
    assert not recwarn


def test_unknown_english_region_warns(language_checker):
    with pytest.warns(UserWarning, match="en-SC.*American"):
        assert language_checker("en-SC") == "en-SC"
    with pytest.raises(ValueError, match="Unsupported language"):
        language_checker("af")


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
    audio, words = japanese.infer_with_words("今日はとても良い天気ですね。", language="ja", as_written=False)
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
    patterns = ["config.json", "japanese/*", "LICENSE", "licenses/*"]
    assert asked == [("neuphonic/neutts-mini-1", patterns, "0123abcd")]


def test_local_folder_without_the_japanese_dictionary(tmp_path):
    tts = types.SimpleNamespace(_folder=tmp_path, _repo=str(tmp_path))
    with pytest.raises(
        FileNotFoundError, match="files of the folder `japanese` of huggingface.co/neuphonic"
    ):
        NeuTTSMini._find_japanese(tts)


@needs_model
def test_words(tts):
    audio, words = tts.infer_with_words(TEXT, as_written=False)
    spoken = [w.text.strip(".,") for w in words]
    assert spoken == ["It", "costs", "five", "dollars", "on", "May", "third"]
    assert all(0 <= w.start <= w.end <= len(audio) / tts.sample_rate + 0.1 for w in words)


@needs_model
def test_words_as_written(tts):
    audio, words = tts.infer_with_words(TEXT)
    assert [w.text for w in words] == ["It", "costs", "$5", "on", "3 May."]
    assert all(TEXT[w.char_start : w.char_end] == w.text and w.spoken for w in words)
    assert all(a.end <= b.start for a, b in zip(words, words[1:]))
    assert all(0 <= w.start <= w.end <= len(audio) / tts.sample_rate + 0.1 for w in words)


@needs_model
@pytest.mark.parametrize(
    "language,text,written",
    [
        ("zh", "我有3个苹果。", ["我", "有", "3", "个", "苹", "果。"]),
        ("ja", "東京へ行く。", ["東京", "へ", "行く。"]),
        ("ja", "2025年1月1日に行きました。", "2025 年 1月 1日 に 行き まし た。".split()),
        ("ja", "午後2時30分に払いました。", "午後 2 時 30 分 に 払い まし た。".split()),
        ("ja", "1,299円で3.5倍の量。", "1,299 円 で 3.5 倍 の 量。".split()),
        ("ja", "8日に8本の木を植えた。", "8日 に 8 本 の 木 を 植え た。".split()),
        ("ja", "期間は6か月です。", "期間 は 6 か月 です。".split()),
        ("ja", "これは14番に似ている。", "これ は 14 番 に 似 て いる。".split()),
        ("ja", "3時に三十人が三重に着いた。", "3 時 に 三 十 人 が 三 重 に 着い た。".split()),
        ("ja", "20時に十分休んだ。", "20 時 に 十分 休ん だ。".split()),
    ],
)
def test_words_as_written_without_spaces(tts, language, text, written):
    if language == "ja":
        try:
            tts._find_japanese()
        except FileNotFoundError:
            pytest.skip("no Japanese dictionary with this model")
    _, words = tts.infer_with_words(text, language=language)
    assert [w.text for w in words] == written


@needs_model
@pytest.mark.parametrize(
    "text,written",
    [
        ("Press the +-key to zoom.", ["Press", "the", "+-key", "to", "zoom."]),
        ("On 1 May, Dr. Smith arrived.", ["On", "1 May, Dr.", "Smith", "arrived."]),
        ("Open 7am to 6pm.", ["Open", "7am", "to", "6pm."]),
    ],
)
def test_words_as_written_keeps_readings_with_their_source(tts, text, written):
    _, words = tts.infer_with_words(text)
    assert [w.text for w in words] == written


@needs_model
@pytest.mark.parametrize(
    "language,text,written",
    [
        ("en", "It’s John’s car.", ["It’s", "John’s", "car."]),
        ("en", "café résumé naïve", ["café", "résumé", "naïve"]),
        ("fr", "C’est l’été, n’est-ce pas ?", ["C’est", "l’été,", "n’est-ce", "pas ?"]),
    ],
)
def test_words_as_written_with_curly_apostrophes_and_accents(tts, language, text, written):
    _, words = tts.infer_with_words(text, language=language)
    assert [w.text for w in words] == written


@needs_model
def test_words_as_written_marks_what_is_not_read(tts):
    text = "Hi 😀 there!"
    _, words = tts.infer_with_words(text)
    assert [(w.text, w.spoken) for w in words] == [("Hi", True), ("😀", False), ("there!", True)]
    assert words[1].start == words[1].end == words[0].end


@needs_model
def test_as_written_must_be_a_bool(tts):
    with pytest.raises(TypeError, match="as_written"):
        tts.infer_with_words(TEXT, as_written=1)


@needs_model
@pytest.mark.parametrize(
    "language,spoken",
    [("en", "On third of May at two P M"), ("en-GB", "On third of May at fourteen hundred")],
)
def test_american_and_british_readings(tts, language, spoken):
    _, words = tts.infer_with_words("On 3 May at 14:00.", language=language, as_written=False)
    assert " ".join(w.text.strip(".,") for w in words) == spoken


@needs_model
@pytest.mark.parametrize(
    "language,text,spoken",
    [
        ("en", "BREAKING NEWS: it is NOT over.", "Breaking news it is not over"),
        ("en", "The BBC and NASA met in the USA.", "The B B C and NASA met in the U S A"),
        ("fr", "LA MER EST CALME, dit la SNCF.", "La mer est calme dit la S N C F"),
        ("de", "DAS IST WICHTIG für die CDU.", "Das ist wichtig für die C D U"),
        ("it", "IL MARE È CALMO.", "Il mare è calmo"),
    ],
)
def test_words_in_capitals_are_read_and_acronyms_spelled(tts, language, text, spoken):
    _, words = tts.infer_with_words(text, language=language, as_written=False)
    assert " ".join(w.text.strip(".,") for w in words) == spoken


@needs_model
@pytest.mark.parametrize(
    "language,text,spoken",
    [
        ("en", "Søren and Łukasz have 5G.", "Soren and Lukasz have five G"),
        ("en", "Take 20 μg in the 1900s.", "Take twenty micrograms in the nineteen hundreds"),
        ("en", "It is 10 € per month, or 5 m².", "It is ten euros per month or five square meters"),
        ("en", "ISBN 978-3-16-148410-0.", "I S B N nine seven eight three one six one four eight four one zero zero"),
        ("fr", "Viens à 3 p.m. demain.", "Viens à trois heures de l'après-midi demain"),
        ("it", "Costa -$20.", "Costa meno venti dollari"),
        ("zh", "今天-5度。", "jin1 tian1 fu4 wu3 du4"),
        ("it", "Quanto fa 3-1=2?", "Quanto fa tre meno uno uguale a due?"),
        ("de", "Wir kommen um 14h30.", "Wir kommen um vierzehn Uhr dreißig"),
        ("es", "Es a las 14h30.", "Es a las catorce treinta"),
        ("it", "Parte alle 14h30.", "Parte alle quattordici e trenta"),
    ],
)
def test_names_units_signs_and_times_are_read(tts, language, text, spoken):
    _, words = tts.infer_with_words(text, language=language, as_written=False)
    assert " ".join(w.text.strip(".,") for w in words) == spoken


@needs_model
@pytest.mark.parametrize(
    "language,text,spoken",
    [
        ("en", "It was at 300-1000 metres.", "It was at three hundred to one thousand metres"),
        ("en", "Call 300-1000 people.", "Call three hundred to one thousand people"),
        ("it", "Offerta - €10.", "Offerta dieci euro"),
        ("it", "Un 3-1 = vittoria.", "Un tre a uno vittoria"),
        ("ko", "할인 - $20.", "할인 이십 달러"),
        ("zh", "比分20 -25度。", "bi3 fen1 er4 shi2 dao4 er4 shi2 wu3 du4"),
    ],
)
def test_a_dash_between_words_or_quantities_is_not_a_minus(tts, language, text, spoken):
    _, words = tts.infer_with_words(text, language=language, as_written=False)
    assert " ".join(w.text.strip(".,") for w in words) == spoken


@needs_model
@pytest.mark.parametrize(
    "text,spoken",
    [
        ("He cracked an egg. The lake was all ice.", "He cracked an egg The lake was all ice"),
        ("My sister is a pro.", "My sister is a pro"),
        ("Sen. Hale met Gov. Ortiz.", "Senator Hale met Governor Ortiz"),
        ("See p. 12 and Art. 5.", "See page twelve and Article five"),
        ("Yields of 4.2-3.9 tonnes.", "Yields of four point two to three point nine tonnes"),
        ("She gave it 9.5/10 in the 1990's.", "She gave it nine point five out of ten in the nineteen nineties"),
        ("Tea w/o milk, and/or with lemon.", "Tea without milk and or with lemon"),
        ("In Act V of the play.", "In Act five of the play"),
        ("He served in WWII.", "He served in World War two"),
        ("The famous 360's sold well.", "The famous three sixties sold well"),
        ("Winds of 64 km / h and 5 mg/kg.", "Winds of sixty four kilometers per hour and five milligrams per kilogram"),
    ],
)
def test_english_words_ranges_and_slashes_are_read(tts, text, spoken):
    _, words = tts.infer_with_words(text, language="en", as_written=False)
    assert " ".join(w.text.strip(".,") for w in words) == spoken


@needs_model
@pytest.mark.parametrize(
    "text,spoken",
    [
        ("Delivered: 09/10.", "Delivered ninth of October"),
        ("It logs to /var/log/app.", "It logs to slash var slash log slash app"),
        ("Winds of 100 miles/hour.", "Winds of one hundred miles per hour"),
        ("Fig. 3 shows it.", "figure three shows it"),
        ("NEW YORK (CNN/Money) - Stocks fell.", "New york C N N slash Money Stocks fell"),
        ("Rose to HK$3.15 -2- today.", "Rose to three Hong Kong dollars and fifteen cents minus two today"),
        ("Y100's Jingle Ball starts.", "Y one zero zero's Jingle Ball starts"),
        ("He held 5.5 W/kg.", "He held five point five W per kilogram"),
        ("My hon. Friend spoke.", "My Honorable Friend spoke"),
        ("See fig. A for details.", "See figure A for details"),
        ("He lives on 5th ave. The rent is high.", "He lives on fifth avenue The rent is high"),
        ("It took 1/100 of a second.", "It took one slash one hundred of a second"),
        ("It costs $2.50/100 g.", "It costs two dollars and fifty cents slash one hundred grams"),
        ("3.5 - 2.1 = 1.4", "Three point five minus two point one equals one point four"),
        ("She studied Modern Art. 5 people came.", "She studied Modern Art five people came"),
        ("Reach Level X to win.", "Reach Level X to win"),
    ],
)
def test_english_dates_paths_and_units_keep_their_reading(tts, text, spoken):
    _, words = tts.infer_with_words(text, language="en-GB", as_written=False)
    assert " ".join(w.text.strip(".,") for w in words) == spoken


@needs_model
@pytest.mark.parametrize(
    "language,text,spoken",
    [
        ("en", "It costs $10-$20.", "It costs ten dollars to twenty dollars"),
        ("en", "It costs $10-20.", "It costs ten dollars to twenty dollars"),
        ("en", "It costs $10-$20 million.", "It costs ten to twenty million dollars"),
        ("en", "Adult $10 - $5 child.", "Adult ten dollars five dollars child"),
        ("fr", "Cela coûte 10€-20€.", "Cela coûte dix euros à vingt euros"),
        ("de", "Es kostet 10 €-20 €.", "Es kostet zehn Euro bis zwanzig Euro"),
        ("es", "Cuesta $10-$20.", "Cuesta diez dólares a veinte dólares"),
        ("pt", "Custa R$10-R$20.", "custa dez reais a vinte reais"),
        ("it", "Costa 10-20 €.", "Costa dieci a venti euro"),
        ("de", "Tageskarte 12 € 10–18 Uhr.", "Tageskarte zwölf Euro zehn bis achtzehn Uhr"),
        ("ko", "가격은 $10-$20입니다.", "가격은 십 달러에서 이십 달러입니다"),
        ("zh", "价格是$10-$20。", "jia4 ge2 shi4 shi2 mei3 yuan2 dao4 er4 shi2 mei3 yuan2"),
        ("en", "The USB-C port.", "The U S B C port"),
        ("de", "Ein USB-C-Kabel.", "Ein U S B C-Kabel"),
        ("ko", "USB-C를 쓴다.", "유 에스 비 씨를 쓴다"),
        ("ko", "회의는 14:30에 시작합니다.", "회의는 십사시 삼십분에 시작합니다"),
        ("ko", "07:05에 만나요.", "일곱 시 오 분에 만나요"),
        ("ko", "3:2로 이겼다.", "삼 대 이로 이겼다"),
        ("ko", "비율은 16:10입니다.", "비율은 십육 대 십입니다"),
        ("zh", "请拨打13812345678。", "qing3 bo1 da3 yi1 san1 ba1 yi1 er4 san1 si4 wu3 liu4 qi1 ba1"),
    ],
)
def test_prices_times_and_phone_numbers_are_read(tts, language, text, spoken):
    _, words = tts.infer_with_words(text, language=language, as_written=False)
    assert " ".join(w.text.strip(".,") for w in words) == spoken


@needs_model
@pytest.mark.parametrize(
    "text,spoken",
    [
        ("会議は14:30です。", "かいぎわじゅーよじさんじゅっぷんです"),
        ("９：０５に出発。", "くじごふんにしゅっぱつ"),
        ("電話は090-1234-5678です。", "でんわわぜろきゅーぜろいちにーさんよんごーろくななはちです"),
        ("価格は$10-$20です。", "かかくわじゅーどるからにじゅーどるです"),
        ("楽しい😊明日🎉", "たのしいあした"),
    ],
)
def test_japanese_prices_times_and_phone_numbers_are_read(japanese, text, spoken):
    _, words = japanese.infer_with_words(text, language="ja", as_written=False)
    assert "".join(w.text.strip("、。 ") for w in words).replace(" ", "") == spoken


@needs_model
def test_streaming_is_the_same_audio():
    tts = NeuTTSMini(MODEL, neural_engine="off", seed=1, watermark=False)
    whole, chunks = tts.infer(TEXT), list(tts.infer_stream(TEXT))
    assert len(chunks) > 1
    assert np.array_equal(np.concatenate(chunks), whole)


@needs_model
def test_streamed_words_are_the_words():
    tts = NeuTTSMini(MODEL, neural_engine="off", seed=1, watermark=False)
    whole, words = tts.infer_with_words(TEXT, as_written=False)
    pieces = list(tts.infer_stream_with_words(TEXT, as_written=False))
    chunks = list(tts.infer_stream(TEXT))
    assert [len(c) for c, _ in pieces] == [len(c) for c in chunks]
    assert np.array_equal(np.concatenate([c for c, _ in pieces]), whole)
    assert [w for _, ws in pieces for w in ws] == words


@needs_model
@pytest.mark.parametrize(
    "text", [TEXT, "Hi 😀 there!", "On 1 May, Dr. Smith arrived.", "It works 😀", "2025年1月1日に行きました。"]
)
def test_streamed_words_as_written_are_the_words_as_written(text):
    tts = NeuTTSMini(MODEL, neural_engine="off", seed=1, watermark=False)
    language = "ja" if "年" in text else None
    if language:
        try:
            tts._find_japanese()
        except FileNotFoundError:
            pytest.skip("no Japanese dictionary with this model")
    whole, words = tts.infer_with_words(text, language=language)
    pieces = list(tts.infer_stream_with_words(text, language=language))
    chunks = list(tts.infer_stream(text, language=language))
    assert [len(c) for c, _ in pieces] == [len(c) for c in chunks]
    assert np.array_equal(np.concatenate([c for c, _ in pieces]), whole)
    assert [w for _, ws in pieces for w in ws] == words
    with pytest.raises(TypeError, match="as_written"):
        tts.infer_stream_with_words(text, as_written=1)


@needs_model
def test_sentences_are_made_one_by_one():
    tts = NeuTTSMini(MODEL, neural_engine="off", seed=1, watermark=False)
    parts = ["Is it $5?", "Yes, it is.", "On 1 May, Dr. Smith arrived."]
    text = " ".join(parts)
    alone = [tts.infer_with_words(part) for part in parts]
    wav = np.concatenate([audio for audio, _ in alone])
    pieces = list(tts.infer_stream_with_words(text, sentences=True))
    words = [w for _, ws in pieces for w in ws]
    assert np.array_equal(np.concatenate([chunk for chunk, _ in pieces]), wav)
    assert np.array_equal(np.concatenate(list(tts.infer_stream(text, sentences=True))), wav)
    assert not np.array_equal(np.concatenate(list(tts.infer_stream(text))), wav)
    assert [w.text for w in words] == [w.text for _, ws in alone for w in ws]
    assert all(text[w.char_start : w.char_end] == w.text for w in words)
    assert all(a.end <= b.start for a, b in zip(words, words[1:]))
    spoken = [w for _, ws in tts.infer_stream_with_words(text, as_written=False, sentences=True) for w in ws]
    assert [w.text for w in spoken] == [
        w.text for part in parts for w in tts.infer_with_words(part, as_written=False)[1]
    ]
    for call in (tts.infer_stream, tts.infer_stream_with_words):
        with pytest.raises(TypeError, match="sentences"):
            call(text, sentences=1)


@needs_model
def test_sentences_have_the_30_second_limit_each(tts):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wav = np.concatenate(list(tts.infer_stream(LONG * 20, sentences=True)))
    assert len(wav) > 30 * tts.sample_rate
    chunks = []
    with pytest.raises(ValueError, match="too long"):
        for chunk in tts.infer_stream("Yes. " + LONG.replace(".", "") * 30, sentences=True):
            chunks.append(chunk)
    assert chunks  # the first sentence's


@needs_model
def test_a_sentence_that_reaches_the_limit_ends_the_stream(tts):
    text = LONG.replace(".", "") * 16 + "today. Apples cost $5."
    with pytest.warns(UserWarning, match="30 s limit"):
        words = [w for _, ws in tts.infer_stream_with_words(text, sentences=True) for w in ws]
        said = [w.text for _, ws in tts.infer_stream_with_words(text, as_written=False, sentences=True) for w in ws]
    assert [w.text for w in words] == text.split()
    assert [w.text for w in words if w.spoken] == said
    assert said and "Apples" not in said


@needs_model
def test_sentences_keep_a_closing_mark(japanese):
    text = "「はい。」と言った。"
    for as_written in (True, False):
        words = japanese.infer_with_words(text, language="ja", as_written=as_written)[1]
        pieces = japanese.infer_stream_with_words(
            text, language="ja", as_written=as_written, sentences=True
        )
        assert [w.text for _, ws in pieces for w in ws] == [w.text for w in words]


@needs_model
def test_prepare(tts):
    wav = tts.infer(TEXT)
    tts.prepare()
    assert np.array_equal(tts.infer(TEXT), wav)
    chunks = tts.infer_stream(TEXT * 5)
    next(chunks)
    start = time.perf_counter()
    tts.prepare()  # returns at once, also while a stream is open
    assert time.perf_counter() - start < 1
    chunks.close()
    closed = NeuTTSMini(MODEL, neural_engine="off")
    closed.close()
    with pytest.raises(ValueError, match="closed"):
        closed.prepare()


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


@needs_model
def test_very_long_text_refused_at_once(tts):
    for text, language in (("x" * 40_000, "en"), ("Hallo " * 2_000, "de")):
        for call in (tts.infer, lambda *a, **k: next(tts.infer_stream(*a, **k))):
            start = time.perf_counter()
            with pytest.raises(ValueError, match="too long"):
                call(text, language=language)
            assert time.perf_counter() - start < 1


CHINESE = [
    "博物馆早上九点开门。", "游客一般从一楼开始参观。", "讲解员会介绍这座建筑的历史。", "很多画作来自私人住宅。",
    "我最喜欢的房间里有一座大木钟。", "孩子们可以在花园门口画画。", "咖啡厅出售热汤、面包和新鲜果汁。",
    "冬天暖气会发出轻轻的响声。", "任何人都不能触摸那些旧地图。", "我们在傍晚下雨之前离开了。",
]


@needs_model
def test_long_chinese_spoken_in_halves(tts):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wav, words = tts.infer_with_words("".join(CHINESE), speaker="lin", language="zh")
    halves = [tts.infer("".join(half), speaker="lin", language="zh") for half in (CHINESE[:5], CHINESE[5:])]
    assert np.array_equal(wav, np.concatenate(halves))
    assert [w.start for w in words] == sorted(w.start for w in words)
    chunks = list(tts.infer_stream("".join(CHINESE), speaker="lin", language="zh"))
    assert np.array_equal(np.concatenate(chunks), wav)
    with pytest.warns(UserWarning, match="30 s limit"):
        assert len(tts.infer("".join(CHINESE + CHINESE[:5]), language="zh")) <= 30 * tts.sample_rate


@needs_model
def test_long_chinese_sentence_spoken_in_halves_at_commas(tts):
    clauses = [s.rstrip("。") for s in CHINESE]
    wav = tts.infer("，".join(clauses) + "。", speaker="lin", language="zh")
    second = tts.infer("，".join(clauses[5:]) + "。", speaker="lin", language="zh")
    assert len(wav) > len(second) and np.array_equal(wav[-len(second):], second)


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
    assert not np.array_equal(cloned, cloner.infer(TEXT, speaker="arthur"))
    cloner.add_voice("dave again", kept, transcript)
    assert np.array_equal(cloner.infer(TEXT, speaker="dave again"), cloned)


@needs_model
def test_very_long_transcript_refused_at_once(cloner):
    start = time.perf_counter()
    with pytest.raises(ValueError, match="the transcript is too long for the recording's length"):
        cloner.add_voice("long", recording("dave")[0], "x" * 40_000)
    assert time.perf_counter() - start < 1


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
        cloner.add_voice("arthur", wav, transcript)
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
    audio = cloner.infer("Hello there.", speaker="nora")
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
        args[-1]._obj.value = 0b11111111
        return status

    monkeypatch.setattr(cloner._lib, "neutts_voice_create_ex", every_warning)
    wav, transcript = recording("greta")
    with pytest.warns(UserWarning) as said:
        cloner.add_voice("greta", wav, transcript, language="de")
    assert len({str(w.message) for w in said}) == 8


@needs_model
def test_good_recordings_are_cloned_without_a_warning(cloner, recwarn):
    for name, language in (("emily", "en"), ("greta", "de"), ("mateo", "es")):
        wav, transcript = recording(name)
        cloner.add_voice(name, wav, transcript, language=language)
    assert not recwarn.list


@needs_model
def test_a_transcript_of_something_else_warns(cloner):
    wav, _ = recording("dave")
    with pytest.warns(UserWarning, match="doesn't seem to match the recording"):
        cloner.add_voice("other", wav, recording("jo")[1])


def poor(samples, rate, fault):
    """The recording with steady noise, a phone's bandwidth or a lot of echo."""
    rng = np.random.default_rng(0)
    if fault == "noise":
        return samples + 0.7 * samples.std() * rng.standard_normal(len(samples))
    if fault == "phone":
        spectrum = np.fft.rfft(samples)
        spectrum[int(3900 * len(samples) / rate) :] = 0
        return np.fft.irfft(spectrum, len(samples))
    tail = rng.standard_normal(2 * rate) * 10 ** (-3 * np.arange(2 * rate) / (2 * rate))
    n = len(samples) + len(tail)
    return np.fft.irfft(np.fft.rfft(samples, n) * np.fft.rfft(tail, n), n)[: len(samples)]


@needs_model
@pytest.mark.parametrize(
    "fault, message", [("noise", "noisy"), ("phone", "above 4 kHz"), ("echo", "a lot of echo")]
)
def test_a_poor_recording_is_cloned_with_a_warning(cloner, fault, message):
    wav, transcript = recording("emily")
    samples, rate = soundfile.read(wav, dtype="float32")
    audio = poor(samples, rate, fault)
    audio = (0.5 * audio / np.abs(audio).max()).astype(np.float32)
    with pytest.warns(UserWarning, match=message):
        cloner.add_voice("poor", (audio, rate), transcript)
    assert len(cloner.infer(TEXT, speaker="poor")) > 0


@needs_model
def test_noise_without_speech_is_refused(cloner):
    _, transcript = recording("dave")
    noise = 0.1 * np.random.default_rng(0).standard_normal(5 * 16000).astype(np.float32)
    with pytest.raises(ValueError, match="no speech"):
        cloner.add_voice("noise", (noise, 16000), transcript)


@needs_model
def test_a_saved_voice_with_another_transcript_warns(tts, tmp_path, recwarn):
    saved = tmp_path / "nora.mtv"
    saved.write_bytes((VOICES_DIR / "nora.mtv").read_bytes())
    transcript = neutts.neutts_mini._VOICES["nora"]["transcript"]
    tts.add_voice("same", saved, transcript)
    assert not recwarn.list
    with pytest.warns(UserWarning, match="doesn't match this voice file"):
        tts.add_voice("other", saved, " ".join(transcript.split()[:-2]))
    assert len(tts.infer(TEXT, speaker="other")) > 0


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
    good = bytearray((VOICES_DIR / "arthur.mtv").read_bytes())
    good[16:20] = struct.pack("<f", float("nan"))
    nan.write_bytes(good)
    for voice in (huge, nan):
        with pytest.raises((ValueError, RuntimeError), match="damaged"):
            tts.add_voice("bad", voice, "Testing.")


@needs_model
def test_remove_voice(tts, tmp_path):
    saved = tmp_path / "copy.mtv"
    saved.write_bytes((VOICES_DIR / "nora.mtv").read_bytes())
    transcript = neutts.neutts_mini._VOICES["nora"]["transcript"]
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
    for name in ("copy", "arthur"):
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
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert np.array_equal(recovered.infer(TEXT), takes[0])
    assert "Using seed" not in buf.getvalue()
