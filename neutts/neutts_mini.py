import ctypes as C
import importlib.machinery
import importlib.resources
import importlib.util
import json
import os
import queue
import random
import sys
import tempfile
import threading
import types
import warnings
from pathlib import Path
from typing import Generator, NamedTuple

import numpy as np

from . import _hub, _runtime, _telemetry

_VOICES_DIR = Path(__file__).parent / "voices"
_VOICES = json.loads((_VOICES_DIR / "voices.json").read_text(encoding="utf-8"))
_CUT_SHORT = (
    "the audio stopped at the 30 s limit before the end of the text: split the text into shorter calls"
)
# neutts_voice_create_ex's warnings (NEUTTS_VOICE_WARN_*), by bit
_VOICE_WARNINGS = (
    (1, "A recording under 3 seconds clones the voice less closely; 5 to 8 seconds works best."),
    (2, "A long recording slows every request; 5 to 8 seconds is enough."),
    (4, "There may be a sound just before the first word or after the last; trimming it can help."),
    (8, "Some of this voice's word timings may be off."),
    (
        16,
        "The transcript doesn't seem to match the recording, or the speech is unclear: check that it "
        "has every word they say, and only those.",
    ),
    (32, "The recording is noisy, and the voice will be too: record somewhere quieter."),
    (
        64,
        "The recording has no sound above 4 kHz, like a phone call, and the voice will sound the same: "
        "use a recording made at 16 kHz or more.",
    ),
    (128, "The recording has a lot of echo, and the voice will too: record closer to the microphone."),
)
_OTHER_TRANSCRIPT = (
    "The transcript doesn't match this voice file, so speech may come out wrong: use the transcript and "
    "language the voice was made with."
)


_WATERMARK_CONTEXT = 12_000  # samples of earlier stream audio each chunk is marked with
_WATERMARK_MIN = 4_800
_WATERMARK_FADE = 480
_PERTH_LOCK = threading.Lock()
_OTHER_READER = 5.0  # seconds


def _import_perth_watermarker():
    shim = None
    if importlib.util.find_spec("pkg_resources") is None:
        # resemble-perth 1.0.1 imports pkg_resources, which recent setuptools lacks
        shim = types.ModuleType("pkg_resources")
        shim.__spec__ = importlib.machinery.ModuleSpec("pkg_resources", None)
        shim.resource_filename = lambda package, resource: str(
            importlib.resources.files(package) / resource
        )
        sys.modules["pkg_resources"] = shim
    try:
        import perth

        if perth.PerthImplicitWatermarker is not None:
            return perth.PerthImplicitWatermarker
        # perth hides why its import of the watermarker failed: this import raises the reason
        from perth.perth_net.perth_net_implicit.perth_watermarker import PerthImplicitWatermarker

        return PerthImplicitWatermarker
    finally:
        if shim is not None and sys.modules.get("pkg_resources") is shim:
            del sys.modules["pkg_resources"]


def _load_watermarker(required):
    with _PERTH_LOCK:
        installed = False
        try:
            installed = importlib.util.find_spec("perth") is not None
            if not installed:
                raise ImportError("Perth is not installed")
            return _import_perth_watermarker()()
        except (ImportError, AttributeError, TypeError, ValueError) as error:
            if required:
                raise ImportError(
                    f'watermark=True needs Perth ({error}): pip install "neutts[watermark]"'
                ) from error
            if installed:
                warnings.warn(
                    f"Perth is installed but did not load ({error}): the audio is not watermarked",
                    stacklevel=3,
                )
            return None


class Word(NamedTuple):
    text: str
    start: float  # seconds
    end: float


class NeuTTSMini:
    """NeuTTS Mini 1: the small streaming model, on its own CPU runtime.

    Args:
        backbone_repo (str): Hugging Face repo, or a local folder, with the model's two files (the
            audio decoder is one of them). A repo is downloaded once, with your Hugging Face token;
            without one, you are asked for it at a terminal.
        language (str): Language of the text, e.g. "en". "en-GB" reads numbers, dates and times the
            British way, "en" the American way. "ja" needs a dictionary (107 MB): from a repo it
            is downloaded the first time you use "ja"; a local folder needs it in its folder
            `japanese`.
        seed (int | None): Pins every call. None: each call draws a fresh seed and prints it.
        n_threads (int): CPU threads. 0 picks a good number for this machine.
        neural_engine (str): On an M2 or newer with macOS 14, the model's Core ML versions, which
            come with the download or are in the local folder: "background" loads them while the CPU
            speaks, "wait" loads them now, "off" neither downloads nor loads them.
        watermark (bool | None): Marks the audio with Resemble AI's Perth watermark, which
            `pip install "neutts[watermark]"` installs. False: off. True: Perth is required. None:
            when Perth is installed. Any other value raises TypeError.
        telemetry (bool | None): The usage report (runtime/README.md, "Telemetry"): counts
            only, never the text or the audio. True: on. False: off. None: the build's default
            (on). NEUTTS_TELEMETRY=0 or DO_NOT_TRACK=1 turns it off for every model.
        revision (str | None): The branch, tag or commit of the Hugging Face repo to download, such
            as "main" for the newest files. None: the one this version of the package was released
            with.

    Calls from several threads take turns. One call speaks at most 30 seconds: longer text is
    refused, or its audio stops at the limit with a warning. Don't use a model in a process forked
    after it was opened: open it in that process.
    """

    BACKBONE_FILE = "neutts-backbone-q8_0.gguf"
    DECODER_FILE = "neutts-decoder-q8_0.gguf"
    ENCODER_FILE = "neutts-voice-encoder-q8_0.gguf"  # only add_voice needs it
    SPEAKERS = tuple(_VOICES)

    def __init__(
        self,
        backbone_repo: str = "neuphonic/neutts-mini-1",
        language: str = "en",
        seed: int | None = None,
        n_threads: int = 0,
        neural_engine: str = "background",
        watermark: bool | None = False,
        telemetry: bool | None = None,
        revision: str | None = None,
    ):
        self.sample_rate = 24_000
        self._model = C.c_void_p()
        self._open_voices = {}
        self._added = {}  # name -> language, the voices of add_voice
        self._lock = threading.Lock()
        self._stream = None  # the running stream
        self._seed = _check_seed(seed)

        if neural_engine not in _runtime.NEURAL_ENGINE:
            raise ValueError(f"neural_engine must be one of {list(_runtime.NEURAL_ENGINE)}")
        if watermark is not None and not isinstance(watermark, bool):
            raise TypeError(f"watermark must be None, True or False, not {watermark!r}")
        self._lib, data_dir = _runtime.load()
        self._repo = str(backbone_repo)
        self._revision = revision
        backbone, decoder = self._find_model(str(backbone_repo), neural_engine != "off")
        self._folder = Path(backbone).parent

        options = self._lib.neutts_options_default()
        options.n_threads = n_threads
        options.data_dir = os.fsencode(data_dir)
        options.neural_engine = _runtime.NEURAL_ENGINE[neural_engine]
        if telemetry is not None:
            options.telemetry = int(telemetry)
        options.telemetry = 1 if options.telemetry and _telemetry.start(self._lib) else 0
        print(f"Loading NeuTTS Mini 1 from: {backbone_repo} ...")
        try:
            _runtime.check(
                self._lib.neutts_model_open(
                    os.fsencode(backbone),
                    os.fsencode(decoder),
                    C.byref(options),
                    C.byref(self._model),
                )
            )
        finally:
            if options.telemetry:
                _telemetry.opened()
        self.language = self._check_language(language)
        self._watermarker = None if watermark is False else _load_watermarker(watermark is True)

    @property
    def watermarked(self) -> bool:
        """Whether this model's audio carries the Perth watermark."""
        return self._watermarker is not None

    def infer(
        self, text: str, speaker: str | None = None, language: str | None = None
    ) -> np.ndarray:
        """
        Perform inference to generate speech from text.

        Args:
            text (str): Input text to be converted to speech.
            speaker (str | None): One of SPEAKERS, or a name given to add_voice. None: the first
                of SPEAKERS that speaks the language.
            language (str | None): Language of the text, when it isn't the model's.
        Returns:
            np.ndarray: Generated speech waveform.
        """
        return self._infer(text, speaker, language, with_words=False)[0]

    def infer_with_words(
        self, text: str, speaker: str | None = None, language: str | None = None
    ) -> tuple[np.ndarray, list[Word]]:
        """
        The same as infer, and when each word is spoken: (waveform, [Word(text, start, end)]).
        Each word comes back in the form the model reads: numbers written out, Chinese as pinyin
        with tone numbers (such as wo3), Japanese as kana.
        """
        return self._infer(text, speaker, language, with_words=True)

    def infer_stream(
        self, text: str, speaker: str | None = None, language: str | None = None
    ) -> Generator[np.ndarray, None, None]:
        """
        Perform streaming inference: the same arguments as infer, yielding audio as it is made.
        Stopping early (a break, or close()) stops the generation. The audio starts at the first
        word.
        """
        return self._chunks(*self._request(text, speaker, language))

    def infer_stream_with_words(
        self, text: str, speaker: str | None = None, language: str | None = None
    ) -> Generator[tuple[np.ndarray, list[Word]], None, None]:
        """
        The same as infer_stream, and when each word is spoken: yields (chunk, words), the words
        whose times became known since the chunk before. With the same seed, the chunks are
        infer_stream's and the words together are infer_with_words's.
        Each word comes back in the form the model reads: numbers written out, Chinese as pinyin
        with tone numbers (such as wo3), Japanese as kana.
        """
        return self._chunks(*self._request(text, speaker, language), with_words=True)

    def add_voice(
        self,
        name: str,
        audio: str | os.PathLike | tuple[np.ndarray, int],
        transcript: str,
        language: str | None = None,
        save_as: str | os.PathLike | None = None,
    ) -> None:
        """
        Clone a voice: after this, speaker=name speaks in it.

        The first recording downloads the voice encoder, a file of about 50 MB. Only clone a voice
        you have the right to use.

        Args:
            name (str): What to call the voice.
            audio: A recording of one person with little noise, best 5 to 8 seconds of speech (at
                most 20): an audio file, or (samples, sample_rate). Or a voice file that save_as
                wrote.
            transcript (str): Exactly the words they say in the recording.
            language (str | None): Language of the recording, when it isn't the model's. The voice
                sounds best in that language, but can speak the others too.
            save_as (str | None): Also keep the voice in this file (.mtv), to add it again without
                the recording. Keep its transcript and language with it.

        NeuTTS trims the recording and evens out its level. Cut any pause of several seconds first.
        If the recording could make a better voice, a warning says why.
        """
        if not isinstance(name, str):
            raise TypeError(f"name must be a str, not {type(name).__name__}")
        if not name:
            raise ValueError("name is empty")
        if name in _VOICES:
            raise ValueError(f"'{name}' is one of the built-in speakers: choose another name")
        if save_as is not None and not str(save_as).lower().endswith(".mtv"):
            raise ValueError("save_as must name a .mtv file, which add_voice can open again")
        if save_as is not None:
            folder = os.path.dirname(os.path.abspath(save_as))
            if not os.path.isdir(folder):
                raise FileNotFoundError(f"save_as: there is no folder {folder}")
        text = _runtime.c_text(transcript)
        language = self.language if language is None else self._check_language(language)
        if isinstance(audio, (str, os.PathLike)) and str(audio).lower().endswith(".mtv"):
            if save_as is not None:
                raise ValueError("save_as is for a recording: this voice is in a file already")
            if self._open_added(name, audio, text, language):
                warnings.warn(_OTHER_TRANSCRIPT, stacklevel=2)
            return
        samples, sample_rate = _mono(audio)
        encoder = self._find_encoder()
        found = C.c_uint32()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "voice.mtv") if save_as is None else save_as
            with _Turn(self):
                status = self._lib.neutts_voice_create_ex(
                    self._model,
                    os.fsencode(encoder),
                    samples.ctypes.data_as(C.POINTER(C.c_float)),
                    len(samples),
                    sample_rate,
                    text,
                    language.encode(),
                    os.fsencode(path),
                    C.byref(found),
                )
                try:
                    _runtime.check(status)
                except ValueError as error:
                    hinted = _hinted(error, text, language.encode())
                    if hinted is error:
                        raise
                    raise hinted from None
            self._open_added(name, path, text, language)
        for bit, message in _VOICE_WARNINGS:
            if found.value & bit:
                warnings.warn(message, stacklevel=2)

    def remove_voice(self, name: str) -> None:
        """Forget a voice that add_voice added, and free its memory."""
        with _Turn(self):  # a call takes its voice in its own turn, so none holds this one now
            if name not in self._added:
                raise ValueError(f"'{name}' isn't a voice that add_voice added")
            del self._added[name]
            self._lib.neutts_voice_close(self._open_voices.pop(name))

    def warmup(self) -> None:
        self.infer("Warming up.", language="en")

    @property
    def compute(self) -> str:
        """What the next call runs on: "cpu", "cpu (neural engine loading)" or "neural engine"."""
        if not self._model:
            raise ValueError("the model is closed")
        return _runtime.COMPUTE[self._lib.neutts_model_compute(self._model)]

    def close(self) -> None:
        """Free the model. Stops a stream that is still running."""
        stream = self._stream
        if stream is not None:
            stream.stop.set()
        with self._lock:
            for voice in self._open_voices.values():
                self._lib.neutts_voice_close(voice)
            self._open_voices.clear()
            if self._model:
                self._lib.neutts_model_close(self._model)
                self._model = C.c_void_p()
                _telemetry.keep()

    def __del__(self):
        if getattr(self, "_model", None):
            self.close()

    def _watermark(self, wav):
        if self._watermarker is None or len(wav) == 0:
            return wav
        # Perth's window is 2048 samples at 32 kHz: shorter audio is padded with silence
        padded = np.pad(wav, (0, max(_WATERMARK_MIN - len(wav), 0)))
        marked = self._watermarker.apply_watermark(padded, sample_rate=self.sample_rate)
        # Perth's output can be up to one hop short: the tail it drops stays unmarked
        out = wav.copy()
        out[: len(marked)] = marked[: len(wav)]
        return out

    def _find_model(self, repo, neural_engine):
        names = (self.BACKBONE_FILE, self.DECODER_FILE)
        folder = repo
        if not os.path.isdir(repo):
            core_ml = neural_engine and _hub.core_ml_runs_here()
            folder = _hub.download(repo, names, core_ml, self._revision)
        paths = [os.path.join(folder, name) for name in names]
        missing = [p for p in paths if not os.path.isfile(p)]
        if missing:
            raise FileNotFoundError(f"missing model files: {', '.join(missing)}")
        return paths

    def _find_encoder(self):
        folder = self._repo
        if not os.path.isdir(folder):
            folder = _hub.download(folder, (self.ENCODER_FILE,), False, self._revision)
        path = os.path.join(folder, self.ENCODER_FILE)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"cloning a voice needs {self.ENCODER_FILE}: not in {self._repo}"
            )
        return path

    def _open_added(self, name, path, transcript, language):
        """Open the voice file as name. True: the transcript isn't the one it was made with."""
        voice, found = C.c_void_p(), C.c_uint32()
        with _Turn(self):
            _runtime.check(
                self._lib.neutts_voice_open_ex(
                    self._model,
                    os.fsencode(path),
                    transcript,
                    language.encode(),
                    C.byref(voice),
                    C.byref(found),
                )
            )
            if name in self._open_voices:  # no call holds it: calls take their voice in their turn
                self._lib.neutts_voice_close(self._open_voices[name])
            self._open_voices[name] = voice
            self._added[name] = language
        return found.value != 0

    def _call_seed(self):
        if self._seed is not None:
            return self._seed
        seed = random.randint(0, 2**32)
        print(f"Using seed {seed}")
        return seed

    def _find_japanese(self):
        """The dictionary Japanese needs: the folder `japanese` beside the model files."""
        dictionary = self._folder / "japanese" / "sys.dic"
        if not dictionary.is_file() and not os.path.isdir(self._repo):
            # The same version as the model in use, so it lands beside it.
            _hub.download(self._repo, ("japanese/*",), False, revision=self._folder.name)
        if not dictionary.is_file():
            raise FileNotFoundError(
                f"Japanese needs its dictionary in {dictionary.parent}: download the files of the "
                "folder `japanese` of huggingface.co/neuphonic/neutts-mini-1 there"
            )

    def _check_language(self, language):
        code = _runtime.c_text(language)
        if _base(language) == "ja":
            self._find_japanese()
        with _Turn(self):
            if self._lib.neutts_supports_language(self._model, code):
                return language
        raise ValueError(f"Unsupported language '{language}'.")

    def _speaker(self, speaker, language):
        if speaker is None:
            base = _base(language)
            speaker = next((n for n, v in _VOICES.items() if v["language"] == base), "amelia")
        if speaker not in _VOICES and speaker not in self._added:
            known = [*self.SPEAKERS, *self._added]
            raise ValueError(f"Unknown speaker '{speaker}'. Available speakers: {known}")
        if speaker in _VOICES and _VOICES[speaker]["language"] == "ja":
            self._find_japanese()  # its transcript is read with the dictionary
        return speaker

    def _open(self, speaker):
        """The speaker's voice, for the call that holds the turn: only a call's own turn holds a
        voice, so remove_voice and add_voice can close the one they replace at once."""
        if speaker not in self._open_voices:
            if speaker not in _VOICES:  # removed since the call was made
                raise ValueError(f"Unknown speaker '{speaker}'")
            info, voice = _VOICES[speaker], C.c_void_p()
            _runtime.check(
                self._lib.neutts_voice_open(
                    self._model,
                    os.fsencode(_VOICES_DIR / f"{speaker}.mtv"),
                    info["transcript"].encode("utf-8"),
                    info["language"].encode(),
                    C.byref(voice),
                )
            )
            self._open_voices[speaker] = voice
        return self._open_voices[speaker]

    def _request(self, text, speaker, language):
        text = _runtime.c_text(text)
        language = self.language if language is None else self._check_language(language)
        return self._speaker(speaker, language), text, language.encode(), self._call_seed()

    def _infer(self, text, speaker, language, with_words):
        speaker, *request = self._request(text, speaker, language)
        lib, audio = self._lib, C.c_void_p()
        with _Turn(self):
            voice = self._open(speaker)
            try:
                _runtime.check(lib.neutts_synthesize(self._model, voice, *request, C.byref(audio)))
            except ValueError as error:
                hinted = _hinted(error, *request[:2])
                if hinted is error:
                    raise
                raise hinted from None
        try:
            if lib.neutts_audio_cut_short(audio):
                warnings.warn(_CUT_SHORT, stacklevel=3)
            n = C.c_size_t()
            samples = lib.neutts_audio_samples(audio, C.byref(n))
            wav = self._watermark(_copy(samples, n.value))
            return wav, self._words(audio) if with_words else None
        finally:
            lib.neutts_audio_free(audio)
            _telemetry.called()

    def _words(self, audio):
        words = []
        for i in range(self._lib.neutts_audio_word_count(audio)):
            text, start, end = C.c_char_p(), C.c_double(), C.c_double()
            _runtime.check(
                self._lib.neutts_audio_word(audio, i, C.byref(text), C.byref(start), C.byref(end))
            )
            words.append(Word(text.value.decode("utf-8"), max(0.0, start.value), end.value))
        return words

    def _chunks(self, speaker, *request, with_words=False):
        turn, stream = _Turn(self), _Stream(with_words)
        turn.__enter__()  # the stream's thread gives the turn back
        try:
            request = (self._open(speaker), *request)
            self._stream = stream
            thread = threading.Thread(target=stream.run, args=(self, request), name="neutts-mini")
            thread.start()
        except BaseException:
            self._stream = None
            turn.__exit__()
            raise
        try:
            context = np.zeros(0, dtype=np.float32)
            words = []
            while (chunk := stream.chunks.get()) is not None:
                if isinstance(chunk, Word):
                    words.append(chunk)
                    continue
                if self._watermarker is None:
                    yield (chunk, _take(words)) if with_words else chunk
                    stream.reader = threading.get_ident()
                    continue
                # Each chunk is marked with the audio before it, and the mark fades to nothing at
                # the joins, where the chunks' marks would not meet
                marked = self._watermark(np.concatenate([context, chunk]))[len(context) :]
                marked = chunk + (marked - chunk) * _join_fade(len(chunk), fade_in=len(context) > 0)
                yield (marked, _take(words)) if with_words else marked
                stream.reader = threading.get_ident()
                context = np.concatenate([context, chunk])[-_WATERMARK_CONTEXT:]
            if words:
                yield np.zeros(0, dtype=np.float32), words
                stream.reader = threading.get_ident()
        finally:
            stream.stop.set()
            thread.join()
        if stream.error is not None:
            hinted = _hinted(stream.error, *request[1:3])
            if hinted is stream.error:
                raise stream.error
            raise hinted.with_traceback(stream.error.__traceback__) from None
        if stream.cut_short:
            warnings.warn(_CUT_SHORT, stacklevel=2)


class _Turn:
    """The model for one call. The thread that opened and last read a stream that is still open gets
    an error instead of waiting forever, unless another thread reads that stream within
    _OTHER_READER."""

    def __init__(self, tts):
        self._tts = tts

    def __enter__(self):
        tts = self._tts
        if not tts._lock.acquire(blocking=False):
            stream = tts._stream
            me = threading.get_ident()
            if stream is not None and stream.opened_by == stream.reader == me:
                if not tts._lock.acquire(timeout=_OTHER_READER):
                    if tts._stream is stream and stream.opened_by == stream.reader == me:
                        raise RuntimeError(
                            "a stream is still open: read it to its end, or close it, first"
                        )
                    tts._lock.acquire()
            else:
                tts._lock.acquire()
        if not tts._model:
            tts._lock.release()
            raise ValueError("the model is closed")

    def __exit__(self, *_):
        self._tts._lock.release()


class _Stream:
    """Audio on its way from the engine's thread to the caller. Unread audio pauses the engine."""

    def __init__(self, with_words=False):
        self.with_words = with_words
        self.chunks = queue.Queue(maxsize=32)
        self.stop = threading.Event()
        self.opened_by = self.reader = threading.get_ident()  # reader: the thread that last read it
        self.error = None
        self.cut_short = False

    def put(self, item):
        while not self.stop.is_set() and threading.main_thread().is_alive():
            try:
                self.chunks.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def end(self):
        """The end marker, always delivered, or the reader would wait forever. Once the stream is
        stopped (a break, or close()), unread audio makes room for it."""
        while True:
            try:
                self.chunks.put(None, timeout=0.1)
                return
            except queue.Full:
                if self.stop.is_set() or not threading.main_thread().is_alive():
                    try:
                        self.chunks.get_nowait()
                    except queue.Empty:
                        pass

    def run(self, tts, request):
        def on_audio(samples, n, _):
            try:
                return int(self.put(_copy(samples, n)))
            except BaseException as e:
                self.error = e
                return 0

        def on_word(index, text, start, end, _):
            try:
                self.put(Word(text.decode("utf-8"), max(0.0, start), end))
            except BaseException as e:
                self.error = e
                self.stop.set()

        lib, audio = tts._lib, C.c_void_p()
        try:
            if self.with_words:
                status = lib.neutts_synthesize_stream_words(
                    tts._model,
                    *request,
                    _runtime.AUDIO_CALLBACK(on_audio),
                    _runtime.WORD_CALLBACK(on_word),
                    None,
                    C.byref(audio),
                )
            else:
                status = lib.neutts_synthesize_stream(
                    tts._model, *request, _runtime.AUDIO_CALLBACK(on_audio), None, C.byref(audio)
                )
            _runtime.check(status)
            self.cut_short = bool(lib.neutts_audio_cut_short(audio))
        except Exception as e:
            self.error = self.error or e
        finally:
            lib.neutts_audio_free(audio)
            tts._stream = None
            tts._lock.release()
            self.end()
            _telemetry.called()


def _mono(audio):
    """A recording's samples, its channels averaged, and its sample rate."""
    if isinstance(audio, (str, os.PathLike)):
        import soundfile

        if not os.path.exists(audio):
            raise FileNotFoundError(f"no recording at {os.fspath(audio)}")
        samples, sample_rate = soundfile.read(audio, dtype="float32", always_2d=True)
    else:
        if not isinstance(audio, (tuple, list)) or len(audio) != 2:
            raise TypeError("audio must be a file, or (samples, sample_rate)")
        samples, sample_rate = audio
        samples = np.asarray(samples)
        if not np.issubdtype(samples.dtype, np.floating):
            raise ValueError("samples must be floats between -1 and 1")
        if samples.ndim not in (1, 2) or samples.size == 0:
            raise ValueError(f"samples must be 1-D or 2-D, and not empty: not {samples.shape}")
        samples = samples.reshape(len(samples), -1) if samples.ndim != 2 else samples
        if samples.shape[0] < samples.shape[1]:  # (channels, samples)
            samples = samples.T
    return np.ascontiguousarray(samples.mean(axis=1), dtype=np.float32), int(sample_rate)


_SCRIPTS = {
    "ja": ("Japanese", ((0x3040, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F))),  # kana
    "ko": ("Korean", ((0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F))),  # hangul
    "zh": ("Chinese", ((0x4E00, 0x9FFF), (0x3400, 0x4DBF))),  # han, also in Japanese
}


def _script(c):
    return next((k for k, (_, r) in _SCRIPTS.items() if any(a <= ord(c) <= b for a, b in r)), None)


def _hinted(error, text, language):
    """error, naming the language to pass when the text is mostly Japanese, Korean or Chinese."""
    if not isinstance(error, ValueError) or _base(language.decode()) in _SCRIPTS:
        return error
    letters = [c for c in text.decode("utf-8") if c.isalpha()]
    found = {_script(c) for c in letters} - {None}
    if not found or 2 * sum(_script(c) is not None for c in letters) < len(letters):
        return error
    code = next(k for k in _SCRIPTS if k in found)
    hint = f'it looks {_SCRIPTS[code][0]}, but the language is "{language.decode()}"'
    return type(error)(f'{error} ({hint}: pass language="{code}")')


def _check_seed(seed):
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int or None, not {type(seed).__name__}")
    if not 0 <= int(seed) < 2**64:
        raise ValueError(f"seed must be from 0 to 2**64 - 1, not {seed}")
    return int(seed)


def _base(language):
    return language.replace("_", "-").split("-")[0].lower()


def _join_fade(n, fade_in):
    fade = np.sin(np.linspace(0, np.pi / 2, min(_WATERMARK_FADE, n // 2) or 1)) ** 2
    weights = np.ones(n, dtype=np.float32)
    if fade_in:
        weights[: len(fade)] *= fade
    weights[n - len(fade) :] *= fade[::-1]
    return weights


def _take(items):
    taken = items[:]
    items.clear()
    return taken


def _copy(samples, n):
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    return np.ctypeslib.as_array(samples, (n,)).copy()
