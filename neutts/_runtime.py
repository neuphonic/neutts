"""NeuTTS Mini 1's engine, libneutts (runtime/include/neutts.h), through ctypes."""

import ctypes as C
import functools
import platform
import site
import sys
from pathlib import Path

NEURAL_ENGINE = {"background": 0, "wait": 1, "off": 2}
COMPUTE = ("cpu", "cpu (neural engine loading)", "neural engine")


class Options(C.Structure):
    _fields_ = [
        ("n_threads", C.c_int),
        ("data_dir", C.c_char_p),
        ("neural_engine", C.c_int),
        ("telemetry", C.c_int),  # 0: the model isn't counted for the usage report (_telemetry.py)
        ("reserved", C.c_int * 4),
    ]


class StreamOptions(C.Structure):
    _fields_ = [("sentences", C.c_int), ("reserved", C.c_int * 7)]


AUDIO_CALLBACK = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_float), C.c_size_t, C.c_void_p)
WORD_CALLBACK = C.CFUNCTYPE(None, C.c_int, C.c_char_p, C.c_double, C.c_double, C.c_void_p)
SOURCES_CALLBACK = C.CFUNCTYPE(
    None, C.c_int, C.POINTER(C.c_size_t), C.POINTER(C.c_size_t), C.c_void_p
)

_PTR = C.c_void_p
_STR = C.c_char_p
_OUT = C.POINTER(C.c_void_p)
_FUNCTIONS = {
    "neutts_last_error": (_STR, []),
    "neutts_options_default": (Options, []),
    "neutts_model_open": (C.c_int, [_STR, _STR, C.POINTER(Options), _OUT]),
    "neutts_model_close": (None, [_PTR]),
    "neutts_model_compute": (C.c_int, [_PTR]),
    "neutts_model_prepare": (C.c_int, [_PTR]),
    "neutts_supports_language": (C.c_int, [_PTR, _STR]),
    "neutts_voice_open": (C.c_int, [_PTR, _STR, _STR, _STR, _OUT]),
    "neutts_voice_open_ex": (
        C.c_int,
        [_PTR, _STR, _STR, _STR, _OUT, C.POINTER(C.c_uint32)],
    ),
    "neutts_voice_create": (
        C.c_int,
        [_PTR, _STR, C.POINTER(C.c_float), C.c_size_t, C.c_int, _STR, _STR, _STR],
    ),
    "neutts_voice_create_ex": (
        C.c_int,
        [_PTR, _STR, C.POINTER(C.c_float), C.c_size_t, C.c_int, _STR, _STR, _STR]
        + [C.POINTER(C.c_uint32)],
    ),
    "neutts_voice_close": (None, [_PTR]),
    "neutts_synthesize": (C.c_int, [_PTR, _PTR, _STR, _STR, C.c_uint64, _OUT]),
    "neutts_synthesize_stream": (
        C.c_int,
        [_PTR, _PTR, _STR, _STR, C.c_uint64, AUDIO_CALLBACK, _PTR, _OUT],
    ),
    "neutts_synthesize_stream_words": (
        C.c_int,
        [_PTR, _PTR, _STR, _STR, C.c_uint64, AUDIO_CALLBACK, WORD_CALLBACK, _PTR, _OUT],
    ),
    "neutts_synthesize_stream_sources": (
        C.c_int,
        [_PTR, _PTR, _STR, _STR, C.c_uint64, AUDIO_CALLBACK, SOURCES_CALLBACK, WORD_CALLBACK]
        + [_PTR, _OUT],
    ),
    "neutts_stream_options_default": (StreamOptions, []),
    "neutts_synthesize_stream_ex": (
        C.c_int,
        [_PTR, _PTR, _STR, _STR, C.c_uint64, C.POINTER(StreamOptions)]
        + [AUDIO_CALLBACK, SOURCES_CALLBACK, WORD_CALLBACK, _PTR, _OUT],
    ),
    "neutts_audio_samples": (C.POINTER(C.c_float), [_PTR, C.POINTER(C.c_size_t)]),
    "neutts_audio_word_count": (C.c_int, [_PTR]),
    "neutts_audio_cut_short": (C.c_int, [_PTR]),
    "neutts_audio_word": (
        C.c_int,
        [_PTR, C.c_int, C.POINTER(_STR), C.POINTER(C.c_double), C.POINTER(C.c_double)],
    ),
    "neutts_audio_word_source": (
        C.c_int,
        [_PTR, _PTR, C.c_int, C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)],
    ),
    "neutts_audio_free": (None, [_PTR]),
    "neutts_string_free": (None, [_PTR]),
    "neutts_telemetry_enabled": (C.c_int, []),
    "neutts_telemetry_report": (C.c_int, [_OUT]),
    "neutts_telemetry_caller_sends": (None, []),
    "neutts_telemetry_url": (_STR, []),
    "neutts_telemetry_fields": (C.c_int, []),
}

# neutts_status, by number; RuntimeError for the rest
_ERRORS = {
    1: ValueError,  # invalid argument
    2: FileNotFoundError,
    5: ValueError,  # unsupported language
    6: MemoryError,
}

_CPUINFO = "/proc/cpuinfo"
_AT_HWCAP = 16
_HWCAP_ASIMDHP_ASIMDDP = 1 << 10 | 1 << 20


def _linux_cpu_flags():
    """The first processor's flags in /proc/cpuinfo, or None if they can't be read."""
    try:
        with open(_CPUINFO, encoding="ascii", errors="replace") as f:
            for line in f:
                if line.startswith("flags"):
                    return set(line.partition(":")[2].split())
    except OSError:
        pass
    return None


def _linux_hwcap():
    libc = C.CDLL(None)
    libc.getauxval.restype, libc.getauxval.argtypes = C.c_ulong, [C.c_ulong]
    return libc.getauxval(_AT_HWCAP)


def _cpu_problem():
    """Why this processor can't run the engine, if it can't: the same checks as neutts_model_open.
    They run before the library loads, because on x86-64 without AVX loading it already fails."""
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        if sys.platform == "win32":
            avx2 = C.windll.kernel32.IsProcessorFeaturePresent(40)  # PF_AVX2_INSTRUCTIONS_AVAILABLE
        elif sys.platform.startswith("linux"):
            flags = _linux_cpu_flags()
            avx2 = flags is None or {"avx2", "fma"} <= flags
        else:
            avx2 = True
        if not avx2:
            return "this processor has no AVX2, which the engine needs"
    elif sys.platform.startswith("linux") and machine in ("aarch64", "arm64"):
        if _linux_hwcap() & _HWCAP_ASIMDHP_ASIMDDP != _HWCAP_ASIMDHP_ASIMDDP:
            return "this processor has no Armv8.2 dot product and fp16, which this build needs"
    return None


@functools.lru_cache(maxsize=None)
def load():
    """The library, and the folder with its text front-end's data."""
    # The wheel installs on older Macs, for the other models.
    if sys.platform == "darwin" and int(platform.mac_ver()[0].split(".")[0]) < 13:
        raise ImportError(f"NeuTTS Mini 1 needs macOS 13 or newer, not {platform.mac_ver()[0]}")
    name = {"darwin": "libneutts.dylib", "win32": "neutts.dll"}.get(sys.platform, "libneutts.so")
    # A source checkout (or an editable install) has the built files in site-packages only.
    folders = [Path(__file__).resolve().parent]
    folders += [Path(p) / "neutts" for p in site.getsitepackages()]
    folder = next((f for f in folders if (f / name).is_file()), None)
    if folder is None:
        raise ImportError(
            f"NeuTTS Mini 1's engine is not in this install ({platform.system()} "
            f"{platform.machine()}). It comes with neutts for Macs with Apple silicon, Linux "
            "(x86-64 and ARM64) and 64-bit Windows"
        )
    problem = _cpu_problem()
    if problem:
        raise RuntimeError(problem)
    lib = C.CDLL(str(folder / name))
    for function, (result, arguments) in _FUNCTIONS.items():
        f = getattr(lib, function)
        f.restype, f.argtypes = result, arguments
    return lib, folder / "neutts-data"


def check(status):
    """Raise for a failed call, on the thread that made it: the message is per thread."""
    if status:
        message = load()[0].neutts_last_error().decode("utf-8", "replace")
        raise _ERRORS.get(status, RuntimeError)(message)


def c_text(text):
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    if "\0" in text:
        raise ValueError("text contains a NUL character")
    return text.encode("utf-8")
