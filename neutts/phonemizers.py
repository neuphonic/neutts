from typing import Union, List
from phonemizer.backend import EspeakBackend
from phonemizer.backend.espeak.wrapper import EspeakWrapper
import platform
import glob
import os

SUPPORTED_ESPEAK = (1, 52, 0, 1)


def _supported_espeak():
    """Library and data folder of the espeak-ng that neutts[torch] installs (neutts-espeak-ng), or None."""
    try:
        import neutts_espeak_ng
    except ImportError:
        return None
    return neutts_espeak_ng.get_library_path(), neutts_espeak_ng.get_data_path()


def _homebrew_library():
    """First Homebrew espeak-ng (or espeak) library on macOS, or None."""
    if platform.system() != "Darwin":
        return None
    search_paths = [
        "/opt/homebrew/Cellar/espeak-ng/*/lib/libespeak-ng.*.dylib",
        "/usr/local/Cellar/espeak-ng/*/lib/libespeak-ng.*.dylib",
        "/opt/homebrew/Cellar/espeak/*/lib/libespeak.*.dylib",
        "/usr/local/Cellar/espeak/*/lib/libespeak.*.dylib",
    ]
    for pattern in search_paths:
        matches = glob.glob(pattern)
        if matches:
            return matches[0]
    return None


_SUPPORTED = _supported_espeak()
_using_supported_espeak = _SUPPORTED is not None


def _espeak_backend(code: str):
    """An EspeakBackend for `code` on the supported espeak-ng, and that espeak-ng's version."""
    # phonemizer reads the library and data folder from process-wide settings that other packages (kokoro-onnx,
    # misaki) also set, when a backend is built and in its version() class method; EspeakWrapper._ESPEAK_DATA_PATH,
    # where it exists, overrides ESPEAK_DATA_PATH. So neutts sets them only while it builds its own backend.
    lib, data = _SUPPORTED or (_homebrew_library(), None)
    saved_lib, saved_data = EspeakWrapper._ESPEAK_LIBRARY, os.environ.get("ESPEAK_DATA_PATH")
    has_data_attr = hasattr(EspeakWrapper, "_ESPEAK_DATA_PATH")
    saved_attr = getattr(EspeakWrapper, "_ESPEAK_DATA_PATH", None)
    try:
        if lib:
            EspeakWrapper.set_library(lib)
        if data:
            os.environ["ESPEAK_DATA_PATH"] = data
            if has_data_attr:
                EspeakWrapper._ESPEAK_DATA_PATH = data
        backend = EspeakBackend(
            language=code,
            preserve_punctuation=True,
            with_stress=True,
            words_mismatch="ignore",
            language_switch="remove-flags",
        )
        return backend, backend.version()
    finally:
        EspeakWrapper.set_library(saved_lib)
        if has_data_attr:
            EspeakWrapper._ESPEAK_DATA_PATH = saved_attr
        if saved_data is None:
            os.environ.pop("ESPEAK_DATA_PATH", None)
        else:
            os.environ["ESPEAK_DATA_PATH"] = saved_data


class BasePhonemizer:

    def __init__(self, language_code: str = None):
        self.code = language_code
        if not self.code:
            raise ValueError(
                "A language code must be provided either via argument or subclass default"
            )

        self.g2p, self.espeak_version = _espeak_backend(self.code)

        if not _using_supported_espeak or tuple(self.espeak_version) != SUPPORTED_ESPEAK:
            version_str = ".".join(str(v) for v in self.espeak_version)
            print(
                f"\nWARNING: You are using espeak-ng version {version_str}, which is not the "
                "supported version that neutts[torch] installs. This version is not supported and "
                "may not work as intended, particularly for non-English languages. "
                'To use the correct version, install it via pip: pip install "neutts[torch]"\n'
            )

    def preprocess(self, text: str) -> str:
        """Language-specific text preprocessing."""
        return text

    def clean(self, phonemes: str) -> str:
        """Language-specific phoneme cleanup."""
        return phonemes

    def phonemize(self, text: Union[str, List[str]]) -> Union[str, List[str]]:
        """Phonemize text (or list of texts), then clean the output."""
        single_input = False
        if isinstance(text, str):
            text = [text]
            single_input = True

        preprocessed_text = [self.preprocess(t) for t in text]
        phonemes_list = self.g2p.phonemize(preprocessed_text)
        cleaned_list = [self.clean(p) for p in phonemes_list]

        return cleaned_list[0] if single_input else cleaned_list


class FrenchPhonemizer(BasePhonemizer):

    def __init__(self, language_code: str = "fr-fr"):
        super().__init__(language_code)

    def clean(self, phonemes: str) -> str:
        # Remove dashes (common in french output - indicates syllable, but not needed)
        return phonemes.replace("-", "")


CUSTOM_PHONEMIZERS = {
    "fr-fr": FrenchPhonemizer,
}
