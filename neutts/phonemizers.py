from typing import Union, List
from phonemizer.backend import EspeakBackend
import platform
import glob
import os


def _configure_espeak_library() -> bool:
    """Configure phonemizer to use the espeak-ng that neutts[torch] installs (espeakng-loader).

    Falls back to system/Homebrew espeak-ng if it is not installed.

    Returns True if espeakng-loader's version was loaded, False if a system fallback was used.
    """
    try:
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()
        return True
    except Exception:
        pass

    # Fallback: search common Homebrew/system paths on macOS
    if platform.system() == "Darwin":
        search_paths = [
            "/opt/homebrew/Cellar/espeak-ng/*/lib/libespeak-ng.*.dylib",
            "/usr/local/Cellar/espeak-ng/*/lib/libespeak-ng.*.dylib",
            "/opt/homebrew/Cellar/espeak/*/lib/libespeak.*.dylib",
            "/usr/local/Cellar/espeak/*/lib/libespeak.*.dylib",
        ]
        for pattern in search_paths:
            matches = glob.glob(pattern)
            if matches:
                try:
                    from phonemizer.backend.espeak.wrapper import EspeakWrapper
                    EspeakWrapper.set_library(matches[0])
                except Exception:
                    pass
                break

    return False


# Call before using phonemizer. Tracks whether we loaded espeakng-loader's espeak-ng.
_using_supported_espeak = _configure_espeak_library()


class BasePhonemizer:

    def __init__(self, language_code: str = None):
        self.code = language_code
        if not self.code:
            raise ValueError(
                "A language code must be provided either via argument or subclass default"
            )

        self.g2p = EspeakBackend(
            language=self.code,
            preserve_punctuation=True,
            with_stress=True,
            words_mismatch="ignore",
            language_switch="remove-flags",
        )

        self.espeak_version = self.g2p.version()  # returns (major, minor, patch)

        if not _using_supported_espeak:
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
