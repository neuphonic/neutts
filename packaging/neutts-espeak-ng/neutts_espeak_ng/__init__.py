"""eSpeak NG 1.52.0.1 (commit 69bfd1ef), the build neutts 1.2.0-1.4.1 bundled, as a shared library with its data."""

import sys
from pathlib import Path

__version__ = "1.52.0.1"
ESPEAK_NG_COMMIT = "69bfd1efde0236654ccc117a28d04aef27673a30"

_HERE = Path(__file__).resolve().parent
_LIBRARY = {"win32": "espeak-ng.dll", "darwin": "libespeak-ng.1.dylib"}.get(sys.platform, "libespeak-ng.so.1")


def get_library_path() -> str:
    """Path of the eSpeak NG shared library."""
    return str(_HERE / _LIBRARY)


def get_data_path() -> str:
    """Path of the espeak-ng-data folder that goes with the library."""
    return str(_HERE / "espeak-ng-data")
