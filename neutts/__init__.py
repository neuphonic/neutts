import importlib
from typing import TYPE_CHECKING

from .neutts_mini import NeuTTSMini  # noqa

if TYPE_CHECKING:
    from .neutts import NeuTTS, BACKBONE_LANGUAGE_MAP  # noqa
    from .neutts_2e import NeuTTS2E  # noqa

__all__ = ["NeuTTS", "NeuTTS2E", "NeuTTSMini"]

# These run on PyTorch, which the "torch" extra installs: imported when first used.
_TORCH = {"NeuTTS": "neutts", "BACKBONE_LANGUAGE_MAP": "neutts", "NeuTTS2E": "neutts_2e"}


def __getattr__(name):
    if name not in _TORCH:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        return getattr(importlib.import_module(f".{_TORCH[name]}", __name__), name)
    except ModuleNotFoundError as error:
        raise ImportError(
            f"{name} needs packages that this install doesn't have ({error.name}). "
            'Install them with: pip install "neutts[torch]"'
        ) from error
