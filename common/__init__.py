"""Common utilities: audio IO (16 kHz mono float32 PCM16) + Vietnamese text normalization.

All file/dir names in this repo are 100% ASCII; Vietnamese diacritics live only
inside UTF-8 file contents. Every CLI script reconfigures stdout to UTF-8.
"""

from common import audio_io, vi_text  # noqa: F401

__all__ = ["audio_io", "vi_text"]
