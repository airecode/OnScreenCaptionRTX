"""ASR backend registry.

There is one backend - Gemma 4 over llama.cpp - and this indirection stays
because the pipeline is written against `AsrBackend`, not against a particular
engine. Adding a second one is a case here and nothing else.
"""

from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..log import get
from .base import AsrBackend, Transcript

log = get("asr")


def build(cfg: Config) -> AsrBackend:
    from .gemma4 import Gemma4Backend

    missing = [
        f"gemma4.{name} ({path})"
        for name, path in (("model_path", cfg.gemma4.model_path),
                           ("mmproj_path", cfg.gemma4.mmproj_path))
        if not path or not Path(path).is_file()
    ]
    # Only a problem when we are the ones starting the server: someone running
    # their own llama-server has the weights wherever that process found them,
    # and no local copy has to exist at all.
    if missing and cfg.gemma4.server_bin:
        raise FileNotFoundError(
            "Gemma 4 is not downloaded yet - missing " + ", ".join(missing) + "\n"
            f"Fetch it with:  python tools\\fetch_models.py --model {cfg.gemma4.model}"
        )

    return Gemma4Backend(cfg.gemma4, cfg.cuda)


__all__ = ["AsrBackend", "Transcript", "build"]
