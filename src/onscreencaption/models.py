"""The Gemma 4 checkpoints On Screen Caption knows how to fetch and switch between.

One registry, imported by the downloader, the CLI and the GUI, so a model name
means the same thing everywhere and adding one is a single-line change.

Two files make up a usable checkpoint: the weights, and the `mmproj` projector
that turns audio into the embeddings the model reads. Without the projector the
model loads and answers, but cannot hear.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import MODELS_DIR


@dataclass(frozen=True)
class Gemma4Model:
    name: str
    #: Where the GGUF conversion lives. The upstream weights are `source`.
    repo: str
    #: The model card the conversion was made from, for anyone who wants the
    #: original safetensors instead.
    source: str
    weights: str
    mmproj: str
    approx_mb: int
    #: Rough steady-state VRAM with the whole model offloaded.
    vram_mb: int
    note: str

    @property
    def weights_path(self) -> Path:
        return MODELS_DIR / self.weights

    @property
    def mmproj_path(self) -> Path:
        return MODELS_DIR / self.mmproj

    #: What to write into config.toml's gemma4.model_path / mmproj_path.
    @property
    def config_weights(self) -> str:
        return f"models/{self.weights}"

    @property
    def config_mmproj(self) -> str:
        return f"models/{self.mmproj}"

    def installed(self) -> bool:
        return all(self._complete(p) for p in (self.weights_path, self.mmproj_path))

    @staticmethod
    def _complete(path: Path) -> bool:
        """A GGUF that is present and not obviously a truncated download.

        The downloader writes to `<name>.part` and renames on success, so a
        stub should not survive - but a file copied in by hand, or left by an
        older version, still can. Anything under 64 MB is not a Gemma 4 file.
        """
        return path.is_file() and path.stat().st_size > 64 * 1024 * 1024

    def label(self) -> str:
        state = "installed" if self.installed() else f"~{self.approx_mb} MB download"
        return f"{self.name}  -  {self.note}  ({state})"


MODELS: tuple[Gemma4Model, ...] = (
    Gemma4Model(
        "E2B",
        "ggml-org/gemma-4-E2B-it-GGUF",
        "https://huggingface.co/google/gemma-4-E2B",
        "gemma-4-E2B-it-Q4_0.gguf",
        "mmproj-gemma-4-E2B-it-Q8_0.gguf",
        3400,
        4500,
        "lighter and faster, good on 6-8 GB cards",
    ),
    Gemma4Model(
        "E4B",
        "ggml-org/gemma-4-E4B-it-GGUF",
        "https://huggingface.co/google/gemma-4-E4B",
        "gemma-4-E4B-it-Q4_0.gguf",
        "mmproj-gemma-4-E4B-it-Q8_0.gguf",
        5200,
        6500,
        "more accurate, better with accents and proper nouns",
    ),
)

BY_NAME = {m.name: m for m in MODELS}
DEFAULT = "E4B"


def get(name: str) -> Gemma4Model:
    """Look a model up by name, case-insensitively ('e2b' == 'E2B')."""
    try:
        return BY_NAME[str(name).strip().upper()]
    except KeyError:
        raise KeyError(
            f"unknown model {name!r}; choose from {', '.join(BY_NAME)}"
        ) from None


def from_path(model_path: str | Path) -> Gemma4Model | None:
    """Reverse-lookup: which registry entry does this weights file point at?"""
    want = Path(model_path).name.lower()
    for m in MODELS:
        if m.weights.lower() == want:
            return m
    return None


def installed() -> list[Gemma4Model]:
    return [m for m in MODELS if m.installed()]
