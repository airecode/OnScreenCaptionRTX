"""Configuration: dataclasses loaded from config.toml, overridable from the CLI."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

# Repo root = .../onscreencaption  (this file lives at <root>/src/onscreencaption/config.py)
ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
RUNTIME_DIR = ROOT / "runtime"
CACHE_DIR = ROOT / ".cache"

#: Where setup.ps1 unpacks the CUDA build of llama.cpp.
DEFAULT_SERVER_BIN = RUNTIME_DIR / "llama.cpp-cuda" / "llama-server.exe"


@dataclass
class AudioConfig:
    #: Substring of the render device (speaker) name to loop back from.
    #: Empty means "whatever Windows currently calls the default output".
    device: str = ""
    #: Hint only. WASAPI shared mode dictates the rate, so the real endpoint
    #: rate wins (some machines run at 192 kHz); this just sizes the poll
    #: interval until the true rate is known.
    capture_rate: int = 48000
    #: Frames per poll, used with the endpoint rate to pick a sleep interval.
    block_frames: int = 4800


@dataclass
class VadConfig:
    #: Analysis frame for the energy detector.
    frame_ms: int = 20
    #: Speech must exceed noise_floor * this to open a segment.
    open_ratio: float = 3.5
    #: ...and drop below noise_floor * this to start closing it.
    close_ratio: float = 1.8
    #: Absolute floor so pure digital silence never trips the detector.
    min_rms: float = 2.5e-3
    #: Consecutive speech frames needed to open.
    open_frames: int = 3
    #: Trailing silence that ends a segment.
    silence_ms: int = 420
    #: Audio kept from before the trigger so word onsets are not clipped.
    preroll_ms: int = 320
    #: Hard cap; longer speech is force-flushed and continues in a new segment.
    max_segment_s: float = 18.0
    #: Minimum length worth sending to ASR.
    min_segment_s: float = 0.35
    #: How often to re-transcribe the in-progress segment for live captions.
    partial_interval_s: float = 0.9


@dataclass
class CudaConfig:
    """How much of the model goes onto the GeForce card.

    Everything here ends up as llama-server flags; nothing is loaded in this
    process, which is why there is no CUDA package in the requirements.
    """

    #: "cuda" -> offload to the RTX, "cpu" -> stay on the CPU,
    #: "auto" -> CUDA when the runtime has a CUDA build, else CPU.
    device: str = "auto"
    #: Layers to offload. -1 means "all of them", which is what you want on any
    #: card that fits the model - a partial offload costs more in PCIe traffic
    #: than it saves in compute.
    gpu_layers: int = -1
    #: Which card, on a multi-GPU box. Index as `nvidia-smi -L` lists them.
    main_gpu: int = 0
    #: on | off | auto. Flash attention is a large win on Ampere and later;
    #: "auto" lets llama.cpp decide from the compute capability it finds.
    flash_attn: str = "auto"
    #: Keep the weights resident in VRAM between requests.
    keep_model_loaded: bool = True


@dataclass
class Gemma4Config:
    """Gemma 4, reached over llama.cpp's OpenAI-compatible HTTP server.

    The model is any-to-any: its audio encoder takes speech directly, so this
    is the whole recognition stack - there is no separate ASR model in front
    of it.
    """

    #: Registry name: "E2B" (lighter, faster) or "E4B" (more accurate).
    #: See models.py; changing this is what `--model` does.
    model: str = "E4B"
    #: llama.cpp server exposing the OpenAI-compatible API.
    server_url: str = "http://127.0.0.1:8080"
    #: Path to llama-server.exe. On Screen Caption starts it for you; point this
    #: somewhere else to use your own build, or blank it to attach to a server
    #: you started yourself.
    server_bin: str = str(DEFAULT_SERVER_BIN)
    #: Weights and audio/vision projector. Both are filled in from the registry
    #: entry for `model` unless you set them explicitly.
    model_path: str = ""
    #: Without the projector the model cannot hear.
    mmproj_path: str = ""
    n_ctx: int = 4096
    n_threads: int = 0  # 0 -> llama.cpp picks
    #: Gemma 4 is a thinking model, and captions do not want it thinking.
    #: llama.cpp routes the thoughts into `reasoning_content` and leaves
    #: `content` empty until they end, so a translation request spends the
    #: whole token budget reasoning and returns nothing at all. "off" is the
    #: only sensible setting here; blank it out to leave the server's default
    #: alone, e.g. for a build that predates the flag.
    reasoning: str = "off"
    #: Extra llama-server flags, appended verbatim.
    extra_args: list[str] = field(default_factory=list)
    startup_timeout_s: float = 180.0
    request_timeout_s: float = 120.0
    temperature: float = 0.0
    max_tokens: int = 256
    #: ISO 639-1 code or a language name for what is being SPOKEN, e.g. "ja".
    #: "" lets the model work it out per utterance, which it does well; pin it
    #: when you already know, to stop it drifting on short or noisy segments.
    language: str = ""
    #: TRANSLATION TARGET. Empty means transcript only. Set to a language name
    #: ("English", "Japanese", "Traditional Chinese") and each caption gets a
    #: translation on the line beneath it. The transcript stays verbatim.
    target_language: str = ""
    #: Translate the line still being spoken as well, not just finished ones,
    #: so the second row fills in as someone talks instead of only once they
    #: stop. It is a second pass per partial - measured at ~0.2s on an RTX
    #: 3090, which is well inside the partial cadence. Turn it off on a card
    #: that cannot absorb it; the translation then appears at end of utterance.
    translate_partials: bool = True
    #: Re-transcribe the in-progress utterance so a caption appears while
    #: someone is still talking. Worth having on a GeForce card; turn it off on
    #: a slower one and captions will simply appear a beat later, complete.
    partials: bool = True
    #: Token budget for those in-progress passes. They are replaced within a
    #: second, so there is no point letting one run long.
    partial_max_tokens: int = 96


@dataclass
class OverlayConfig:
    font_family: str = "Segoe UI Semibold"
    font_size: int = 28
    #: Lines of history kept on screen.
    max_lines: int = 3
    #: Fraction of screen width the caption band occupies.
    width_frac: float = 0.8
    #: Pixels between the caption band and the bottom of the screen.
    bottom_margin: int = 110
    #: "bottom" | "top"
    anchor: str = "bottom"
    text_color: str = "#FFFFFF"
    partial_color: str = "#B9C0C8"
    #: Translation line, drawn under its transcript. Tinted so the two are
    #: distinguishable at a glance.
    translation_color: str = "#8FD0FF"
    #: Translations render slightly smaller than the transcript above them.
    translation_scale: float = 0.85
    outline_color: str = "#000000"
    #: The text is legible over arbitrary video because of this outline, which
    #: is what lets the background stay transparent. Raise it on busy content.
    outline_width: int = 3
    #: Window opacity, 0.0-1.0.
    opacity: float = 1.0
    #: Drop a caption from the screen this long after its last update.
    linger_s: float = 8.0
    #: Off by default: the overlay background is fully transparent and only the
    #: glyphs and their outline are drawn. Turn on for a solid band behind the
    #: text. Tk cannot alpha-blend a canvas shape, so the band is opaque.
    background_band: bool = False
    band_color: str = "#000000"


@dataclass
class HotkeyConfig:
    toggle_listen: str = "ctrl+alt+c"
    toggle_visible: str = "ctrl+alt+h"
    quit: str = "ctrl+alt+q"
    #: Resize captions while they are on screen, so you can tune the size
    #: against the content you are actually watching. Set to "" to unbind.
    font_bigger: str = "ctrl+alt+="
    font_smaller: str = "ctrl+alt+-"


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    cuda: CudaConfig = field(default_factory=CudaConfig)
    gemma4: Gemma4Config = field(default_factory=Gemma4Config)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    hotkeys: HotkeyConfig = field(default_factory=HotkeyConfig)

    @staticmethod
    def load(path: str | Path | None = None) -> "Config":
        cfg = Config()
        p = Path(path) if path else ROOT / "config.toml"
        if p.is_file():
            with open(p, "rb") as fh:
                _merge(cfg, tomllib.load(fh))
        cfg._resolve_model()
        cfg._resolve_paths()
        return cfg

    def _resolve_model(self) -> None:
        """Fill model_path / mmproj_path in from the registry entry.

        Keeps `model = "E2B"` as the one thing to change when switching, while
        still letting anyone who wants a different quantisation write the two
        paths out by hand - whatever is set explicitly is left alone.
        """
        from .models import get as get_model

        try:
            spec = get_model(self.gemma4.model)
        except KeyError:
            return
        if not self.gemma4.model_path:
            self.gemma4.model_path = spec.config_weights
        if not self.gemma4.mmproj_path:
            self.gemma4.mmproj_path = spec.config_mmproj

    def _resolve_paths(self) -> None:
        """Make relative paths in config.toml mean 'relative to the repo',
        not 'relative to wherever you happened to run onscreencaption from'."""
        for obj, attr in (
            (self.gemma4, "model_path"),
            (self.gemma4, "mmproj_path"),
            (self.gemma4, "server_bin"),
        ):
            value = getattr(obj, attr)
            if value and not Path(value).is_absolute():
                setattr(obj, attr, str((ROOT / value).resolve()))

    def apply_overrides(self, overrides: dict[str, Any]) -> None:
        """Apply dotted-path overrides, e.g. {"overlay.font_size": 34}."""
        for dotted, value in overrides.items():
            if value is None:
                continue
            target: Any = self
            parts = dotted.split(".")
            for part in parts[:-1]:
                target = getattr(target, part)
            leaf = parts[-1]
            if not hasattr(target, leaf):
                raise KeyError(f"unknown config key: {dotted}")
            setattr(target, leaf, _coerce(getattr(target, leaf), value))
        if "gemma4.model" in overrides:
            # A new variant means new weights; drop whatever the old one
            # resolved to so the registry can fill them in again.
            self.gemma4.model_path = ""
            self.gemma4.mmproj_path = ""
            self._resolve_model()
        self._resolve_paths()


def _merge(obj: Any, data: dict[str, Any]) -> None:
    known = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in known:
            raise KeyError(f"unknown config key: {key}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(obj, key, _coerce(current, value))


def _coerce(current: Any, value: Any) -> Any:
    """Keep TOML/CLI values in the type the dataclass default advertises."""
    if isinstance(current, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(current, int) and not isinstance(current, bool):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if isinstance(current, list):
        return list(value)
    if isinstance(current, str):
        return str(value)
    return value
