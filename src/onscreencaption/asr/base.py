"""Backend contract shared by every ASR implementation."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Transcript:
    text: str
    #: Which engine produced it - shown in the status line.
    source: str = ""
    #: Wall-clock seconds spent inside the model.
    latency_s: float = 0.0
    #: Rendering of `text` in the target language, shown on its own line
    #: beneath it. Only filled when the backend was asked for both at once.
    translation: str = ""
    meta: dict = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.text.strip())


class AsrBackend(abc.ABC):
    """Stateless transcriber over a chunk of 16 kHz mono float32 audio."""

    name: str = "asr"
    #: When true the backend can produce a translation line for a segment,
    #: shown underneath its transcript.
    supports_translation: bool = False

    @abc.abstractmethod
    def transcribe(self, audio: np.ndarray, *, partial: bool = False) -> Transcript:
        """Return the text for `audio`.

        `partial` marks a mid-utterance call: backends may trade accuracy for
        latency, or decline the work entirely by returning an empty Transcript.
        """

    def translate(self, audio: np.ndarray, text: str, language: str) -> Transcript:
        """Translate a segment into `language`.

        Gets the audio as well as the transcript: hearing the speech resolves
        ambiguities that the text alone loses, such as tone and homophones.
        Default: not supported.
        """
        return Transcript("", source=self.name)

    def warmup(self) -> None:
        """Pay one-off load / allocation costs before the first caption."""

    def close(self) -> None:
        pass

    def describe(self) -> str:
        return self.name
