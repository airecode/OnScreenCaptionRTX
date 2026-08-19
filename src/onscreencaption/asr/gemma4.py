"""Gemma 4 as the transcriber, through llama.cpp's OpenAI-compatible server.

google/gemma-4-E2B and google/gemma-4-E4B are natively any-to-any: the audio
encoder takes speech directly, so there is no separate ASR stage in front of
them. One model hears the audio, writes the transcript, and - when a target
language is set - translates it, with the whole utterance and its own
punctuation choices in context.

It is reached over HTTP rather than loaded in-process for two reasons. llama.cpp
is what runs the `mmproj` audio projector on CUDA, and keeping generation in its
own process means a slow one can never stall audio capture: the worst case is a
caption that arrives late, not a gap in what was heard.
"""

from __future__ import annotations

import base64
import io
import json
import subprocess
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

import numpy as np

from ..config import CudaConfig, Gemma4Config
from ..languages import name_for
from ..log import get
from .base import AsrBackend, Transcript

log = get("gemma4")

TRANSCRIBE_PROMPT = (
    "Transcribe the speech in this audio verbatim. "
    "Output only the transcript, with normal punctuation and capitalisation. "
    "Do not add commentary, speaker labels, timestamps, or quotation marks. "
    "If the audio contains no intelligible speech, output nothing at all."
)

#: Appended when gemma4.language is pinned. The model detects the language well
#: on its own, but short or noisy segments are where it drifts, and a caption
#: that flips script mid-sentence is worse than one that is slightly wrong.
LANGUAGE_HINT = " The speech is in {language}; transcribe it in that language."

TRANSLATE_PROMPT = (
    "This is the transcript of the attached audio:\n"
    "---\n{text}\n---\n"
    "Listen to the audio and translate what is said into {language}. "
    "Translate the meaning naturally rather than word by word. "
    "Output only the translation, with no commentary, no romanisation, no "
    "notes, and no quotation marks. "
    "If the audio contains no intelligible speech, output nothing at all."
)


def encode_wav(audio: np.ndarray, rate: int = 16000) -> bytes:
    """float32 mono in [-1, 1] -> 16-bit PCM WAV bytes."""
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def cuda_runtime_present(server_bin: str | Path) -> bool:
    """Is the llama.cpp build beside `server_bin` a CUDA one?

    The CPU and CUDA releases ship the same `llama-server.exe`; what differs is
    whether `ggml-cuda.dll` sits next to it. Asking the filesystem is how
    `cuda.device = "auto"` decides, and it is also what makes `--check` able to
    say "you have the wrong build" instead of "the GPU did not engage".
    """
    directory = Path(server_bin).parent
    if not directory.is_dir():
        return False
    return any(directory.glob("ggml-cuda*.dll"))


class Gemma4Backend(AsrBackend):
    name = "gemma4"
    supports_translation = True

    def __init__(self, cfg: Gemma4Config, cuda: CudaConfig | None = None):
        self.cfg = cfg
        self.cuda = cuda or CudaConfig()
        self.base_url = cfg.server_url.rstrip("/")
        self._proc: subprocess.Popen | None = None
        self._model_id = f"gemma-4-{cfg.model.lower()}"
        self._ngl = 0
        self._ensure_server()

    # -- server lifecycle --------------------------------------------------- #

    def _ensure_server(self) -> None:
        if self._health():
            log.info("using llama-server already running at %s", self.base_url)
            self._model_id = self._discover_model() or self._model_id
            return
        if not self.cfg.server_bin:
            raise RuntimeError(
                f"no llama-server at {self.base_url} and gemma4.server_bin is unset.\n"
                "Either start it yourself:\n"
                f"  llama-server -m {self.cfg.model_path} --mmproj {self.cfg.mmproj_path} "
                "-ngl 999 --host 127.0.0.1 --port 8080\n"
                "or run .\\setup.ps1, which installs the CUDA build and points "
                "gemma4.server_bin at it."
            )
        self._spawn_server()
        self._model_id = self._discover_model() or self._model_id

    def _gpu_layers(self) -> int:
        """How many layers to offload, resolved against the device setting."""
        device = self.cuda.device.strip().lower()
        if device == "cpu":
            return 0
        if device == "auto" and not cuda_runtime_present(self.cfg.server_bin):
            log.warning(
                "no CUDA build found next to %s - running on the CPU. Re-run "
                ".\\setup.ps1 to install the CUDA runtime.",
                self.cfg.server_bin,
            )
            return 0
        # llama.cpp has no "all" sentinel; a number past the layer count is the
        # idiom, and is what every offload-everything example uses.
        return 999 if self.cuda.gpu_layers < 0 else self.cuda.gpu_layers

    def _server_command(self) -> list[str]:
        binary = Path(self.cfg.server_bin)
        model = Path(self.cfg.model_path)
        mmproj = Path(self.cfg.mmproj_path)
        for label, p in (("server_bin", binary), ("model_path", model), ("mmproj_path", mmproj)):
            if not p.is_file():
                raise FileNotFoundError(f"gemma4.{label} does not exist: {p}")

        port = self.base_url.rsplit(":", 1)[-1]
        self._ngl = ngl = self._gpu_layers()
        cmd = [
            str(binary),
            "-m", str(model),
            "--mmproj", str(mmproj),
            "-c", str(self.cfg.n_ctx),
            "-ngl", str(ngl),
            "--host", "127.0.0.1",
            "--port", port,
        ]
        if ngl:
            cmd += ["--main-gpu", str(self.cuda.main_gpu)]
            # Only passed when it was actually chosen: "auto" is llama.cpp's own
            # default, and older builds take -fa as a bare switch that a value
            # would turn into a parse error.
            if self.cuda.flash_attn.strip().lower() in ("on", "off"):
                cmd += ["--flash-attn", self.cuda.flash_attn.strip().lower()]
        if self.cfg.n_threads:
            cmd += ["-t", str(self.cfg.n_threads)]
        if self.cfg.reasoning.strip():
            cmd += ["--reasoning", self.cfg.reasoning.strip()]
        cmd += list(self.cfg.extra_args)
        return cmd

    def _spawn_server(self) -> None:
        cmd = self._server_command()
        log.info("starting llama-server: %s", " ".join(cmd))
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        deadline = time.time() + self.cfg.startup_timeout_s
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited with code {self._proc.returncode} during startup. "
                    "Run it by hand to see why:\n  " + " ".join(cmd)
                )
            if self._health():
                log.info(
                    "llama-server ready (%s)",
                    f"GPU, {self._ngl} layers offloaded" if self._ngl else "CPU",
                )
                return
            time.sleep(1.0)
        self.close()
        raise TimeoutError(
            f"llama-server did not become ready within {self.cfg.startup_timeout_s:.0f}s"
        )

    def _health(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _discover_model(self) -> str | None:
        try:
            with urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=5.0) as resp:
                data = json.loads(resp.read())
            return data["data"][0]["id"]
        except Exception:
            return None

    # -- inference ---------------------------------------------------------- #

    def _transcribe_prompt(self) -> str:
        # A name, never a code: "the speech is in Japanese" steers the model,
        # "the speech is in ja" mostly does not.
        language = name_for(self.cfg.language)
        if not language:
            return TRANSCRIBE_PROMPT
        return TRANSCRIBE_PROMPT + LANGUAGE_HINT.format(language=language)

    def warmup(self) -> None:
        # 0.5 s of silence: loads the projector and pays the first-token cost
        # here rather than on the first thing anyone says.
        self._complete(self._transcribe_prompt(), np.zeros(8000, dtype=np.float32), max_tokens=8)
        log.info("warmup complete")

    def transcribe(self, audio: np.ndarray, *, partial: bool = False) -> Transcript:
        if partial and not self.cfg.partials:
            return Transcript("", source=self.name)
        t0 = time.perf_counter()
        text = self._complete(
            self._transcribe_prompt(),
            audio,
            max_tokens=self.cfg.partial_max_tokens if partial else None,
        )
        return Transcript(_clean(text), source=self.name, latency_s=time.perf_counter() - t0)

    def translate(self, audio: np.ndarray, text: str, language: str) -> Transcript:
        language = name_for(language)
        if not language or not text.strip():
            return Transcript("", source=self.name)
        t0 = time.perf_counter()
        prompt = TRANSLATE_PROMPT.format(text=text.strip(), language=language)
        out = _clean(self._complete(prompt, audio))
        # A "translation" identical to the source means the speech was already
        # in the target language; showing the same line twice is just noise.
        if out.strip().casefold() == text.strip().casefold():
            out = ""
        return Transcript(out, source=self.name, latency_s=time.perf_counter() - t0)

    def _complete(self, prompt: str, audio: np.ndarray, max_tokens: int | None = None) -> str:
        payload = {
            "model": self._model_id,
            "temperature": self.cfg.temperature,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": base64.b64encode(encode_wav(audio)).decode("ascii"),
                                "format": "wav",
                            },
                        },
                    ],
                }
            ],
        }
        if self.cfg.reasoning.strip().lower() == "off":
            # The server flag above only exists for a server we started. This
            # is the same instruction at the template level, so attaching to
            # someone else's llama-server does not silently reintroduce the
            # thinking that eats the whole token budget.
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.request_timeout_s) as resp:
                body = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            log.error("llama-server HTTP %s: %s", exc.code, detail)
            return ""
        except Exception as exc:
            log.error("llama-server request failed: %s", exc)
            return ""
        try:
            choice = body["choices"][0]
            content = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            log.error("unexpected response shape: %s", str(body)[:300])
            return ""

        # An empty answer with a full reasoning trace means the model spent the
        # whole budget thinking. Left unexplained this looks like "the model
        # heard nothing", which sends you looking at the audio - the wrong end
        # of the problem entirely.
        if not content.strip() and choice.get("message", {}).get("reasoning_content"):
            log.warning(
                "the model returned only reasoning (finish=%s): thinking is enabled on "
                "the server and consumed the token budget. Set gemma4.reasoning = \"off\" "
                "in config.toml, or start llama-server with --reasoning off.",
                choice.get("finish_reason", "?"),
            )
        return content

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def describe(self) -> str:
        where = "CUDA" if self._ngl else "CPU"
        target = name_for(self.cfg.target_language)
        extra = f" -> {target}" if target else ""
        return f"Gemma 4 {self.cfg.model} on {where}{extra}"


def _clean(text: str) -> str:
    """LLMs like to wrap answers in quotes or refuse politely. Strip both."""
    out = (text or "").strip()
    for fence in ("```", '"""'):
        if out.startswith(fence) and out.endswith(fence) and len(out) > 2 * len(fence):
            out = out[len(fence) : -len(fence)].strip()
    if len(out) >= 2 and out[0] in "\"'" and out[-1] == out[0]:
        out = out[1:-1].strip()
    low = out.lower()
    if not out or low.startswith(("i'm sorry", "i am sorry", "i cannot", "there is no speech")):
        return ""
    return out
