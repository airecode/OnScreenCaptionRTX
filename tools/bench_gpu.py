"""Measure what the GeForce card is actually buying you.

Runs the same audio through Gemma 4 and prints how long each pass took against
how long the audio was. The number that matters is RTF - compute seconds per
audio second. Anything under 1.0 keeps up with live speech; the gap between
that and 1.0 is your headroom for translation.

    python tools/bench_gpu.py                    # 3 clips of synthetic audio
    python tools/bench_gpu.py --wav clip.wav     # your own 16 kHz mono clip
    python tools/bench_gpu.py --cpu              # same run, CPU only, to compare
    python tools/bench_gpu.py --translate-to English

The server is started the same way the app starts it, so this measures the
configuration you are actually running, not an idealised one.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onscreencaption.asr import build  # noqa: E402
from onscreencaption.config import Config  # noqa: E402
from onscreencaption.log import setup  # noqa: E402


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        if wf.getframerate() != 16000 or wf.getnchannels() != 1:
            raise SystemExit(f"{path} must be 16 kHz mono; got "
                             f"{wf.getframerate()} Hz / {wf.getnchannels()} ch")
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def synthetic(seconds: float) -> np.ndarray:
    """Formant-ish noise. Meaningless as speech, representative as workload.

    The model will transcribe nothing from it, which is fine: the audio encoder
    and the prompt still run in full, and that is what is being timed.
    """
    rng = np.random.default_rng(0)
    t = np.arange(int(16000 * seconds)) / 16000.0
    sig = sum(np.sin(2 * np.pi * f * t) * a for f, a in ((120, 0.4), (440, 0.25), (1800, 0.12)))
    sig = sig * (0.6 + 0.4 * np.sin(2 * np.pi * 3.0 * t))       # syllable-rate envelope
    return (sig + rng.standard_normal(t.size) * 0.01).astype(np.float32)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wav", type=Path, help="16 kHz mono clip to use instead of synthetic audio")
    p.add_argument("--runs", type=int, default=3, help="timed passes per clip (default 3)")
    p.add_argument("--cpu", action="store_true", help="force CPU, to compare against the GPU")
    p.add_argument("--model", help="variant to bench: E2B or E4B")
    p.add_argument("--translate-to", metavar="LANG", help="also time a translation pass")
    p.add_argument("--log", default="WARNING")
    args = p.parse_args()
    setup(args.log)

    cfg = Config.load()
    overrides = {}
    if args.cpu:
        overrides["cuda.device"] = "cpu"
    if args.model:
        overrides["gemma4.model"] = args.model
    if overrides:
        cfg.apply_overrides(overrides)

    clips: list[tuple[str, np.ndarray]]
    if args.wav:
        audio = load_wav(args.wav)
        clips = [(args.wav.name, audio)]
    else:
        clips = [(f"{s:.0f}s synthetic", synthetic(s)) for s in (2.0, 5.0, 10.0)]

    print(f"starting the server ({'CPU' if args.cpu else cfg.cuda.device}) ...")
    t0 = time.perf_counter()
    backend = build(cfg)
    backend.warmup()
    print(f"{backend.describe()} - ready in {time.perf_counter() - t0:.1f}s\n")

    print(f"{'clip':<16} {'audio':>7} {'median':>8} {'best':>8} {'RTF':>6}")
    print("-" * 50)
    try:
        for label, audio in clips:
            seconds = audio.size / 16000.0
            times = []
            text = ""
            for _ in range(max(1, args.runs)):
                t0 = time.perf_counter()
                result = backend.transcribe(audio)
                times.append(time.perf_counter() - t0)
                text = result.text or text
            median = statistics.median(times)
            print(f"{label:<16} {seconds:6.1f}s {median:7.2f}s {min(times):7.2f}s "
                  f"{median / seconds:6.2f}")
            if text:
                print(f"    -> {text[:70]}")

            if args.translate_to and text:
                t0 = time.perf_counter()
                out = backend.translate(audio, text, args.translate_to)
                print(f"    translate ({args.translate_to}): {time.perf_counter() - t0:.2f}s")
                if out.text:
                    print(f"    -> {out.text[:70]}")
    finally:
        backend.close()

    print("\nRTF = compute seconds per audio second. Under 1.0 keeps up with live speech.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
