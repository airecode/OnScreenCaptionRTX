"""Offline unit checks for the parts that have no external dependency.

These are the pieces most likely to be quietly wrong - resampling phase, VAD
segmentation, WAV encoding, the config writer - and the ones hardest to notice
by looking at a caption. Run after any change to capture/segmenter/configio.

    python tools/selfcheck.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onscreencaption.capture import Resampler  # noqa: E402
from onscreencaption.configio import set_value  # noqa: E402
from onscreencaption.config import VadConfig  # noqa: E402
from onscreencaption.languages import code_for, name_for  # noqa: E402
from onscreencaption.segmenter import SAMPLE_RATE, Segment, Segmenter  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{f'  {detail}' if detail else ''}")
    if not ok:
        FAILS.append(name)


# --------------------------------------------------------------------------- #

def test_resampler() -> None:
    print("resampler")
    # A 1 kHz tone at 48 k must survive decimation to 16 k with its frequency
    # intact; a phase slip between blocks shows up as spectral smearing.
    sr, f0 = 48000, 1000.0
    t = np.arange(sr * 2) / sr
    tone = np.sin(2 * np.pi * f0 * t).astype(np.float32)

    rs = Resampler(sr, 16000)
    out = np.concatenate([rs(tone[i : i + 4800]) for i in range(0, tone.size, 4800)])

    expected = tone.size // 3
    check("48k->16k length", abs(out.size - expected) <= 64, f"{out.size} vs ~{expected}")

    # Dominant bin of the tail (past filter warm-up) should be 1 kHz.
    tail = out[4000:]
    spec = np.abs(np.fft.rfft(tail * np.hanning(tail.size)))
    peak_hz = np.fft.rfftfreq(tail.size, 1 / 16000)[int(np.argmax(spec))]
    check("48k->16k tone preserved", abs(peak_hz - f0) < 15.0, f"peak {peak_hz:.1f} Hz")

    # Blocking must not change the result: one big call == many small calls.
    a = Resampler(sr, 16000)(tone)
    b_rs = Resampler(sr, 16000)
    b = np.concatenate([b_rs(tone[i : i + 1000]) for i in range(0, tone.size, 1000)])
    n = min(a.size, b.size)
    check("block-size invariance", np.allclose(a[:n], b[:n], atol=1e-5),
          f"max delta {np.abs(a[:n] - b[:n]).max():.2e}" if n else "")

    # Fractional path: 44.1 k is what a lot of media actually plays at.
    t2 = np.arange(44100 * 2) / 44100
    tone2 = np.sin(2 * np.pi * f0 * t2).astype(np.float32)
    rs2 = Resampler(44100, 16000)
    out2 = np.concatenate([rs2(tone2[i : i + 4410]) for i in range(0, tone2.size, 4410)])
    check("44.1k->16k length", abs(out2.size - 32000) <= 200, f"{out2.size} vs ~32000")
    tail2 = out2[4000:]
    spec2 = np.abs(np.fft.rfft(tail2 * np.hanning(tail2.size)))
    peak2 = np.fft.rfftfreq(tail2.size, 1 / 16000)[int(np.argmax(spec2))]
    check("44.1k->16k tone preserved", abs(peak2 - f0) < 20.0, f"peak {peak2:.1f} Hz")

    check("passthrough at 16k", np.array_equal(Resampler(16000, 16000)(tone[:1000]), tone[:1000]))


def test_segmenter() -> None:
    print("segmenter")
    cfg = VadConfig()
    got: list[Segment] = []
    seg = Segmenter(cfg, got.append)

    quiet = (np.random.default_rng(1).standard_normal(SAMPLE_RATE) * 1e-4).astype(np.float32)
    loud = (np.random.default_rng(2).standard_normal(SAMPLE_RATE * 2) * 0.2).astype(np.float32)

    for block in (quiet, loud, quiet):
        for i in range(0, block.size, 1600):
            seg.feed(block[i : i + 1600])

    finals = [s for s in got if s.kind == "final"]
    partials = [s for s in got if s.kind == "partial"]
    check("one utterance detected", len(finals) == 1, f"{len(finals)} finals")
    check("partials emitted while speaking", len(partials) >= 1, f"{len(partials)} partials")
    if finals:
        d = finals[0].duration_s
        check("segment length plausible", 1.5 < d < 3.2, f"{d:.2f}s")
        check("preroll included", finals[0].audio.size > SAMPLE_RATE * 2 * 0.9)
    if partials and finals:
        check("partials share the final's id", all(p.seg_id == finals[0].seg_id for p in partials))

    # Silence alone must produce nothing at all.
    got.clear()
    seg2 = Segmenter(cfg, got.append)
    for i in range(0, quiet.size, 1600):
        seg2.feed(quiet[i : i + 1600])
    check("silence yields no segments", not got, f"{len(got)} events")


def test_audio_encoding() -> None:
    print("audio encoding")
    import wave
    from onscreencaption.asr.gemma4 import _clean, encode_wav

    audio = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000).astype(np.float32)
    blob = encode_wav(audio)
    with wave.open(io.BytesIO(blob), "rb") as wf:
        check("wav is 16 kHz mono 16-bit",
              (wf.getframerate(), wf.getnchannels(), wf.getsampwidth()) == (16000, 1, 2),
              f"{wf.getframerate()} Hz / {wf.getnchannels()} ch / {wf.getsampwidth() * 8}-bit")
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    check("no samples lost", pcm.size == audio.size, f"{pcm.size} vs {audio.size}")
    # 16-bit quantisation is the only thing that should have changed the signal.
    check("round-trip within a quantisation step",
          float(np.abs(pcm / 32767.0 - audio).max()) < 2e-4,
          f"max delta {np.abs(pcm / 32767.0 - audio).max():.2e}")

    # Clipping, not wrapping: a sample over 1.0 must saturate. Wrapping would
    # turn a loud passage into full-scale noise the model cannot read at all.
    hot = encode_wav(np.array([2.0, -2.0], dtype=np.float32))
    with wave.open(io.BytesIO(hot), "rb") as wf:
        loud = np.frombuffer(wf.readframes(2), dtype="<i2")
    check("hot input clips rather than wraps", bool((np.abs(loud) == 32767).all()), str(loud))

    check("refusals become empty", _clean("I'm sorry, I cannot help with that.") == "")
    check("quotes stripped", _clean('"Hello there."') == "Hello there.")
    check("plain text untouched", _clean("  Hello there.  ") == "Hello there.")


def test_languages() -> None:
    print("languages")
    # Whatever anyone writes in config.toml has to end up as a name in the
    # prompt: a code left as "ja" is a materially worse instruction.
    check("code -> name", name_for("ja") == "Japanese", name_for("ja"))
    check("name -> name", name_for("Japanese") == "Japanese")
    check("case insensitive", name_for("JAPANESE") == "Japanese")
    check("empty stays empty", name_for("") == "")
    check("unknown passes through", name_for("Egyptian Arabic") == "Egyptian Arabic")
    check("name -> code", code_for("Japanese") == "ja", code_for("Japanese"))
    check("code round-trips", code_for(name_for("zh-Hant")) == "zh-Hant")


def test_configio() -> None:
    print("config writer")
    src = "\n".join([
        'title = "onscreencaption"',
        "",
        "[overlay]",
        'text_color = "#FFFFFF"',
        "font_size = 28  # trailing comment",
        "band = false",
        "",
    ])
    # A colour is the case that broke: '#' inside a quoted value is NOT the
    # start of a comment. Getting that wrong made every save re-append the
    # value until the file stopped parsing.
    once = set_value(src, "overlay", "text_color", "#FFEE00")
    twice = set_value(once, "overlay", "text_color", "#FFEE00")
    check("colour written correctly", 'text_color = "#FFEE00"' in once,
          [ln for ln in once.splitlines() if "text_color" in ln][0])
    check("repeated saves are stable", once == twice)
    check("no value duplication", once.count("#FFEE00") == 1)

    kept = set_value(src, "overlay", "font_size", 34)
    line = [ln for ln in kept.splitlines() if "font_size" in ln][0]
    check("trailing comment preserved", line.strip() == "font_size = 34  # trailing comment", line)

    b = set_value(src, "overlay", "band", True)
    check("bool written unquoted", "band = true" in b)
    top = set_value(src, "", "title", "captions")
    check("top-level key set", 'title = "captions"' in top)
    check("other sections untouched", 'text_color = "#FFFFFF"' in top)


def main() -> int:
    for fn in (test_resampler, test_segmenter, test_audio_encoding, test_languages,
               test_configio):
        fn()
        print()
    if FAILS:
        print(f"{len(FAILS)} check(s) failed: {', '.join(FAILS)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
