# On Screen Caption — live captions for Windows 11

Captions whatever your PC is playing — video calls, YouTube, games, anything —
as a borderless, click-through overlay along the bottom of the screen. The
background is fully transparent: only the glyphs and their outline are drawn.
Everything runs locally; no audio leaves the machine.

Built for x64 Windows with a GeForce RTX card: [Gemma 4](https://huggingface.co/google/gemma-4-E4B)
hears the audio directly and writes the caption, with the whole model on the GPU.

![Japanese video captioned live, with an English translation on the line below](docs/screenshots/sample.png)

*Japanese audio captioned as it plays, with the English translation on the line
beneath it (`target_language = "English"`). The overlay has no background of its
own — only the glyphs and their outline are drawn, so the video shows through.*

```
system audio ──▶ WASAPI loopback ──▶ VAD ──▶ Gemma 4 on the RTX ──▶ overlay
```

There is no speech-recognition model in front of Gemma 4. It is an any-to-any
model: its audio encoder takes speech directly, so one model hears the audio,
writes the transcript, and translates it — which is why the translation can go
into *any* language it knows, rather than the single fixed target a dedicated
speech model gives you.

---

## Quick start

```powershell
.\setup.ps1
```

Then either drive it from the control panel:

```powershell
.\gui.ps1
```

or straight from the command line:

```powershell
.\run.ps1
```

`setup.ps1` finds an x64 Python, builds a venv, installs the CUDA build of
llama.cpp into `runtime\`, and downloads Gemma 4. Nothing CUDA is installed into
Python itself — see [How the GPU is reached](#how-the-gpu-is-reached).

Hotkeys: **Ctrl+Alt+C** pause · **Ctrl+Alt+H** hide · **Ctrl+Alt+= / −** font size ·
**Ctrl+Alt+Q** quit. All rebindable under `[hotkeys]` in `config.toml`.

## The control panel

`gui.ps1` opens a window over everything below: pick and download a model, set
the spoken language *and the translation target*, restyle the captions, rebind
hotkeys, run `setup.ps1`, check the install, and start or stop captions — with
the output of whatever is running shown in a log pane at the bottom.

![The control panel, with captions running and the log pane showing startup](docs/screenshots/config.png)

It is a thin shell, not a second implementation. Saving edits `config.toml`
**in place**, so every comment in that file survives, and the buttons shell out
to the same `setup.ps1` / `run.ps1` / `fetch_models.py` you would run by hand.
Anything set in the GUI is exactly what you would have typed.

## Models

| name | download | VRAM | notes |
|---|---|---|---|
| `E2B` | ~3.4 GB | ~4.5 GB | lighter and faster, good on 6–8 GB cards |
| `E4B` | ~5.2 GB | ~6.5 GB | more accurate, better with accents and proper nouns |

Both are the instruction-tuned Gemma 4 releases, quantised to Q4_0, with the
`mmproj` audio projector alongside — that second file is what lets the model
hear, and without it it loads, answers, and is deaf.

- E2B — <https://huggingface.co/google/gemma-4-E2B>
- E4B — <https://huggingface.co/google/gemma-4-E4B>

```powershell
.\run.ps1 --list-models                       # what is installed
python tools\fetch_models.py --model E2B      # ~3.4 GB, resumable
.\run.ps1 --model E2B                         # switch for one run
```

To make a switch permanent, set `gemma4.model` in `config.toml` (or pick it in
the GUI, which downloads it for you if it is missing).

## Languages

Set **`gemma4.language`** to the language being *spoken* — an ISO 639-1 code
(`en`, `zh`, `ja`, …) or a name. `""` lets the model detect it per utterance,
which it does well; pin it when you already know, to stop it drifting on short
or noisy segments.

```powershell
.\run.ps1 --language ja
```

### Translation

**`gemma4.target_language`** adds a translation on the line beneath each
caption. It is free-form, because the model is not limited to one direction:

```powershell
.\run.ps1 --translate-to English
.\run.ps1 --translate-to "Traditional Chinese" --lines 4
.\run.ps1 --translate-to "Egyptian Arabic"          # not in the dropdown, works anyway
```

```
   こんにちは。これは画面字幕のテストです。      <- transcript, white
   Hello. This is a test of on-screen captions.  <- translation, tinted
```

The transcript above is always kept verbatim in the spoken language; the
translation is drawn under it, tinted and slightly smaller. Each caption then
costs two rows, so raise `overlay.max_lines` to 4 to keep two captions on
screen at once. Leave `target_language` empty for transcripts only.

Translation is a second pass over the same segment, on its own thread, and the
model gets the *audio* as well as the transcript — hearing the speech resolves
tone and homophones that the text alone has already thrown away. The transcript
appears as soon as it exists and the translation lands under it a moment later;
a caption is never held back waiting for one.

The line still being spoken is translated too, so the second row fills in as
someone talks rather than appearing only once they stop. That is a second pass
per partial — about 0.2 s on an RTX 3090, comfortably inside the partial
cadence. On a card that cannot absorb it, `--no-translate-partials` (or
`translate_partials = false`) limits translation to finished sentences.

## How the GPU is reached

The model runs inside **llama-server**, in its own process, reached over HTTP on
`127.0.0.1:8080`. There is no CUDA package in the Python environment and nothing
GPU-aware is imported; the whole dependency list is `numpy`.

That is not incidental. llama.cpp is what runs the `mmproj` audio projector on
CUDA, and keeping generation in another process means a slow generation can
never stall audio capture — the worst case is a caption that arrives late, not a
gap in what was heard. It also means you can point `gemma4.server_url` at a
server you started yourself, or at another machine on your network, by blanking
`gemma4.server_bin`.

`setup.ps1` fetches the release build from
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/releases), choosing
the CUDA archive when `nvidia-smi` answers and the CPU archive when it does not,
and unpacks both it and the matching `cudart` DLLs into
`runtime\llama.cpp-cuda\`.

```powershell
.\run.ps1 --check
```

```
gpu        : NVIDIA GeForce RTX 3090, 24576 MiB, 595.95
llama.cpp  : ok  ...\runtime\llama.cpp-cuda\llama-server.exe  (CUDA build)
model      : ok  Gemma 4 E4B
             projector (audio): ok
compute    : device=auto  gpu_layers=all  ctx=4096
```

Measured on an RTX 3090 with `E4B` fully offloaded (~5.5 GB of VRAM): 7 s of
speech transcribes in **0.29 s** — RTF 0.04 — and the translation lands 0.28 s
after that. Server start to first caption is under 7 s.

**The CPU and CUDA releases ship the same `llama-server.exe`.** What differs is
whether `ggml-cuda.dll` sits beside it, and that is exactly what `--check` and
`cuda.device = "auto"` look at — otherwise the only symptom of the wrong archive
is captions that are mysteriously several times slower.

`cuda.gpu_layers = -1` offloads the whole model, which is what you want on any
card it fits on: a partial offload costs more in PCIe traffic than it saves in
compute. Lower it only when VRAM is genuinely short. `--cpu` forces CPU for a
comparison, and it is a stark one.

To measure your own card:

```powershell
.\.venv\Scripts\python.exe tools\bench_gpu.py
.\.venv\Scripts\python.exe tools\bench_gpu.py --cpu       # the same run, for contrast
```

RTF — compute seconds per audio second — is the number that matters. Under 1.0
keeps up with live speech, and the gap between your figure and 1.0 is the
headroom translation has to fit into.

---

## Configuration

Everything lives in [`config.toml`](config.toml), and every value there matches
the built-in default, so delete anything you are not changing. CLI flags win.

The knobs most worth touching:

- **`gemma4.target_language`** — the translation line, and any language the
  model knows.
- **`gemma4.partials`** — re-transcribe the utterance while it is still being
  spoken, so a caption appears as someone talks rather than after they stop.
  Turn it off on a slower card; captions then arrive a beat later, complete.
- **`vad.open_ratio`** — raise it if music or game audio keeps triggering
  captions, lower it if quiet dialogue gets missed. The detector is relative to
  a running noise floor, so it adapts to loudness on its own.
- **`vad.partial_interval_s`** — how often the in-progress line refreshes.
- **`overlay.font_size`** — points. Also `--font-size N` per run, or resize live
  with **Ctrl+Alt+=** / **Ctrl+Alt+−** while the captions are on screen.
- **`overlay.max_lines`** — height of the caption band in rows. The band is a
  fixed size and never moves: text fills from the top, and when the next
  caption will not fit, the oldest whole caption is dropped and the rest move
  up, leaving the bottom rows clear. A transcript and its translation always
  scroll together, so with a translation target set each caption takes 2 rows
  and `max_lines = 4` shows two captions at once.
- **`overlay.anchor = "top"`** if the bottom of your screen is busy.
- **`overlay.outline_width`** — the background is transparent, so this outline
  is what keeps text readable. Raise it over especially busy video.
- **`overlay.background_band = true`** (or `--band`) if you would rather have a
  solid bar behind the text than rely on the outline.

```powershell
.\run.ps1 --list-models           # installed and available checkpoints
.\run.ps1 --list-devices          # capture something other than the default output
.\run.ps1 --device "Speakers"
.\run.ps1 --selftest              # capture 6 s, transcribe once, print, exit
.\run.ps1 --log DEBUG             # per-segment timings
```

---

## Layout

```
src/onscreencaption/
  wasapi.py        WASAPI loopback capture, ctypes against COM
  capture.py       device selection, downmix, resample to 16 kHz
  segmenter.py     adaptive-threshold VAD; emits partials and finals
  models.py        the checkpoint registry the CLI, GUI and downloader share
  languages.py     code <-> name, so prompts get "Japanese" and not "ja"
  configio.py      writes config.toml in place, keeping its comments
  gui.py           the control panel
  asr/
    base.py        the backend contract the pipeline is written against
    gemma4.py      llama-server lifecycle, prompts, transcription, translation
  overlay.py       the caption window
  pipeline.py      thread wiring
tools/
  fetch_models.py  model downloader (resumable)
  selfcheck.py     offline unit checks for the signal-processing parts
  bench_gpu.py     transcription timings, GPU vs CPU
```

```powershell
.\.venv\Scripts\python.exe tools\selfcheck.py
```

Run that after touching `capture.py` or `segmenter.py` — those are the pieces
most likely to be quietly wrong in a way no caption would reveal.

---

## Notes from building this

**There is no audio library here.** The obvious choice, `soundcard`, is not
memory-safe: its device wrapper re-enumerates the endpoint on every property
access and calls methods through a device pointer whose owning enumerator has
already been released. Measured on the development machine, roughly **one run in
four** died with an access violation or heap corruption — including runs that
only opened a recorder and never touched a property. `wasapi.py` talks to WASAPI
directly instead: 0 failures in 12 runs, and one less wheel to install.

**The overlay is DPI-aware, and has to be.** Without
`SetProcessDpiAwarenessContext`, a process on a 150 %-scaled display is
coordinate-virtualised: Tk reports a 2560×1440 screen and accepts a window at
y=1256, and Windows multiplies that by 1.5 on the way to the glass, putting the
caption band at y≈1884 on a screen 1440 pixels tall. The captions render
perfectly and are simply never on screen.

**Changing a layered window's extended styles discards its layer attributes.**
Adding `WS_EX_TRANSPARENT` for click-through silently throws away the colour key
Tk installed for `-transparentcolor`, leaving the entire window keyed out. The
colour key has to be re-applied afterwards.

**An idle WASAPI endpoint emits no packets at all** — not even silent ones. The
VAD counts trailing silence in frames it is given, so an utterance that ends when
playback stops would never close and the last caption would never settle.
`capture.py` measures the gap and feeds it in as real silence.

**Gemma 4 thinks, and a caption cannot afford it.** llama.cpp routes a thinking
model's reasoning into `message.reasoning_content` and leaves `message.content`
empty until the thoughts end. Transcription answers directly and is unaffected,
but *translation* triggers extended reasoning — so every translation request
spent its entire 256-token budget thinking, returned `finish_reason: length`
with empty content, and produced no second line at all. The symptom reads as
"the model heard nothing", which sends you to look at the audio: the wrong end
of the problem. On Screen Caption starts the server with `--reasoning off` and
sends `chat_template_kwargs: {enable_thinking: false}` on every request, so a
server you started yourself is covered too. Translation went from 2 s of
nothing to 0.3 s of answer.

**A stale partial must never overwrite a settled caption.** Two passes race by
design: the in-progress transcription of an utterance, and the final one after
it ends. The final is usually faster to arrive — but not always, and a partial
landing afterwards would replace a finished sentence with half of one. Both the
transcript and the translation carry which stage produced them, and the overlay
refuses the downgrade.

**Prompt the model with a language name, not a code.** "The speech is in
Japanese" steers it; "the speech is in ja" mostly does not. Codes are still what
you type and what `config.toml` holds for the spoken language, so `languages.py`
normalises one into the other on the way to the prompt. The *translation* target
is stored as a name instead — it is the setting someone will type by hand for a
language no dropdown carries.

---

## Requirements

- Windows 11, x64
- An NVIDIA GeForce RTX card. 8 GB of VRAM is comfortable for `E2B`, 12 GB for
  `E4B`; everything works without a GPU too, on the CPU, several times slower.
- Python 3.11+ (x64)
- 3.4 GB to 5.2 GB for the Gemma 4 variant you pick, plus ~250 MB of llama.cpp
  runtime
