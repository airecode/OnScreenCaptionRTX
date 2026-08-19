"""Entry point: `python -m onscreencaption`."""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import time

from . import __version__
from .config import Config
from .log import get, setup

log = get("main")

UI_POLL_MS = 60


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="onscreencaption",
        description="On-screen captions for Windows 11 system audio, "
                    "transcribed by Gemma 4 on a GeForce RTX card.",
    )
    p.add_argument("--config", help="path to config.toml (default: <repo>/config.toml)")
    p.add_argument("--device", help="substring of the output device to capture")
    p.add_argument(
        "--model", help="Gemma 4 variant for this run: E2B (lighter) or E4B (more accurate)",
    )
    p.add_argument(
        "--language",
        help='language being spoken, e.g. ja, zh, "Japanese". Omit to let the model detect it.',
    )
    p.add_argument(
        "--translate-to", metavar="LANG",
        help='translate each caption into LANG on the line below it, e.g. English, '
             '"Traditional Chinese". Pass "" for transcript only.',
    )
    p.add_argument(
        "--translate-partials", action=argparse.BooleanOptionalAction, default=None,
        help="translate the line still being spoken, not just finished ones "
             "(on by default; --no-translate-partials turns it off)",
    )
    p.add_argument("--band", action="store_true", help="draw a solid band behind the captions")
    p.add_argument("--font-size", type=int, help="caption font size in points")
    p.add_argument("--lines", type=int, help="how many caption lines to keep on screen")
    p.add_argument("--top", action="store_true", help="put captions at the top of the screen")
    p.add_argument("--cpu", action="store_true", help="run the model on the CPU, not the GPU")
    p.add_argument(
        "--gpu-layers", type=int, metavar="N",
        help="layers to offload to the GPU (-1 = all, the default)",
    )
    p.add_argument("--log", default=None, help="DEBUG | INFO | WARNING | ERROR")

    p.add_argument("--list-models", action="store_true", help="list Gemma 4 variants and exit")
    p.add_argument("--list-devices", action="store_true", help="list capture/loopback endpoints and exit")
    p.add_argument("--check", action="store_true", help="report GPU / runtime / model status and exit")
    p.add_argument("--selftest", action="store_true", help="capture 6s of audio, transcribe, print, exit")
    p.add_argument("--version", action="version", version=f"On Screen Caption {__version__}")
    return p


def overrides_from(args: argparse.Namespace) -> dict:
    ov: dict = {
        "audio.device": args.device,
        "gemma4.model": args.model,
        "gemma4.language": args.language,
        "gemma4.target_language": args.translate_to,
        "overlay.font_size": args.font_size,
        "overlay.max_lines": args.lines,
        "cuda.gpu_layers": args.gpu_layers,
        # None (neither flag given) is filtered out below, so config.toml wins
        # unless one of the pair was actually typed.
        "gemma4.translate_partials": args.translate_partials,
    }
    if args.top:
        ov["overlay.anchor"] = "top"
    if args.band:
        ov["overlay.background_band"] = True
    if args.cpu:
        ov["cuda.device"] = "cpu"
    return {k: v for k, v in ov.items() if v is not None}


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #

def nvidia_gpus() -> list[str]:
    """What `nvidia-smi` reports, or [] if there is no driver to ask.

    The GPU is only ever used by llama-server, in another process, so this is
    the only way to say anything about it - there is no CUDA package in this
    interpreter to interrogate.
    """
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode != 0:
        return []
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def cmd_list_devices() -> int:
    from .capture import list_devices

    rows = list_devices()
    if not rows:
        print("No active output devices found.")
        return 1
    print(f"{'default':>7}  name")
    print("-" * 78)
    for d in rows:
        print(f"{'yes' if d['is_default'] else '':>7}  {d['name']}")
    print(
        "\nAll of these can be captured in loopback."
        "\nPass a distinctive substring of one to --device; the default is used otherwise."
    )
    return 0


def cmd_list_models(cfg: Config) -> int:
    from .models import MODELS, from_path

    active = from_path(cfg.gemma4.model_path)
    print(f"{'':2} {'name':<6} {'download':>10} {'VRAM':>8}  state")
    print("-" * 78)
    for m in MODELS:
        mark = "*" if active and m.name == active.name else " "
        state = "installed" if m.installed() else "not downloaded"
        print(f"{mark:2} {m.name:<6} {m.approx_mb:>7} MB {m.vram_mb:>6} MB  {state} - {m.note}")
    print()
    print("* = currently selected")
    print("Download:  python tools\\fetch_models.py --model E4B")
    print("Use once:  run.ps1 --model E2B")
    return 0


def cmd_check(cfg: Config) -> int:
    import sysconfig
    from pathlib import Path

    from .asr.gemma4 import cuda_runtime_present
    from .models import from_path

    build = sysconfig.get_platform()
    print(f"On Screen Caption {__version__}")
    print(f"python     : {sys.version.split()[0]}  build={build}  os={platform.machine()}")
    if build != "win-amd64":
        print("             ^ expected win-amd64; this build is not the x64 target")

    gpus = nvidia_gpus()
    if gpus:
        for g in gpus:
            print(f"gpu        : {g}")
    else:
        print("gpu        : no NVIDIA driver found (nvidia-smi is not on PATH)")
        print("             Captions still work, on the CPU, several times slower.")

    server = Path(cfg.gemma4.server_bin) if cfg.gemma4.server_bin else None
    if server is None:
        print("llama.cpp  : gemma4.server_bin unset - expecting a server you started yourself")
    elif server.is_file():
        flavour = "CUDA build" if cuda_runtime_present(server) else "CPU-only build"
        print(f"llama.cpp  : ok  {server}  ({flavour})")
        if not cuda_runtime_present(server) and gpus:
            print("             ^ you have a GPU but no CUDA build. Re-run .\\setup.ps1")
    else:
        print(f"llama.cpp  : MISSING  {server}")
        print("             Install it with:  .\\setup.ps1")

    spec = from_path(cfg.gemma4.model_path)
    name = spec.name if spec else Path(cfg.gemma4.model_path).name
    weights_ok = Path(cfg.gemma4.model_path).is_file()
    mmproj_ok = Path(cfg.gemma4.mmproj_path).is_file()
    print(f"model      : {'ok' if weights_ok else 'MISSING'}  Gemma 4 {name}")
    print(f"             projector (audio): {'ok' if mmproj_ok else 'MISSING'}")
    if not (weights_ok and mmproj_ok):
        print(f"             Fetch it:  python tools\\fetch_models.py --model {cfg.gemma4.model}")

    where = "CPU" if cfg.cuda.device == "cpu" else cfg.cuda.device
    layers = "all" if cfg.cuda.gpu_layers < 0 else str(cfg.cuda.gpu_layers)
    print(f"compute    : device={where}  gpu_layers={layers}  ctx={cfg.gemma4.n_ctx}")
    print(f"             spoken={cfg.gemma4.language or 'auto-detect'}  "
          f"translate_to={cfg.gemma4.target_language or 'off'}")

    try:
        from .capture import list_devices

        rows = list_devices()
        default = next((d["name"] for d in rows if d["is_default"]), "")
        if rows:
            print(f"loopback   : {len(rows)} output endpoint(s); default = {default or 'unknown'}")
        else:
            print("loopback   : NO ACTIVE OUTPUT DEVICES")
    except Exception as exc:
        print(f"loopback   : error - {exc}")
    return 0


def cmd_selftest(cfg: Config, seconds: float = 6.0) -> int:
    import numpy as np

    from .asr import build
    from .capture import LoopbackCapture

    print(f"Play some speech now - capturing {seconds:.0f}s ...")
    frames: list[np.ndarray] = []
    cap = LoopbackCapture(cfg.audio, frames.append)
    cap.start()
    time.sleep(seconds)
    cap.stop()
    if cap.error:
        print(f"capture failed: {cap.error}")
        return 1

    audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
    rms = float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0
    print(f"captured {audio.size / 16000:.1f}s @ 16 kHz, rms={rms:.5f}")
    if rms < 1e-4:
        print("WARNING: that is essentially silence. Is anything actually playing?")

    backend = build(cfg)
    backend.warmup()
    t0 = time.perf_counter()
    result = backend.transcribe(audio)
    print(f"\n[{backend.describe()}] {time.perf_counter() - t0:.2f}s")
    print(f"  {result.text or '(nothing recognised)'}")

    target = cfg.gemma4.target_language.strip()
    if target and result.text:
        t0 = time.perf_counter()
        translated = backend.translate(audio, result.text, target)
        print(f"\n[{target}] {time.perf_counter() - t0:.2f}s")
        print(f"  {translated.text or '(no translation)'}")
    backend.close()
    return 0


# --------------------------------------------------------------------------- #
# Main application
# --------------------------------------------------------------------------- #

def run_app(cfg: Config) -> int:
    import queue as _queue

    from .hotkeys import HotkeyListener
    from .overlay import CaptionOverlay
    from .pipeline import Pipeline

    pipeline = Pipeline(cfg)
    overlay = CaptionOverlay(cfg.overlay)
    pipeline.overlay = overlay
    root = overlay.root

    stopping = False

    def shutdown() -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        log.info("shutting down")
        pipeline.stop()
        overlay.destroy()

    def toggle_visible() -> None:
        overlay.visible = not overlay.visible
        pipeline.ui_queue.put({"type": "visible", "value": overlay.visible})

    bindings = {
        cfg.hotkeys.toggle_listen: lambda: root.after(0, pipeline.toggle_listen),
        cfg.hotkeys.toggle_visible: lambda: root.after(0, toggle_visible),
        cfg.hotkeys.quit: lambda: root.after(0, shutdown),
        cfg.hotkeys.font_bigger: lambda: root.after(0, lambda: overlay.adjust_font(+2)),
        cfg.hotkeys.font_smaller: lambda: root.after(0, lambda: overlay.adjust_font(-2)),
    }
    hotkeys = HotkeyListener({spec: fn for spec, fn in bindings.items() if spec})

    def pump() -> None:
        if stopping:
            return
        drained = 0
        try:
            while drained < 32:
                overlay.apply(pipeline.ui_queue.get_nowait())
                drained += 1
        except _queue.Empty:
            pass
        if not drained:
            overlay.tick()
        pipeline.check_capture()
        root.after(UI_POLL_MS, pump)

    try:
        pipeline.start()
    except Exception as exc:
        overlay.destroy()
        log.error("startup failed: %s", exc)
        print(f"\nstartup failed: {exc}\n", file=sys.stderr)
        print("Run `python -m onscreencaption --check` to see what is missing.", file=sys.stderr)
        return 1

    hotkeys.start()
    print(
        f"On Screen Caption running - {cfg.hotkeys.toggle_listen} pause | "
        f"{cfg.hotkeys.toggle_visible} hide | "
        f"{cfg.hotkeys.font_bigger} / {cfg.hotkeys.font_smaller} font size | "
        f"{cfg.hotkeys.quit} quit"
    )
    root.after(UI_POLL_MS, pump)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        hotkeys.stop()
        shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup(args.log)

    if args.list_devices:
        return cmd_list_devices()

    cfg = Config.load(args.config)
    if args.model:
        from .models import get

        try:
            args.model = get(args.model).name
        except KeyError as exc:
            print(exc.args[0], file=sys.stderr)
            return 2
    try:
        cfg.apply_overrides(overrides_from(args))
    except KeyError as exc:
        print(exc.args[0], file=sys.stderr)
        return 2

    if args.list_models:
        return cmd_list_models(cfg)
    if args.check:
        return cmd_check(cfg)
    if args.selftest:
        return cmd_selftest(cfg)
    return run_app(cfg)


if __name__ == "__main__":
    sys.exit(main())
