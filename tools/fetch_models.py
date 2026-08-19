"""Download the Gemma 4 weights On Screen Caption needs, from the Hugging Face CDN.

Plain urllib on purpose: no huggingface_hub, no requests, nothing beyond what
the app itself already depends on. Downloads resume, which matters when the
files are several gigabytes.

    python tools/fetch_models.py                    # the default variant
    python tools/fetch_models.py --model E2B        # the lighter one
    python tools/fetch_models.py --model all        # both

Each variant is two files: the weights, and the `mmproj` projector that turns
audio into embeddings. Without the projector the model loads and answers, but
cannot hear.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

# The registry lives in src/onscreencaption/models.py so the downloader, the CLI
# and the GUI cannot drift apart about what a model name means.
sys.path.insert(0, str(ROOT / "src"))
from onscreencaption.models import DEFAULT  # noqa: E402
from onscreencaption.models import MODELS as REGISTRY  # noqa: E402
from onscreencaption.models import Gemma4Model, get as get_model  # noqa: E402


def hf_url(repo: str, filename: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{filename}?download=true"


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"


def download(repo: str, filename: str, dest_dir: Path) -> Path:
    dest = dest_dir / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    url = hf_url(repo, filename)
    req = urllib.request.Request(url, headers={"User-Agent": "onscreencaption/0.2"})

    # Resume a half-finished download rather than starting a 4 GB file over.
    have = tmp.stat().st_size if tmp.exists() else 0
    if have:
        req.add_header("Range", f"bytes={have}-")

    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", 0)) + have
        if dest.exists() and total and dest.stat().st_size == total:
            print(f"  {filename}: already present")
            return dest
        mode = "ab" if have and resp.status == 206 else "wb"
        if mode == "wb":
            have = 0
        done, t0, last = have, time.time(), 0.0
        with open(tmp, mode) as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last > 0.3:
                    last = now
                    rate = (done - have) / max(now - t0, 1e-6)
                    pct = f"{100 * done / total:5.1f}%" if total else "     "
                    sys.stdout.write(
                        f"\r  {filename[:44]:<44} {pct} {human(done):>9} @ {human(rate)}/s   "
                    )
                    sys.stdout.flush()
    sys.stdout.write("\r" + " " * 100 + "\r")
    tmp.replace(dest)
    print(f"  {filename}: {human(dest.stat().st_size)}")
    return dest


def fetch(spec: Gemma4Model) -> None:
    print(f"Gemma 4 {spec.name} ({spec.note}, ~{spec.approx_mb} MB) -> {MODELS}")
    print(f"  from {spec.repo}  (converted from {spec.source})")
    for name in (spec.weights, spec.mmproj):
        download(spec.repo, name, MODELS)
    print(f"Gemma 4 {spec.name} ready.")
    print(f'  Use it with:  run.ps1 --model {spec.name}')
    print(f'  Or permanently, in config.toml:  [gemma4] model = "{spec.name}"\n')


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--model", default=DEFAULT,
        help="which variant to fetch: " + ", ".join(m.name for m in REGISTRY) + ", or all",
    )
    args = p.parse_args()

    if args.model.strip().lower() == "all":
        targets = list(REGISTRY)
    else:
        try:
            targets = [get_model(args.model)]
        except KeyError as exc:
            print(exc.args[0], file=sys.stderr)
            return 2

    try:
        for spec in targets:
            fetch(spec)
    except KeyboardInterrupt:
        print("\ninterrupted - rerun to resume")
        return 130
    except urllib.error.HTTPError as exc:
        print(f"\ndownload failed: HTTP {exc.code} {exc.reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
