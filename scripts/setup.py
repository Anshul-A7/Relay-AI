"""Run by START.bat inside the virtual environment: config, vision model, website build."""
from __future__ import annotations

import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/perception/holistic_landmarker.task"
# First URL: linked from the official MediaPipe Holistic Landmarker page (checked 2026-12).
# Second: Google's older model bucket, used only if the first is unreachable.
URLS = (
    "https://huggingface.co/litert-community/MediaPipe-HolisticLandmarker/resolve/main/holistic_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task",
)


def valid(path: Path) -> bool:
    """A .task bundle is a zip archive of several MB."""
    return path.is_file() and path.stat().st_size > 5_000_000 and zipfile.is_zipfile(path)


def fetch_vision_model() -> None:
    if valid(MODEL):
        print("Vision model: present")
        return
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    partial = MODEL.with_suffix(".part")
    for url in URLS:
        try:
            print(f"Downloading vision model (about 14 MB) from {url.split('/')[2]} ...")
            with urllib.request.urlopen(url, timeout=120) as src, partial.open("wb") as out:  # noqa: S310
                shutil.copyfileobj(src, out)
            if valid(partial):
                partial.replace(MODEL)
                return
            print("  downloaded file is not a model bundle")
        except OSError as exc:
            print(f"  failed: {exc}")
    partial.unlink(missing_ok=True)
    sys.exit(f"Could not download the vision model. Save it manually as {MODEL}")


def ensure_env() -> None:
    env = ROOT / ".env"
    if not env.exists():  # local machine: the recording tool is safe to enable
        text = (ROOT / ".env.example").read_text("utf-8")
        env.write_text(text.replace("ISL_ENABLE_RECORDING=0", "ISL_ENABLE_RECORDING=1"), "utf-8")


def ensure_website() -> None:
    if (ROOT / "frontend/out/index.html").is_file():
        print("Website: present")
        return
    npm = shutil.which("npm")
    if not npm:
        sys.exit("The website is not built and Node.js is missing. Install Node 24 LTS from nodejs.org, then retry.")
    for command in (["ci"], ["run", "build"]):
        subprocess.run([npm, *command], cwd=ROOT / "frontend", check=True)  # noqa: S603


def main() -> None:
    ensure_env()
    fetch_vision_model()
    ensure_website()
    import mediapipe  # noqa: F401 - fail here, with a clear message, rather than in a browser session
    import torch

    print(f"Ready. torch {torch.__version__}, GPU: {'yes' if torch.cuda.is_available() else 'no (CPU)'}")


if __name__ == "__main__":
    main()
