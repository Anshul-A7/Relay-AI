"""One command: data -> features -> training -> packaging. Every stage resumes if interrupted."""
from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

import torch

from .data import records as R
from .data.cache import extract
from .data.prepare import fetch_include
from .package import package
from .train import train


def demo_labels(path: Path) -> list[str]:
    lines = path.read_text("utf-8").splitlines() if path.is_file() else []
    return [line.strip().lower() for line in lines if line.strip() and not line.startswith("#")]


def run(root: Path, categories: list[str], variant: str, epochs: int, batch_size: int, workers: int,
        skip_download: bool = False, device: str = "auto", features_only: bool = False) -> None:
    started = time.monotonic()
    data, cache, runs = root / "data", root / "data/cache", root / "models/runs"
    perception = root / "models/perception/holistic_landmarker.task"
    demo = demo_labels(root / "config/demo_signs.txt")
    say = lambda text: print(f"\n=== {text} === ({(time.monotonic() - started) / 60:.0f} min elapsed)", flush=True)  # noqa: E731

    say("Step 1 of 4: download INCLUDE and extract landmarks")
    include = data / "include/manifest.jsonl"
    if not skip_download:
        fetch_include(data / "include", categories, variant, True, cache, perception, set(demo), workers)
    own = data / "recordings/manifest.jsonl"
    has_own = own.is_file() and own.stat().st_size > 0
    if has_own:
        say("Adding your own Teach Relay clips")
        extract(R.read(own), cache, perception, 8, 8, save_video=False, workers=workers)

    if features_only:
        say(f"Features ready. Upload file written: {bundle(root)}")
        return
    torch.backends.cudnn.benchmark = True
    common = dict(cache=cache, config="lite", batch_size=batch_size, accumulate=1, stitch=0.0, workers=workers,
                  device=device, lr=6e-4)
    say("Step 2 of 4: train on all signs (self-supervised warm-up, then supervised)")
    full = train([include], out=runs / "full", epochs=epochs, pretrain_epochs=10, patience=30, **common)
    say("Step 3 of 4: score the full model on the official test clips")
    report = package(full, [include], cache, root / "models/full", "relay-full", "1.0", device="cpu")
    metrics = report["metrics"]

    if demo:
        say(f"Step 4 of 4: fine-tune the demo model ({len(demo)} signs)")
        manifests = [include] + [own] * 3 if has_own else [include]  # your own signing counts extra
        best = train(manifests, out=runs / "demo", epochs=max(1, epochs // 2), pretrain_epochs=0, patience=20,
                     labels=demo, init=full, **common)
        scored = [include, own] if has_own else [include]
        demo_report = package(best, [_only(m, demo, root) for m in scored], cache, root / "models/current",
                              "relay-demo", "1.0", device="cpu")
        metrics = {"full": metrics, "demo": demo_report["metrics"]}
    else:
        package(full, [include], cache, root / "models/current", "relay-full", "1.0", device="cpu")
    minutes = (time.monotonic() - started) / 60
    (root / "models/training_summary.json").write_text(json.dumps(
        {"minutes": round(minutes), "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "none",
         "metrics": metrics}, indent=2))
    say(f"Finished in {minutes:.0f} minutes. Restart START.bat to use the model")
    print(json.dumps(metrics, indent=2))


def _only(manifest: Path, labels: list[str], root: Path) -> Path:
    """A copy of the manifest restricted to the demo signs, so scores refer to the demo vocabulary."""
    out = root / "models/runs/demo" / f"{manifest.parent.name}.jsonl"
    R.write(out, [r for r in R.read(manifest) if r.label in set(labels)])
    return out


def bundle(root: Path) -> Path:
    """Zip code, config and cached features (not video) for training on Kaggle or Colab."""
    out = root / "relay-cloud.zip"
    wanted = ["pyproject.toml", "ml/src", "ml/splits", "ml/manifests", "config", "data/cache",
              "data/include/manifest.jsonl", "data/recordings/manifest.jsonl"]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for item in wanted:
            path = root / item
            for file in [path] if path.is_file() else sorted(path.rglob("*")):
                if file.is_file() and "__pycache__" not in file.parts:
                    z.write(file, file.relative_to(root).as_posix())
    return out
