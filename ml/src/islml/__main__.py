"""python -m islml <command>"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .data import records as R


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="islml", description="ISL data, training and packaging")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare-include", help="download INCLUDE categories from Zenodo")
    a.add_argument("--out", type=Path, default=Path("data/include"))
    a.add_argument("--categories", nargs="+", default=["Greetings", "Pronouns"])
    a.add_argument("--variant", choices=["include50", "include"], default="include50")
    a.add_argument("--yes", action="store_true")
    a = sub.add_parser("prepare-isign", help="download iSign (gated) sentence videos")
    a.add_argument("--out", type=Path, default=Path("data/isign"))
    a.add_argument("--limit", type=int, default=2000)
    a.add_argument("--yes", action="store_true")
    a = sub.add_parser("extract", help="video -> cached features")
    a.add_argument("--manifest", type=Path, nargs="+", required=True)
    a.add_argument("--cache", type=Path, default=Path("data/cache"))
    a.add_argument("--perception", type=Path, default=Path("models/perception/holistic_landmarker.task"))
    a.add_argument("--config", default="lite")
    a = sub.add_parser("train")
    a.add_argument("--manifest", type=Path, nargs="+", required=True)
    a.add_argument("--cache", type=Path, default=Path("data/cache"))
    a.add_argument("--out", type=Path, default=Path("models/runs/run1"))
    a.add_argument("--config", choices=["tiny", "lite", "base", "large"], default="lite")
    for name, kind, default in (("epochs", int, 40), ("pretrain-epochs", int, 5), ("batch-size", int, 4),
                                ("accumulate", int, 4), ("lr", float, 3e-4), ("stitch", float, 0.3),
                                ("vocab-size", int, 8000), ("workers", int, 2), ("max-minutes", float, 0)):
        a.add_argument(f"--{name}", type=kind, default=default)
    a = sub.add_parser("package", help="evaluate and write a servable model")
    a.add_argument("--checkpoint", type=Path, required=True)
    a.add_argument("--manifest", type=Path, nargs="+", required=True)
    a.add_argument("--cache", type=Path, default=Path("data/cache"))
    a.add_argument("--out", type=Path, default=Path("models/current"))
    a.add_argument("--name", default="isl-multicue")
    a.add_argument("--version", default="0.1.0")
    a = sub.add_parser("auto", help="download, extract, train and package in one resumable run")
    a.add_argument("--categories", nargs="+", default=["all"])
    a.add_argument("--variant", choices=["include50", "include"], default="include")
    a.add_argument("--epochs", type=int, default=150)
    a.add_argument("--batch-size", type=int, default=32)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--skip-download", action="store_true", help="features are already cached")
    a.add_argument("--features-only", action="store_true", help="stop before training and write relay-cloud.zip")
    args = p.parse_args(argv)

    if args.command == "auto":
        import torch

        from .auto import run
        try:
            run(Path.cwd(), args.categories, args.variant, args.epochs, args.batch_size, args.workers,
                args.skip_download, features_only=args.features_only)
        except torch.cuda.OutOfMemoryError:
            raise SystemExit("The GPU ran out of memory. Close other programs and run: TRAIN.bat --batch-size 8") from None
    elif args.command == "prepare-include":
        from .data.prepare import fetch_include
        fetch_include(args.out, args.categories, args.variant, args.yes, Path("data/cache"),
                      Path("models/perception/holistic_landmarker.task"))
    elif args.command == "prepare-isign":
        from .data.prepare import fetch_isign
        fetch_isign(args.out, args.limit, os.environ.get("HF_TOKEN") or None, args.yes)
    elif args.command == "extract":
        from .data.cache import extract
        from .model import PRESETS, ModelConfig
        cfg = ModelConfig(**PRESETS[args.config], num_glosses=1)
        records = [r for m in args.manifest for r in R.read(m)]
        failed = extract(records, args.cache, args.perception, cfg.body_size, cfg.part_size, save_video=cfg.video)
        print(f"done; {len(failed)} unreadable: {failed[:10]}")
    elif args.command == "train":
        from .train import train
        kwargs = {k: v for k, v in vars(args).items() if k not in ("command", "manifest", "cache", "out")}
        print("checkpoint:", train(args.manifest, args.cache, args.out, **kwargs))
    else:
        from .package import package
        manifest = package(args.checkpoint, args.manifest, args.cache, args.out, args.name, args.version)
        print(json.dumps({k: manifest[k] for k in ("capabilities", "threshold", "metrics", "evaluation")}, indent=2))


if __name__ == "__main__":
    main()
