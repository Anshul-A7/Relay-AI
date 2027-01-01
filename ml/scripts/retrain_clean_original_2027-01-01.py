"""Clean FP32 retraining for both INCLUDE full (263 signs) and demo (30 signs).

Uses the exact same SignModel('lite') architecture and islml.package.package() format
so Relay's server loads models/current and models/full with zero schema changes.
Selects best checkpoint strictly by held-out val isolated_top1; evaluates test ONCE at the end.
"""
from __future__ import annotations

import json
import pathlib
import time
from functools import partial

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from islml.data import records as R
from islml.data.dataset import SignDataset, collate
from islml.model import SignModel, parameter_count, preset
from islml.package import package
from islml.train import evaluate, to_device

ROOT = pathlib.Path(r"C:\Relay")
CACHE = ROOT / "data" / "cache"
INCLUDE = ROOT / "data" / "include" / "manifest.jsonl"
RUNS = ROOT / "models" / "runs"


def only_labels(src: pathlib.Path, labels: list[str], dst: pathlib.Path) -> pathlib.Path:
    wanted = set(labels)
    dst.parent.mkdir(parents=True, exist_ok=True)
    R.write(dst, [r for r in R.read(src) if r.label in wanted])
    return dst


def train_clean(
    name: str,
    manifest: pathlib.Path,
    out: pathlib.Path,
    labels: list[str] | None,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    label_smoothing: float,
    ctc_weight: float,
    init_ckpt: pathlib.Path | None = None,
) -> pathlib.Path:
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = R.read(manifest)
    if labels:
        wanted = set(labels)
        records = [r for r in records if r.label in wanted]

    glosses = sorted({r.label for r in records if r.split == "train" and r.label})
    cfg = preset("lite", len(glosses), 0)

    train_ds = SignDataset([r for r in records if r.split == "train"], CACHE, cfg.body_size, cfg.part_size, glosses, None, True, 0.0)
    val_ds = SignDataset([r for r in records if r.split == "val"], CACHE, cfg.body_size, cfg.part_size, glosses, None, False, 0.0)
    test_ds = SignDataset([r for r in records if r.split == "test"], CACHE, cfg.body_size, cfg.part_size, glosses, None, False, 0.0)

    train_loader = DataLoader(train_ds, batch_size, shuffle=True, collate_fn=partial(collate, max_text=cfg.max_text_len), pin_memory=dev.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size, shuffle=False, collate_fn=partial(collate, max_text=cfg.max_text_len), pin_memory=dev.type == "cuda")

    model = SignModel(cfg).to(dev)
    if init_ckpt and init_ckpt.is_file():
        src_sd = torch.load(init_ckpt, map_location="cpu", weights_only=True)["model"]
        tgt_sd = model.state_dict()
        kept = {k: v for k, v in src_sd.items() if k in tgt_sd and tgt_sd[k].shape == v.shape}
        model.load_state_dict(kept, strict=False)
        print(f"[{name}] initialised {len(kept)}/{len(tgt_sd)} tensors from {init_ckpt}", flush=True)

    print(f"[{name}] {parameter_count(model)/1e6:.2f}M params | {len(glosses)} signs | train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} | epochs={epochs} bs={batch_size} lr={lr}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(train_loader)))

    out.mkdir(parents=True, exist_ok=True)
    best_path = out / "best.pt"
    best_top1 = -1.0
    best_top5 = -1.0
    best_epoch = 0
    t0 = time.monotonic()

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = to_device(batch, dev)
            opt.zero_grad(set_to_none=True)
            mem, pad = model.encode(batch)
            ce = F.cross_entropy(model.classify(mem, pad), batch["cls"], label_smoothing=label_smoothing)
            loss = ce
            if ctc_weight > 0.0:
                lens = (~pad).sum(1)
                logp = model.ctc_head(mem).float().log_softmax(-1).transpose(0, 1)
                tgts = torch.tensor([g for seq in batch["ctc"] for g in seq], device=mem.device)
                sz = torch.tensor([len(seq) for seq in batch["ctc"]], device=mem.device)
                loss = loss + ctc_weight * F.ctc_loss(logp, tgts, lens, sz, zero_infinity=True)
            if not torch.isfinite(loss):
                raise RuntimeError(f"[{name}] non-finite loss at epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += float(loss.detach())

        if ep % 5 == 0 or ep == 1 or ep == epochs:
            ev = evaluate(model, val_loader, dev, glosses, None)
            t1 = ev["isolated_top1"]
            t5 = ev["isolated_top5"]
            mac = ev["macro_accuracy"]
            marker = ""
            if t1 > best_top1 or (t1 == best_top1 and t5 > best_top5):
                best_top1, best_top5, best_epoch = t1, t5, ep
                torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "glosses": glosses, "lane": "research"}, best_path)
                marker = "  <-- BEST"
            print(f"[{name}] ep={ep:3d}/{epochs} loss={total_loss/len(train_loader):.3f} val_top1={t1*100:5.1f}% val_top5={t5*100:5.1f}% macro={mac*100:5.1f}%{marker}", flush=True)

    print(f"[{name}] DONE in {time.monotonic()-t0:.1f}s | best_epoch={best_epoch} val_top1={best_top1*100:.1f}% val_top5={best_top5*100:.1f}%", flush=True)
    return best_path


def main() -> None:
    started = time.monotonic()
    demo_file = ROOT / "config" / "demo_signs.txt"
    demo_labels = [l.strip().lower() for l in demo_file.read_text("utf-8").splitlines() if l.strip() and not l.startswith("#")]

    # 1. Full 263-sign INCLUDE model (FP32, clean CE + light CTC for gloss head compatibility)
    full_best = train_clean(
        name="full-263",
        manifest=INCLUDE,
        out=RUNS / "full_clean",
        labels=None,
        epochs=100,
        batch_size=32,
        lr=3e-4,
        weight_decay=0.01,
        label_smoothing=0.05,
        ctc_weight=0.05,
    )
    print("\n=== Packaging models/full ===", flush=True)
    full_report = package(full_best, [INCLUDE], CACHE, ROOT / "models" / "full", "relay-full", "1.1", device="cpu")
    print("FULL TEST:", json.dumps(full_report["metrics"], indent=2), flush=True)

    # 2. Demo 30-sign model (fine-tuned from clean full-263 backbone!)
    demo_best = train_clean(
        name="demo-30",
        manifest=INCLUDE,
        out=RUNS / "demo_clean",
        labels=demo_labels,
        epochs=80,
        batch_size=32,
        lr=3e-4,
        weight_decay=0.01,
        label_smoothing=0.05,
        ctc_weight=0.05,
        init_ckpt=full_best,
    )
    demo_manifest = only_labels(INCLUDE, demo_labels, RUNS / "demo_clean" / "include.jsonl")
    print("\n=== Packaging models/current ===", flush=True)
    demo_report = package(demo_best, [demo_manifest], CACHE, ROOT / "models" / "current", "relay-demo", "1.1", device="cpu")
    print("DEMO TEST:", json.dumps(demo_report["metrics"], indent=2), flush=True)

    summary = {
        "minutes": round((time.monotonic() - started) / 60, 1),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "none",
        "recipe": "FP32 AdamW (lr=3e-4, wd=0.01, bs=32, cosine, ce+0.05*ctc, label_smoothing=0.05, aug=True)",
        "metrics": {
            "full": full_report["metrics"],
            "demo": demo_report["metrics"],
        },
    }
    (ROOT / "models" / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ALL CLEAN RETRAINING DONE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
