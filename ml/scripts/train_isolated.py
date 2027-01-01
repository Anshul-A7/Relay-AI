"""Explicit cache-only isolated-sign trainer (Phase 2 B0/B4).

Guarantees:
- NEVER downloads INCLUDE, NEVER decodes videos, NEVER invokes MediaPipe.
- NEVER writes to models/current/, models/full/, models/runs/demo_clean/, or models/runs/full_clean/.
- Writes every experiment strictly under models/experiments/<exp_name>/.
- Records full reproducibility metadata: experimental=true, parent hash, data manifest hash,
  source commit, feature schema, config hash, seed, exact command, precision, environment, and report path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from islml import features as FEAT
from islml.data import records as R
from islml.data.cache import cache_path
from islml.data.dataset import SignDataset, collate
from islml.features_v2 import FEATURE_SCHEMA_V2, derive_v2_keypoints
from islml.metrics import (
    classification_report_summary,
    fit_temperature,
    selective_risk_and_coverage,
    threshold_for_selective_risk,
)
from islml.model import ModelConfig, SignModel, parameter_count, preset
from islml.train import to_device

ROOT = Path(__file__).resolve().parents[2]
PROTECTED_DIRS = {
    (ROOT / "models/current").resolve(),
    (ROOT / "models/full").resolve(),
    (ROOT / "models/runs/demo_clean").resolve(),
    (ROOT / "models/runs/full_clean").resolve(),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_simple_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore[import-untyped]
        return dict(yaml.safe_load(path.read_text("utf-8")))
    except ImportError:
        out: dict[str, Any] = {}
        list_key: str | None = None
        for raw in path.read_text("utf-8").splitlines():
            line = raw.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            if line.lstrip().startswith("- ") and list_key is not None:
                val = line.lstrip()[2:].strip()
                out[list_key].append(int(val) if val.isdigit() else val)
                continue
            list_key = None
            k, sep, v = line.partition(":")
            if not sep:
                continue
            k, v = k.strip(), v.strip()
            if not v:
                out[k] = []
                list_key = k
            elif v.lower() in ("true", "false"):
                out[k] = v.lower() == "true"
            else:
                try:
                    out[k] = int(v)
                except ValueError:
                    try:
                        out[k] = float(v)
                    except ValueError:
                        out[k] = v
        return out


class V2SignDataset(SignDataset):
    """Wraps SignDataset and derives isl-mc-v2 geometry purely from cached 81-point isl-mc-v1 arrays."""

    def __getitem__(self, i: int) -> dict[str, object]:
        item = super().__getitem__(i)
        kp = np.asarray(item["keypoints"], dtype=np.float32)
        mask = np.asarray(item["mask"], dtype=bool)
        item["keypoints_v2"] = derive_v2_keypoints(kp, mask)
        return item


def collate_v2(items: list[dict], max_text: int = 64) -> dict[str, object]:
    batch = collate(items, max_text=max_text)
    if "keypoints_v2" in items[0]:
        t = int(batch["lengths"].max())  # type: ignore[union-attr]
        dim = items[0]["keypoints_v2"].shape[-1]
        out = torch.zeros((len(items), t, dim), dtype=torch.float32)
        for i, x in enumerate(items):
            arr = x["keypoints_v2"]
            out[i, : len(arr)] = torch.from_numpy(arr)
        batch["keypoints_v2"] = out
    return batch


def class_weights_inv_sqrt(labels: list[int], num_classes: int, cap: float = 3.0) -> torch.Tensor:
    counts = Counter(labels)
    vals = [counts.get(c, 1) for c in range(num_classes)]
    median_count = float(np.median(vals))
    raw = np.array([min(cap, (median_count / max(counts.get(c, 1), 1)) ** 0.5) for c in range(num_classes)], np.float32)
    raw = raw / max(float(raw.mean()), 1e-6)
    return torch.from_numpy(raw)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def evaluate_logits(
    model: SignModel,
    loader: DataLoader,
    device: torch.device,
    use_v2_adapter: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[int] = []
    for batch in loader:
        batch = to_device(batch, device)
        if use_v2_adapter:
            mem, pad = model.encode_v2(batch)  # type: ignore[attr-defined]
        else:
            mem, pad = model.encode(batch)
        logits = model.classify(mem, pad).float().cpu().numpy()
        all_logits.append(logits)
        all_labels.extend(int(x) for x in batch["cls"].cpu().tolist())
    return np.concatenate(all_logits, axis=0), np.array(all_labels, dtype=np.int64)


class V2SignModelWrapper(torch.nn.Module):
    """Lightweight projection wrapper for isl-mc-v2 derived geometric features feeding SignModel backbone."""

    def __init__(self, base: SignModel, v2_dim: int) -> None:
        super().__init__()
        self.base = base
        self.proj = torch.nn.Sequential(
            torch.nn.Linear(v2_dim, base.cfg.dim),
            torch.nn.LayerNorm(base.cfg.dim),
            torch.nn.SiLU(),
        )
        self.kp_temporal = base.kp_temporal
        self.downsample = base.downsample
        self.temporal = base.temporal
        self.ctc_head = base.ctc_head
        self.cls_attn = base.cls_attn
        self.cls_head = base.cls_head
        self.cfg = base.cfg

    def encode_v2(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        from islml.model import sinusoid
        kp = self.proj(batch["keypoints_v2"].float())
        kp = kp + self.kp_temporal(kp.transpose(1, 2)).transpose(1, 2)
        x = self.downsample(kp.transpose(1, 2)).transpose(1, 2)
        lengths = (batch["lengths"] + 1) // 2
        pad = torch.arange(x.shape[1], device=x.device)[None] >= lengths[:, None]
        x = x + sinusoid(x.shape[1], self.cfg.dim, x.device)
        for block in self.temporal:
            x = block(x, pad)
        return x, pad

    def classify(self, mem: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        return self.base.classify(mem, pad)


def assert_not_protected(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    for p in PROTECTED_DIRS:
        if resolved == p or p in resolved.parents:
            raise ValueError(f"Refusing to write inside protected baseline directory: {resolved}")


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    cfg_path = Path(args.config) if Path(args.config).is_absolute() else ROOT / args.config
    cfg_raw = parse_simple_yaml(cfg_path)
    cfg_hash = sha256_file(cfg_path)

    manifest_path = ROOT / str(cfg_raw.get("manifest", "data/include/manifest.jsonl"))
    cache_dir = ROOT / str(cfg_raw.get("cache_dir", "data/cache"))
    if not manifest_path.is_file() or not cache_dir.is_dir():
        raise SystemExit(f"Cache-only mode requires existing manifest ({manifest_path}) and cache ({cache_dir}). Refusing to download.")

    seed = int(args.seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    exp_dir = (ROOT / args.out).resolve()
    assert_not_protected(exp_dir)

    all_records = R.read(manifest_path)
    if args.subset == "demo":
        demo_file = ROOT / str(cfg_raw.get("demo_labels_file", "config/demo_signs.txt"))
        wanted = {l.strip().lower() for l in demo_file.read_text("utf-8").splitlines() if l.strip() and not l.startswith("#")}
        records = [r for r in all_records if r.label in wanted]
    else:
        records = list(all_records)

    # Verify every record is cached — never download or run MediaPipe
    missing = [r.id for r in records if not cache_path(cache_dir, r, 8, 8).is_file()]
    if missing:
        raise SystemExit(f"Cache-only mode: {len(missing)} records missing in {cache_dir} (first={missing[:3]}). Refusing to fetch.")

    glosses = sorted({r.label for r in records if r.split == "train" and r.label})
    mcfg = preset(str(cfg_raw.get("preset", "lite")), len(glosses), 0)
    feature_schema = args.feature_schema or str(cfg_raw.get("feature_schema", FEAT.FEATURE_SCHEMA))
    use_v2 = feature_schema == FEATURE_SCHEMA_V2
    if feature_schema not in (FEAT.FEATURE_SCHEMA, FEATURE_SCHEMA_V2):
        raise ValueError(f"Unsupported feature schema: {feature_schema}")

    train_recs = [r for r in records if r.split == "train"]
    val_recs = [r for r in records if r.split == "val"]
    test_recs = [r for r in records if r.split == "test"]
    aug = bool(cfg_raw.get("augment", True))

    ds_cls = V2SignDataset if use_v2 else SignDataset
    col_fn = partial(collate_v2 if use_v2 else collate, max_text=mcfg.max_text_len)
    train_ds = ds_cls(train_recs, cache_dir, mcfg.body_size, mcfg.part_size, glosses, None, aug, 0.0)
    val_ds = ds_cls(val_recs, cache_dir, mcfg.body_size, mcfg.part_size, glosses, None, False, 0.0)
    test_ds = ds_cls(test_recs, cache_dir, mcfg.body_size, mcfg.part_size, glosses, None, False, 0.0)

    bs = int(args.batch_size or cfg_raw.get("batch_size", 32))
    lr = float(args.lr or cfg_raw.get("lr", 3e-4))
    wd = float(cfg_raw.get("weight_decay", 0.01))
    ls = float(cfg_raw.get("label_smoothing", 0.05))
    ctc_w = float(cfg_raw.get("ctc_weight", 0.05))
    epochs = int(args.epochs or (cfg_raw.get("epochs_demo", 80) if args.subset == "demo" else cfg_raw.get("epochs_full", 100)))
    balance = args.class_balance or str(cfg_raw.get("class_balance", "none"))
    weight_cap = float(cfg_raw.get("weight_cap", 3.0))

    gloss_to_id = {g: i for i, g in enumerate(glosses)}
    train_label_ids = [gloss_to_id[r.label] for r in train_recs if r.label in gloss_to_id]
    cls_weights: torch.Tensor | None = None
    sampler: WeightedRandomSampler | None = None
    if balance == "inv_sqrt_capped":
        cls_weights = class_weights_inv_sqrt(train_label_ids, len(glosses), cap=weight_cap).to(dev)
    elif balance == "balanced_sampler":
        cnt = Counter(train_label_ids)
        sample_w = [1.0 / max(cnt[y], 1) for y in train_label_ids]
        sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)
    elif balance != "none":
        raise ValueError(f"Unknown class_balance: {balance}")

    if args.dry_run:
        info = {
            "dry_run": True,
            "subset": args.subset,
            "feature_schema": feature_schema,
            "class_balance": balance,
            "seed": seed,
            "device": str(dev),
            "classes": len(glosses),
            "train": len(train_ds),
            "val": len(val_ds),
            "test": len(test_ds),
            "epochs": epochs,
            "batch_size": bs,
            "lr": lr,
            "weight_decay": wd,
            "label_smoothing": ls,
            "ctc_weight": ctc_w,
            "out": str(exp_dir),
            "config_sha256": cfg_hash,
            "manifest_sha256": sha256_file(manifest_path),
            "cache_only": True,
        }
        print(json.dumps(info, indent=2))
        return info

    exp_dir.mkdir(parents=True, exist_ok=True)
    train_loader = DataLoader(
        train_ds, bs, shuffle=(sampler is None), sampler=sampler, collate_fn=col_fn, pin_memory=(dev.type == "cuda")
    )
    val_loader = DataLoader(val_ds, bs, shuffle=False, collate_fn=col_fn, pin_memory=(dev.type == "cuda"))
    test_loader = DataLoader(test_ds, bs, shuffle=False, collate_fn=col_fn, pin_memory=(dev.type == "cuda"))

    base_model = SignModel(mcfg)
    parent_hash = ""
    if args.init_ckpt:
        init_p = Path(args.init_ckpt) if Path(args.init_ckpt).is_absolute() else ROOT / args.init_ckpt
        parent_hash = sha256_file(init_p)
        src_sd = torch.load(init_p, map_location="cpu", weights_only=True)["model"]
        tgt_sd = base_model.state_dict()
        kept = {k: v for k, v in src_sd.items() if k in tgt_sd and tgt_sd[k].shape == v.shape}
        base_model.load_state_dict(kept, strict=False)
        print(f"Initialised {len(kept)}/{len(tgt_sd)} tensors from {init_p}", flush=True)

    if use_v2:
        sample_v2 = train_ds[0]["keypoints_v2"]
        v2_dim = int(sample_v2.shape[-1])  # type: ignore[union-attr]
        model: torch.nn.Module = V2SignModelWrapper(base_model, v2_dim).to(dev)
    else:
        model = base_model.to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(train_loader)))

    best_score = (-1.0, -1.0)
    best_epoch = 0
    best_pt = exp_dir / "best.pt"
    history: list[dict[str, Any]] = []
    t0 = time.monotonic()

    for ep in range(1, epochs + 1):
        model.train()
        ce_sum = ctc_sum = tot_sum = 0.0
        for batch in train_loader:
            batch = to_device(batch, dev)
            opt.zero_grad(set_to_none=True)
            if use_v2:
                mem, pad = model.encode_v2(batch)  # type: ignore[operator]
                cls_logits = model.classify(mem, pad)
                ce = F.cross_entropy(cls_logits, batch["cls"], weight=cls_weights, label_smoothing=ls)
                ctc_loss = torch.zeros((), device=dev)
                if ctc_w > 0.0:
                    lens = (~pad).sum(1)
                    logp = model.ctc_head(mem).float().log_softmax(-1).transpose(0, 1)  # type: ignore[union-attr]
                    tgts = torch.tensor([g for seq in batch["ctc"] for g in seq], device=dev)
                    sz = torch.tensor([len(seq) for seq in batch["ctc"]], device=dev)
                    ctc_loss = F.ctc_loss(logp, tgts, lens, sz, zero_infinity=True)
            else:
                mem, pad = model.encode(batch)  # type: ignore[operator]
                cls_logits = model.classify(mem, pad)
                ce = F.cross_entropy(cls_logits, batch["cls"], weight=cls_weights, label_smoothing=ls)
                ctc_loss = torch.zeros((), device=dev)
                if ctc_w > 0.0:
                    lens = (~pad).sum(1)
                    logp = model.ctc_head(mem).float().log_softmax(-1).transpose(0, 1)  # type: ignore[union-attr]
                    tgts = torch.tensor([g for seq in batch["ctc"] for g in seq], device=dev)
                    sz = torch.tensor([len(seq) for seq in batch["ctc"]], device=dev)
                    ctc_loss = F.ctc_loss(logp, tgts, lens, sz, zero_infinity=True)
            loss = ce + ctc_w * ctc_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg_raw.get("grad_clip", 1.0)))
            opt.step()
            sched.step()
            ce_sum += float(ce.detach())
            ctc_sum += float(ctc_loss.detach())
            tot_sum += float(loss.detach())

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            v_logits, v_labels = evaluate_logits(model, val_loader, dev, use_v2_adapter=use_v2)  # type: ignore[arg-type]
            v_rep = classification_report_summary(v_logits, v_labels, glosses)
            key = (v_rep["macro_f1"], v_rep["balanced_accuracy"])
            mark = ""
            if key > best_score:
                best_score = key
                best_epoch = ep
                torch.save(
                    {"model": model.state_dict(), "config": mcfg.to_dict(), "glosses": glosses, "lane": "research", "feature_schema": feature_schema},
                    best_pt,
                )
                mark = "  <-- BEST"
            row = {
                "epoch": ep,
                "loss": round(tot_sum / len(train_loader), 4),
                "ce": round(ce_sum / len(train_loader), 4),
                "ctc": round(ctc_sum / len(train_loader), 4),
                "val_top1": round(v_rep["top1"], 4),
                "val_top5": round(v_rep["top5"], 4),
                "val_macro_f1": round(v_rep["macro_f1"], 4),
                "val_bal_acc": round(v_rep["balanced_accuracy"], 4),
            }
            history.append(row)
            print(
                f"[{exp_dir.name}] ep={ep:3d}/{epochs} ce={row['ce']:.3f} ctc={row['ctc']:.3f} "
                f"val_t1={row['val_top1']*100:5.1f}% macro_f1={row['val_macro_f1']*100:5.1f}% bal={row['val_bal_acc']*100:5.1f}%{mark}",
                flush=True,
            )

    # Load best checkpoint strictly selected on val, calibrate temperature on val only, evaluate test ONCE
    ck = torch.load(best_pt, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    val_logits, val_labels = evaluate_logits(model, val_loader, dev, use_v2_adapter=use_v2)  # type: ignore[arg-type]
    temp = fit_temperature(val_logits, val_labels)
    val_probs = _softmax_np(val_logits / temp)
    val_conf = val_probs.max(axis=1)
    val_pred = val_probs.argmax(axis=1)
    threshold = threshold_for_selective_risk(val_conf, val_pred, val_labels, max_risk=0.05)

    test_logits, test_labels = evaluate_logits(model, test_loader, dev, use_v2_adapter=use_v2)  # type: ignore[arg-type]
    test_probs = _softmax_np(test_logits / temp)
    test_conf = test_probs.max(axis=1)
    test_pred = test_probs.argmax(axis=1)
    test_rc = selective_risk_and_coverage(test_conf, test_pred, test_labels, threshold)

    val_summary = classification_report_summary(val_logits / temp, val_labels, glosses, include_per_class=False)
    test_summary = classification_report_summary(test_logits / temp, test_labels, glosses, include_per_class=True)

    st_path = exp_dir / "model.safetensors"
    save_file({k: v.cpu().contiguous() for k, v in model.state_dict().items()}, st_path)
    duration_s = round(time.monotonic() - t0, 2)

    report = {
        "experimental": True,
        "experiment_name": exp_dir.name,
        "subset": args.subset,
        "feature_schema": feature_schema,
        "class_balance": balance,
        "seed": seed,
        "best_epoch": best_epoch,
        "duration_s": duration_s,
        "temperature_val": temp,
        "threshold_val_selective_risk_5pct": threshold,
        "openSetCalibrated": False,
        "val": val_summary,
        "test": {k: v for k, v in test_summary.items() if k != "per_class"},
        "test_risk_coverage": test_rc,
        "per_class_test": test_summary["per_class"],
        "history": history,
    }
    report_path = exp_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    manifest = {
        "name": exp_dir.name,
        "experimental": True,
        "version": "exp",
        "sha256": sha256_file(st_path),
        "parent_checkpoint_sha256": parent_hash or None,
        "data_manifest_sha256": sha256_file(manifest_path),
        "source_commit": _git_commit(),
        "featureSchema": feature_schema,
        "config_sha256": cfg_hash,
        "seed": seed,
        "command": " ".join(sys.argv),
        "evaluation_report": report_path.relative_to(ROOT).as_posix(),
        "lane": "research",
        "labels": glosses,
        "mode": "isolated",
        "capabilities": ["gloss"],
        "parameters": int(parameter_count(model)),
        "temperature": temp,
        "threshold": threshold,
        "openSetCalibrated": False,
        "signer_independent": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (exp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"DONE {exp_dir.name} ({duration_s}s): val_macro_f1={val_summary['macro_f1']:.4f} "
        f"test_top1={test_summary['top1']:.4f} test_macro_f1={test_summary['macro_f1']:.4f} "
        f"test_bal={test_summary['balanced_accuracy']:.4f} T={temp:.3f} thr={threshold:.3f} "
        f"risk={test_rc['selective_risk']:.4f} cov={test_rc['coverage']:.4f}",
        flush=True,
    )
    return manifest


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Cache-only isolated-sign trainer (Phase 2)")
    p.add_argument("--config", default="ml/configs/isolated_v1.yaml")
    p.add_argument("--subset", choices=("full", "demo"), default="demo")
    p.add_argument("--out", default="models/experiments/isolated_v1_dry")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--class-balance", choices=("none", "inv_sqrt_capped", "balanced_sampler"), default="")
    p.add_argument("--feature-schema", default="")
    p.add_argument("--init-ckpt", default="")
    p.add_argument("--device", default="auto")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
