"""Stage 1 trainable baseline: INCLUDE isolated-sign recognition on RMCIIModel (81-pt legacy path).

Trains `pose81_enc + fusion + temporal + isolated_head` ONLY on permitted CC-BY-4.0 INCLUDE data
(`data/include/manifest.jsonl` + frozen `data/cache/*.npz`, 262 labels: 2,651 train / 292 val / 709 test).
- Leaves `models/current`, `models/full`, `models/runs/*`, and `models/perception` completely untouched.
- Sets `trained_heads["isolated"] = True` honestly; keeps all other heads `untrained_structural_only`.
- Supports atomic v2 checkpointing (`COMMITTED.json` written LAST), SIGTERM/SIGINT graceful save,
  remote-store persistence, and exact `--resume auto|required|none` recovery.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import signal
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .datasets import IncludeIsolatedDataset, ResumableIndexSampler
from .model import RMCIIConfig, RMCIIModel
from .schemas import SCHEMA_LEGACY_INC81, require_lane_compatible
from .storage import (
    ColabDriveStore,
    LocalArtifactStore,
    ResumeMode,
    capture_rng_states,
    load_verified_checkpoint_v2,
    restore_best_model_v1,
    restore_latest_remote_checkpoint,
    restore_rng_states,
    save_atomic_checkpoint_v2,
    save_best_model_v1,
)


def _collate_include(items: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = torch.tensor([int(x["length"]) for x in items], dtype=torch.long)
    t_max = int(lengths.max())
    poses = torch.zeros((len(items), t_max, 81, 4), dtype=torch.float32)
    timestamps = torch.zeros((len(items), t_max), dtype=torch.float32)
    labels = torch.tensor([int(x["label_idx"]) for x in items], dtype=torch.long)
    for i, x in enumerate(items):
        ln = int(x["length"])
        poses[i, :ln] = x["pose"]
        timestamps[i, :ln] = x["timestamps"]
    return {
        "ids": [x["id"] for x in items],
        "poses": poses,
        "timestamps": timestamps,
        "lengths": lengths,
        "label_idx": labels,
    }


def _augment_pose81(poses: torch.Tensor, lengths: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Light, handedness-preserving geometric jitter (never mirrors!)."""
    out = poses.clone()
    b, _, _, _ = out.shape
    for i in range(b):
        ln = int(lengths[i])
        if ln <= 0:
            continue
        p = out[i, :ln]
        vis = p[..., 3] > 0
        angle = float(rng.uniform(-0.14, 0.14))
        scale = float(rng.uniform(0.88, 1.12))
        c, s = math.cos(angle) * scale, math.sin(angle) * scale
        rot = torch.tensor([[c, -s], [s, c]], dtype=p.dtype, device=p.device)
        xy = p[..., :2] @ rot + torch.tensor(
            [float(rng.uniform(-0.08, 0.08)), float(rng.uniform(-0.08, 0.08))],
            dtype=p.dtype, device=p.device,
        )
        xy = xy + torch.randn_like(xy) * 0.01
        p[..., :2] = torch.where(vis.unsqueeze(-1), xy, torch.zeros_like(xy))
        out[i, :ln] = p
    return out


def _macro_f1(y_true: list[int], y_pred: list[int], num_classes: int) -> float:
    f1s: list[float] = []
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    for c in range(num_classes):
        tp = int(((yt == c) & (yp == c)).sum())
        fp = int(((yt != c) & (yp == c)).sum())
        fn = int(((yt == c) & (yp != c)).sum())
        if tp + fp + fn == 0:
            continue
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def _ece(probs: np.ndarray, y_true: np.ndarray, bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(np.float64)
    ece = 0.0
    n = max(len(y_true), 1)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


@torch.no_grad()
def evaluate_split(
    model: RMCIIModel,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    all_probs: list[np.ndarray] = []
    all_y: list[int] = []
    all_pred: list[int] = []
    top5_ok = 0
    for batch in loader:
        poses = batch["poses"].to(device)
        ts = batch["timestamps"].to(device)
        lens = batch["lengths"].to(device)
        y = batch["label_idx"].to(device)
        amp_ctx = torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
        with amp_ctx:
            enc = model.encode_sequence(lengths=lens, pose=poses, pose_schema=SCHEMA_LEGACY_INC81, timestamps=ts)
            logits = model.forward_heads(enc["memory"], enc["enc_pad"])["isolated_logits"]
            loss = F.cross_entropy(logits.float(), y)
        losses.append(float(loss.detach().cpu()))
        pr = logits.float().softmax(dim=-1).cpu().numpy()
        all_probs.append(pr)
        yi = y.cpu().tolist()
        all_y.extend(yi)
        all_pred.extend(pr.argmax(axis=1).tolist())
        t5 = np.argsort(-pr, axis=1)[:, :5]
        for row, label in zip(t5, yi, strict=True):
            if label in row:
                top5_ok += 1
    probs = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, num_classes), dtype=np.float32)
    y_arr = np.asarray(all_y)
    top1 = float((np.asarray(all_pred) == y_arr).mean()) if len(all_y) else 0.0
    top5 = float(top5_ok / max(len(all_y), 1))
    return {
        "n": len(all_y),
        "loss": round(float(np.mean(losses)) if losses else 0.0, 5),
        "top1": round(top1, 5),
        "top5": round(top5, 5),
        "macro_f1": round(_macro_f1(all_y, all_pred, num_classes), 5),
        "ece": round(_ece(probs, y_arr), 5) if len(all_y) else 0.0,
    }


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _build_remote(root: str) -> Any:
    if not root:
        return None
    p = Path(root)
    return ColabDriveStore(p) if str(p).startswith("/content/drive") else LocalArtifactStore(p)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1 INCLUDE isolated-sign training on RMCIIModel")
    p.add_argument("--manifest", default="data/include/manifest.jsonl")
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--out-dir", default="models/experiments/rmcii_isolated_stage1")
    p.add_argument("--run-id", default="include_inc81_s42")
    p.add_argument("--remote-store", default="")
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--save-every-steps", type=int, default=50)
    p.add_argument("--resume", choices=("auto", "required", "none"), default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    require_lane_compatible(["include"], "research_noncommercial")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mf = Path(args.manifest)
    cache_root = Path(args.cache_dir)
    tr_ds = IncludeIsolatedDataset(mf, cache_root, split="train")
    va_ds = IncludeIsolatedDataset(mf, cache_root, split="val", label_to_idx=tr_ds.label_to_idx)
    te_ds = IncludeIsolatedDataset(mf, cache_root, split="test", label_to_idx=tr_ds.label_to_idx)
    num_classes = len(tr_ds.labels)

    cfg = RMCIIConfig(
        name=args.run_id, d_model=args.d_model, nhead=4, conformer_layers=args.layers,
        temporal_stride=2, dropout=0.15, use_rgb=False, use_decoder=False,
        num_isolated_classes=num_classes, pose_schema=SCHEMA_LEGACY_INC81,
        rights_lane="research_noncommercial",
    )
    cfg_sha = _sha256_bytes(json.dumps({"cfg": cfg.to_dict(), "lr": args.lr, "bs": args.batch_size, "ep": args.epochs, "seed": args.seed}, sort_keys=True).encode())
    ds_sha = _sha256_bytes(mf.read_bytes())
    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    remote = _build_remote(args.remote_store)

    model = RMCIIModel(cfg).to(device)
    model.trained_heads["isolated"] = True
    # Only optimize parameters contributing to the legacy 81-point isolated path
    for name, param in model.named_parameters():
        if name.startswith(("pose553_enc.", "pose543_enc.", "activity_head.", "boundary_head.", "spotting_head.", "fingerspell_head.", "non_manual_head.")):
            param.requires_grad = False
    trainable = [pr for pr in model.parameters() if pr.requires_grad]
    n_trainable = sum(pr.numel() for pr in trainable)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.02)
    steps_per_ep = max(1, math.ceil(len(tr_ds) / args.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * steps_per_ep))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    if remote is not None:
        rstep = restore_latest_remote_checkpoint(remote, f"checkpoints/{args.run_id}", run_dir)
        if rstep is not None:
            print(f"[STAGE1-INC81] restored remote checkpoint step={rstep}", flush=True)

    resume_mode: ResumeMode = args.resume  # type: ignore[assignment]
    ckpt_st, rkind = load_verified_checkpoint_v2(
        run_dir, mode=resume_mode,
        expected_config_sha256=cfg_sha,
        expected_dataset_manifest_sha256=ds_sha,
        expected_world_size=1,
    )
    start_ep = 0
    consumed = 0
    global_step = 0
    best_val_top1 = -1.0
    best_val_loss = float("inf")
    if ckpt_st is not None:
        model.load_state_dict(ckpt_st["model"])
        opt.load_state_dict(ckpt_st["optimizer"])
        sched.load_state_dict(ckpt_st["scheduler"])
        if scaler is not None and ckpt_st.get("scaler"):
            scaler.load_state_dict(ckpt_st["scaler"])
        restore_rng_states(ckpt_st)
        start_ep = int(ckpt_st["epoch"])
        consumed = int(ckpt_st["sampler_consumed_global_samples"])
        global_step = int(ckpt_st["global_step"])
        bvs = ckpt_st.get("best_validation_state", {})
        best_val_top1 = float(bvs.get("best_val_top1", -1.0))
        best_val_loss = float(bvs.get("best_val_loss", float("inf")))
        print(f"[STAGE1-INC81] RESUMED ({rkind}) ep={start_ep} consumed={consumed} step={global_step} best_val_top1={best_val_top1:.4f}", flush=True)

    stop_requested = False

    def _sig(_s: int, _f: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate_include)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate_include)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    history: list[dict[str, Any]] = []
    print(f"[STAGE1-INC81] device={device} trainable_params={n_trainable:,} classes={num_classes} train={len(tr_ds)} val={len(va_ds)} test={len(te_ds)}", flush=True)

    for ep in range(start_ep, args.epochs):
        ep_cursor = consumed if ep == start_ep else 0
        sampler = ResumableIndexSampler(len(tr_ds), seed=args.seed, epoch=ep, consumed=ep_cursor)
        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, collate_fn=_collate_include)
        model.train()
        ep_consumed = ep_cursor
        tr_losses: list[float] = []
        for batch in tr_loader:
            poses = _augment_pose81(batch["poses"].to(device), batch["lengths"].to(device), rng)
            ts = batch["timestamps"].to(device)
            lens = batch["lengths"].to(device)
            y = batch["label_idx"].to(device)
            ep_consumed += len(batch["ids"])
            opt.zero_grad(set_to_none=True)
            amp_ctx = torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
            with amp_ctx:
                enc = model.encode_sequence(lengths=lens, pose=poses, pose_schema=SCHEMA_LEGACY_INC81, timestamps=ts)
                logits = model.forward_heads(enc["memory"], enc["enc_pad"])["isolated_logits"]
                loss = F.cross_entropy(logits.float(), y, label_smoothing=0.1)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
            sched.step()
            tr_losses.append(float(loss.detach().cpu()))
            global_step += 1

            if stop_requested or (global_step % args.save_every_steps == 0):
                payload = {
                    "run_id": args.run_id, "config": cfg.to_dict(), "config_sha256": cfg_sha,
                    "dataset_manifest_sha256": ds_sha, "model": model.state_dict(),
                    "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                    "global_step": global_step, "epoch": ep, "sampler_epoch": ep,
                    "sampler_consumed_global_samples": ep_consumed, "world_size": 1,
                    "backend": "cuda_single" if device.type == "cuda" else "cpu_dev",
                    "best_validation_state": {"best_val_top1": best_val_top1, "best_val_loss": best_val_loss},
                    **capture_rng_states(),
                }
                save_atomic_checkpoint_v2(
                    run_dir, payload,
                    remote_store=remote, remote_prefix=f"checkpoints/{args.run_id}" if remote is not None else None,
                )
                if stop_requested and ep_consumed < len(tr_ds):
                    print(f"[STAGE1-INC81] Graceful mid-epoch save step={global_step} consumed={ep_consumed}/{len(tr_ds)}", flush=True)
                    return

        val_m = evaluate_split(model, va_loader, device, num_classes)
        tr_loss = float(np.mean(tr_losses)) if tr_losses else 0.0
        history.append({"epoch": ep + 1, "train_loss": round(tr_loss, 5), **val_m})
        improved = (val_m["top1"] > best_val_top1) or (val_m["top1"] == best_val_top1 and val_m["loss"] < best_val_loss)
        if improved:
            best_val_top1 = val_m["top1"]
            best_val_loss = val_m["loss"]
            save_best_model_v1(
                run_dir, model.state_dict(), epoch=ep + 1, validation_loss=val_m["loss"],
                remote_store=remote, remote_prefix=f"checkpoints/{args.run_id}" if remote is not None else None,
            )
        consumed = 0
        payload = {
            "run_id": args.run_id, "config": cfg.to_dict(), "config_sha256": cfg_sha,
            "dataset_manifest_sha256": ds_sha, "model": model.state_dict(),
            "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "global_step": global_step, "epoch": ep + 1, "sampler_epoch": ep + 1,
            "sampler_consumed_global_samples": 0, "world_size": 1,
            "backend": "cuda_single" if device.type == "cuda" else "cpu_dev",
            "best_validation_state": {"best_val_top1": best_val_top1, "best_val_loss": best_val_loss},
            **capture_rng_states(),
        }
        save_atomic_checkpoint_v2(
            run_dir, payload,
            remote_store=remote, remote_prefix=f"checkpoints/{args.run_id}" if remote is not None else None,
        )
        print(f"[STAGE1-INC81] ep={ep+1:02d}/{args.epochs} step={global_step} tr_loss={tr_loss:.4f} val_loss={val_m['loss']:.4f} val_top1={val_m['top1']:.4f} val_top5={val_m['top5']:.4f} val_f1={val_m['macro_f1']:.4f} best={improved}", flush=True)
        if stop_requested:
            print(f"[STAGE1-INC81] Graceful epoch-boundary stop saved ep={ep+1}", flush=True)
            return

    elapsed = time.monotonic() - t0
    best_st = restore_best_model_v1(run_dir, remote_store=remote, remote_prefix=f"checkpoints/{args.run_id}" if remote is not None else None)
    assert best_st is not None, "Missing best model checkpoint after training!"
    model.load_state_dict(best_st["model"])
    test_m = evaluate_split(model, te_loader, device, num_classes)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device.type == "cuda" else 0.0

    summary = {
        "run_id": args.run_id,
        "stage": "stage1_include_isolated_inc81",
        "dataset": "INCLUDE (CC-BY-4.0)",
        "schema": SCHEMA_LEGACY_INC81,
        "rights_lane": "research_noncommercial",
        "promotion_state": "candidate_not_promoted",
        "signer_independent": False,
        "device": str(device),
        "trainable_params": n_trainable,
        "epochs": args.epochs,
        "global_step": global_step,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mb": peak_vram_mb,
        "best_model_epoch": int(best_st["epoch"]),
        "best_val_top1": best_val_top1,
        "test_metrics": test_m,
        "head_status": model.head_status(),
        "history": history,
    }
    (run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "labels.json").write_text(json.dumps(tr_ds.labels, indent=2), encoding="utf-8")
    print(f"[STAGE1-INC81] DONE {json.dumps({k: v for k, v in summary.items() if k != 'history'})}", flush=True)


if __name__ == "__main__":
    main()
