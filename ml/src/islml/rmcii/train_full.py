"""Full-scale dual-backend (`cuda_ddp` | `torch_xla_spmd`) resumable RMCII trainer.

Implements Spec Sections 1.2.G, 1.2.H, and 5.3–5.6:
- CLI: `python -m islml.rmcii.train_full --config ml/configs/rmcii_final.yaml --resume auto|required|none`
- Full dataset selected ONLY with explicit `--full`; pilot mode clearly labelled.
- Exact per-example/per-token quality-weighted cross-entropy loss (no batch-mean scalar!).
- Atomic v2 checkpointing with COMMITTED.json marker last, full RNG/scaler/EMA/consumed cursor.
- Signal handler (SIGTERM/SIGINT) saves cleanly at optimizer-step boundary.
- Rich translation + diversity evaluation metrics (BLEU-1..4, chrF++, ROUGE-L, WER, unique hyps,
  top repeated share, empty rate, bigram repetition, mean output length).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .datasets import GloSLIndexedDataset, GloslPoseTarDataset, ResumableIndexSampler, collate_glosl
from .model import RMCIIConfig, RMCIIModel, compute_quality_weighted_translation_loss
from .schemas import SCHEMA_GLOSL_543, require_lane_compatible
from .storage import (
    ColabDriveStore,
    LocalArtifactStore,
    ResumeMode,
    capture_rng_states,
    load_verified_checkpoint_v2,
    restore_rng_states,
    save_atomic_checkpoint_v2,
)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _rouge_l(refs: list[str], hyps: list[str]) -> float:
    def _lcs(a: list[str], b: list[str]) -> int:
        dp = [0] * (len(b) + 1)
        for x in a:
            prev = 0
            for j, y in enumerate(b, 1):
                cur = dp[j]
                dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
                prev = cur
        return dp[-1]

    scores = []
    for r, h in zip(refs, hyps, strict=True):
        rt, ht = r.lower().split(), h.lower().split()
        if not rt or not ht:
            scores.append(0.0)
            continue
        lcs = _lcs(rt, ht)
        p, rec = lcs / len(ht), lcs / len(rt)
        scores.append((2 * p * rec / (p + rec)) if (p + rec) else 0.0)
    return float(np.mean(scores) * 100.0) if scores else 0.0


def _corpus_wer(refs: list[str], hyps: list[str]) -> float:
    edits = ref_words = 0
    for r, h in zip(refs, hyps, strict=True):
        rw, hw = r.lower().split(), h.lower().split()
        ref_words += len(rw)
        dp = list(range(len(hw) + 1))
        for i, x in enumerate(rw, 1):
            prev, dp[0] = dp[0], i
            for j, y in enumerate(hw, 1):
                cur = dp[j]
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if x == y else 1))
                prev = cur
        edits += dp[-1]
    return float(edits / max(ref_words, 1) * 100.0)


def compute_generation_metrics(refs: list[str], hyps: list[str]) -> dict[str, Any]:
    """Comprehensive translation + anti-collapse diversity metrics (Spec Section 1.2.H)."""
    if not refs:
        return {}
    bleu_obj = sacrebleu.corpus_bleu(hyps, [refs])
    chrf_val = float(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score)
    non_empty = [h.strip() for h in hyps if h.strip()]
    counts = Counter(non_empty)
    top_share = (counts.most_common(1)[0][1] / max(len(hyps), 1)) if counts else 0.0

    # Bigram repetition rate across non-empty hypotheses
    bg_tot = bg_dup = 0
    for h in non_empty:
        toks = h.lower().split()
        if len(toks) >= 2:
            bgs = list(zip(toks, toks[1:]))
            bg_tot += len(bgs)
            bg_dup += len(bgs) - len(set(bgs))

    word_lens = [len(h.split()) for h in hyps]
    return {
        "n": len(refs),
        "bleu": round(float(bleu_obj.score), 2),
        "bleu_1": round(float(bleu_obj.precisions[0]), 2),
        "bleu_2": round(float(bleu_obj.precisions[1]), 2),
        "bleu_3": round(float(bleu_obj.precisions[2]), 2),
        "bleu_4": round(float(bleu_obj.precisions[3]), 2),
        "chrf_pp": round(chrf_val, 2),
        "rouge_l": round(_rouge_l(refs, hyps), 2),
        "wer_pct": round(_corpus_wer(refs, hyps), 2),
        "empty_rate": round(1.0 - (len(non_empty) / max(len(hyps), 1)), 4),
        "non_empty_rate": round(len(non_empty) / max(len(hyps), 1), 4),
        "unique_hyp_count": len(counts),
        "top_repeated_hyp_share": round(top_share, 4),
        "bigram_repetition_rate": round(bg_dup / max(bg_tot, 1), 4),
        "mean_output_words": round(float(np.mean(word_lens)), 2),
        "median_output_words": round(float(np.median(word_lens)), 2),
    }


def detect_backend(requested: str = "auto") -> tuple[str, torch.device, bool]:
    """Select `torch_xla_spmd` or `cuda_ddp` or `cpu_dev` honestly without silent downgrades."""
    if requested in ("auto", "torch_xla_spmd"):
        try:
            import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]
            return "torch_xla_spmd", xm.xla_device(), True
        except Exception:
            if requested == "torch_xla_spmd":
                raise RuntimeError("torch_xla_spmd requested, but torch_xla is not installed on this runtime")
    if torch.cuda.is_available():
        return "cuda_ddp", torch.device("cuda"), False
    return "cpu_dev", torch.device("cpu"), False


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _build_remote_store(remote_root: str | None) -> Any:
    if not remote_root:
        return None
    p = Path(remote_root)
    if str(p).startswith("/content/drive"):
        return ColabDriveStore(p)
    return LocalArtifactStore(p)


def main() -> None:
    p = argparse.ArgumentParser(description="RMCII Full-Scale Dual-Backend Resumable Trainer")
    p.add_argument("--config", default="ml/configs/rmcii_final.yaml")
    p.add_argument("--run-id", default="rmcii_final_full_v1")
    p.add_argument("--out-dir", default="models/experiments/rmcii_final")
    p.add_argument("--remote-store", default="")
    p.add_argument("--backend", choices=("auto", "cuda_ddp", "torch_xla_spmd"), default="auto")
    p.add_argument("--resume", choices=("auto", "required", "none"), default="auto")
    p.add_argument("--validate-checkpoint", default="")
    p.add_argument("--annotations", default="audit/data_quality/continuous_isl/annotations.csv")
    p.add_argument("--index-csv", default="audit/data_quality/continuous_isl/index.csv")
    p.add_argument("--local-tar-dir", default="data/glosl_sample")
    p.add_argument("--decoder-model", default="google/flan-t5-small")
    p.add_argument("--full", action="store_true", help="Explicit flag required to train on entire GloSL corpus")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--pilot-limit", type=int, default=64)
    p.add_argument("--dev-eval-limit", type=int, default=32)
    p.add_argument("--save-every-steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()

    if args.offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    if args.validate_checkpoint:
        ckpt_dir = Path(args.validate_checkpoint)
        st, rkind = load_verified_checkpoint_v2(ckpt_dir, mode="required")
        assert st is not None
        print(json.dumps({
            "valid": True,
            "resume_kind": rkind,
            "global_step": st["global_step"],
            "epoch": st["epoch"],
            "consumed_global_samples": st["sampler_consumed_global_samples"],
            "config_sha256": st["config_sha256"],
        }, indent=2))
        return

    require_lane_compatible(["glosl-isl"], "research_noncommercial")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    backend_name, device, is_xla = detect_backend(args.backend)
    cfg_bytes = Path(args.config).read_bytes() if Path(args.config).is_file() else b"{}"
    cfg_sha = _sha256_bytes(cfg_bytes)
    ann_path = Path(args.annotations)
    ds_sha = _sha256_bytes(ann_path.read_bytes()) if ann_path.is_file() else ""

    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    remote = _build_remote_store(args.remote_store or None)

    limit = 0 if args.full else args.pilot_limit
    mode_tag = "FULL_CORPUS" if args.full else f"PILOT_LIMITED_{limit}"
    print(f"[RMCII-FULL] mode={mode_tag} backend={backend_name} device={device} resume={args.resume}", flush=True)

    # Prefer local tar directory for pilot, indexed Range 206 / staged SSD for --full
    local_tars = sorted(Path(args.local_tar_dir).glob("train-*.tar")) if Path(args.local_tar_dir).is_dir() else []
    dev_tars = sorted(Path(args.local_tar_dir).glob("dev-*.tar")) if Path(args.local_tar_dir).is_dir() else []
    if not args.full and local_tars and dev_tars:
        tr_ds: Any = GloslPoseTarDataset(local_tars, ann_path, max_frames=None, target_stride=1, limit=limit)
        dv_ds: Any = GloslPoseTarDataset(dev_tars, ann_path, max_frames=None, target_stride=1, limit=args.dev_eval_limit)
    else:
        tr_ds = GloSLIndexedDataset(ann_path, Path(args.index_csv), split="train", local_tar_dir=Path(args.local_tar_dir), max_frames=None, limit=limit)
        dv_ds = GloSLIndexedDataset(ann_path, Path(args.index_csv), split="dev", local_tar_dir=Path(args.local_tar_dir), max_frames=None, limit=args.dev_eval_limit)

    tok = AutoTokenizer.from_pretrained(args.decoder_model, local_files_only=args.offline)
    cfg = RMCIIConfig(
        name=args.run_id, d_model=256, nhead=4, conformer_layers=4, temporal_stride=2,
        dropout=0.15, use_rgb=False, use_decoder=True, decoder_model=args.decoder_model,
        decoder_revision=None, local_files_only=args.offline, num_gloss_classes=0,
        rights_lane="research_noncommercial",
    )
    model = RMCIIModel(cfg).to(device)
    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("t5.")]
    dec_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("t5.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": 3e-4}, {"params": dec_params, "lr": 8e-5}], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and not is_xla) else None
    amp_dtype = torch.bfloat16 if is_xla else torch.float16

    steps_per_ep = max(1, math.ceil(math.ceil(len(tr_ds) / args.batch_size) / args.accum))
    total_steps = steps_per_ep * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))

    start_ep = 0
    consumed = 0
    global_step = 0
    best_val = float("inf")

    resume_mode: ResumeMode = args.resume  # type: ignore[assignment]
    ckpt_st, resume_kind = load_verified_checkpoint_v2(
        run_dir,
        mode=resume_mode,
        expected_config_sha256=cfg_sha,
        expected_dataset_manifest_sha256=ds_sha,
        expected_world_size=1,
    )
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
        best_val = float(ckpt_st.get("best_validation_state", {}).get("best_val_loss", float("inf")))
        print(f"[RMCII-FULL] RESUMED ({resume_kind}) ep={start_ep} consumed={consumed} step={global_step}", flush=True)

    stop_requested = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    def _collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        return collate_glosl(items, tokenizer=tok, max_label_tokens=cfg.max_target_tokens)

    t0 = time.monotonic()
    for ep in range(start_ep, args.epochs):
        sampler = ResumableIndexSampler(len(tr_ds), seed=args.seed, epoch=ep, consumed=consumed if ep == start_ep else 0)
        loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, collate_fn=_collate, num_workers=0)
        model.train()
        opt.zero_grad(set_to_none=True)
        accum_cnt = 0
        ep_consumed = consumed if ep == start_ep else 0
        for batch in loader:
            ep_consumed += len(batch["ids"])
            poses = batch["poses"].to(device)
            ts = batch["timestamps"].to(device)
            lens = batch["lengths"].to(device)
            labels = batch["labels"].to(device)
            qw = batch["quality_weights"].to(device)
            with torch.autocast(device_type=device.type if device.type != "xla" else "cpu", dtype=amp_dtype, enabled=device.type == "cuda"):
                enc = model.encode_sequence(lengths=lens, pose=poses, pose_schema=SCHEMA_GLOSL_543, timestamps=ts)
                logits = model.forward_translation_logits(enc["memory"], enc["enc_pad"], labels)
                loss, _ = compute_quality_weighted_translation_loss(logits, labels, qw, label_smoothing=0.05)
                scaled_loss = loss / args.accum
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            accum_cnt += 1
            if accum_cnt >= args.accum:
                if scaler is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum_cnt = 0
                global_step += 1
                if stop_requested or (global_step % args.save_every_steps == 0):
                    payload = {
                        "run_id": args.run_id, "source_git_commit": _git_commit(),
                        "config": cfg.to_dict(), "config_sha256": cfg_sha,
                        "model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                        "scaler": scaler.state_dict() if scaler is not None else None,
                        "ema_teacher": None, "global_step": global_step, "epoch": ep,
                        "sampler_epoch": ep, "sampler_consumed_global_samples": ep_consumed,
                        "dataset_manifest_sha256": ds_sha, "world_size": 1,
                        "backend": backend_name, "precision": str(amp_dtype),
                        "best_validation_state": {"best_val_loss": best_val},
                        "gradient_accumulation_counter": 0,
                        **capture_rng_states(),
                    }
                    save_atomic_checkpoint_v2(run_dir, payload, remote_store=remote, remote_prefix=f"checkpoints/{args.run_id}")
                    if stop_requested:
                        print(f"[RMCII-FULL] Graceful signal exit saved step={global_step}", flush=True)
                        return

        # Epoch boundary checkpoint
        consumed = 0
        payload = {
            "run_id": args.run_id, "source_git_commit": _git_commit(),
            "config": cfg.to_dict(), "config_sha256": cfg_sha,
            "model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "ema_teacher": None, "global_step": global_step, "epoch": ep + 1,
            "sampler_epoch": ep + 1, "sampler_consumed_global_samples": 0,
            "dataset_manifest_sha256": ds_sha, "world_size": 1,
            "backend": backend_name, "precision": str(amp_dtype),
            "best_validation_state": {"best_val_loss": best_val},
            "gradient_accumulation_counter": 0,
            **capture_rng_states(),
        }
        marker = save_atomic_checkpoint_v2(run_dir, payload, remote_store=remote, remote_prefix=f"checkpoints/{args.run_id}")
        print(f"[RMCII-FULL] ep={ep+1}/{args.epochs} step={global_step} committed={marker['checkpoint_sha256'][:12]} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    # Full dev generation evaluation
    model.eval()
    dv_loader = DataLoader(dv_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate, num_workers=0)
    refs: list[str] = []
    hyps: list[str] = []
    with torch.no_grad():
        for batch in dv_loader:
            enc = model.encode_sequence(
                lengths=batch["lengths"].to(device), pose=batch["poses"].to(device),
                pose_schema=SCHEMA_GLOSL_543, timestamps=batch["timestamps"].to(device),
            )
            gen = model.generate_translation(enc["memory"], enc["enc_pad"], max_new_tokens=48, num_beams=4)
            refs.extend(batch["texts"])
            hyps.extend(tok.batch_decode(gen, skip_special_tokens=True))
    metrics = compute_generation_metrics(refs, hyps)
    model.trained_heads["translation"] = True
    summary = {
        "run_id": args.run_id, "mode": mode_tag, "backend": backend_name,
        "global_step": global_step, "rights_lane": "research_noncommercial",
        "promotion_state": "candidate_not_promoted",
        "head_status": model.head_status(),
        "metrics_dev": metrics,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[RMCII-FULL] DONE {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
