"""Resumable RMCII real-data training & evaluation on GloSL pose shards + pretrained FLAN-T5.

Strictly writes candidate checkpoints to models/experiments/relay_final/ — NEVER touches
models/current/ or models/full/. Enforces rights lane research_noncommercial.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import logging
logging.getLogger("kernels").setLevel(logging.ERROR)
logging.getLogger("kernels._internals.hf_hub").setLevel(logging.ERROR)

import numpy as np
import sacrebleu
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from islml.rmcii import RMCIIConfig, RMCIIModel, SCHEMA_GLOSL_543, require_lane_compatible
from islml.rmcii.datasets import GloslPoseTarDataset, collate_glosl, decode_pose_bytes
from islml.rmcii.schemas import QUALITY_WEIGHTS

ROOT = Path(__file__).resolve().parents[2]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def audit_real_tar(tar_path: Path, annotations_csv: Path, max_inspect: int = 100) -> dict[str, Any]:
    import tarfile
    nan_clips = inf_clips = ok_clips = 0
    shapes: dict[int, int] = {}
    confs: list[float] = []
    frames: list[int] = []
    err_samples: list[str] = []
    with tarfile.open(tar_path, "r") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".pose")]
        total_members = len(members)
        for m in members[:max_inspect]:
            try:
                raw = tf.extractfile(m).read()  # type: ignore[union-attr]
                arr, meta = decode_pose_bytes(raw, max_frames=256, target_stride=1)
                if np.isnan(arr).any():
                    nan_clips += 1
                if np.isinf(arr).any():
                    inf_clips += 1
                shapes[meta["num_points"]] = shapes.get(meta["num_points"], 0) + 1
                confs.append(meta["mean_conf"])
                frames.append(meta["raw_frames"])
                ok_clips += 1
            except Exception as exc:
                if len(err_samples) < 5:
                    err_samples.append(f"{m.name}: {exc}")
    return {
        "tar": tar_path.name,
        "tar_bytes": tar_path.stat().st_size,
        "tar_sha256": _sha256(tar_path),
        "total_pose_members": total_members,
        "inspected": min(max_inspect, total_members),
        "decoded_ok": ok_clips,
        "nan_after_norm": nan_clips,
        "inf_after_norm": inf_clips,
        "point_count_histogram": shapes,
        "mean_conf_avg": round(float(np.mean(confs)), 4) if confs else 0.0,
        "raw_frames_median": float(np.median(frames)) if frames else 0.0,
        "raw_frames_p95": float(np.percentile(frames, 95)) if frames else 0.0,
        "decode_errors": err_samples,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-tar", default="data/glosl_sample/train-00000.tar")
    p.add_argument("--dev-tar", default="data/glosl_sample/dev-00000.tar")
    p.add_argument("--annotations", default="audit/data_quality/continuous_isl/annotations.csv")
    p.add_argument("--out", default="models/experiments/relay_final/rmcii_glosl_flant5_small_v2")
    p.add_argument("--decoder-model", default="google/flan-t5-small")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--decoder-lr", type=float, default=1e-4)
    p.add_argument("--warmup-frac", type=float, default=0.10)
    p.add_argument("--max-frames", type=int, default=128)
    p.add_argument("--min-train-words", type=int, default=3)
    p.add_argument("--train-limit", type=int, default=1200)
    p.add_argument("--dev-limit", type=int, default=160)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    require_lane_compatible(["glosl-isl"], "research_noncommercial")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)

    train_tar = ROOT / args.train_tar
    dev_tar = ROOT / args.dev_tar
    ann_csv = ROOT / args.annotations
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Audit real .pose binary shards first (mandatory Gate A check!)
    audit_dir = ROOT / "audit/data_quality/continuous_isl"
    audit_dir.mkdir(parents=True, exist_ok=True)
    shard_audit = {
        "audited_utc": datetime.now(timezone.utc).isoformat(),
        "pinned_revision": "4e73941545f5214a53d224626f277d30db663648",
        "train_shard": audit_real_tar(train_tar, ann_csv, max_inspect=60),
        "dev_shard": audit_real_tar(dev_tar, ann_csv, max_inspect=60),
    }
    (audit_dir / "pose_shard_audit.json").write_text(json.dumps(shard_audit, indent=2), encoding="utf-8")
    print("SHARD AUDIT:", json.dumps(shard_audit, indent=2), flush=True)

    # 2. Load pretrained FLAN-T5 tokenizer & datasets (first-class PoseOnly — zero fake RGB!)
    tokenizer = AutoTokenizer.from_pretrained(args.decoder_model, local_files_only=True)
    tr_ds = GloslPoseTarDataset([train_tar], ann_csv, max_frames=args.max_frames, target_stride=2, limit=args.train_limit)
    if args.min_train_words > 0:
        before_n = len(tr_ds.entries)
        tr_ds.entries = [e for e in tr_ds.entries if len(e[3].split()) >= args.min_train_words and e[4] != "weak_auto"]
        print(f"Filtered train OCR/short noise (<{args.min_train_words}w or weak_auto): {before_n} -> {len(tr_ds.entries)}", flush=True)
    dv_ds = GloslPoseTarDataset([dev_tar], ann_csv, max_frames=args.max_frames, target_stride=2, limit=args.dev_limit)
    tr_tiers: dict[str, int] = {}
    for x in tr_ds.entries:
        tr_tiers[x[4]] = tr_tiers.get(x[4], 0) + 1
    dv_tiers: dict[str, int] = {}
    for x in dv_ds.entries:
        dv_tiers[x[4]] = dv_tiers.get(x[4], 0) + 1
    print(f"Loaded REAL GloSL pose clips: train={len(tr_ds)} ({tr_tiers}) dev={len(dv_ds)} ({dv_tiers}) device={dev}", flush=True)

    def _collate(items):
        return collate_glosl(items, tokenizer=tokenizer, max_label_tokens=40)

    tr_loader = DataLoader(tr_ds, args.batch_size, shuffle=True, collate_fn=_collate, num_workers=0)
    dv_loader = DataLoader(dv_ds, args.batch_size, shuffle=False, collate_fn=_collate, num_workers=0)

    # 3. Build RMCII with pretrained FLAN-T5 decoder (gloss_head omitted because GloSL has 0 gloss!)
    cfg = RMCIIConfig(
        name="rmcii_pose543_flant5_small_v1",
        d_model=256, nhead=4, conformer_layers=4, temporal_stride=2, dropout=0.15,
        use_rgb=False,  # pose-only GloSL lane (RGB pathway tested separately on real INCLUDE MOVs!)
        use_decoder=True, decoder_model=args.decoder_model, decoder_pretrained=True,
        freeze_decoder_embeddings=True,
        num_isolated_classes=262, num_gloss_classes=0,
    )
    model = RMCIIModel(cfg).to(dev)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"RMCII params: total={total_p/1e6:.2f}M trainable={trainable/1e6:.2f}M", flush=True)

    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("t5.")]
    dec_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("t5.")]
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": args.lr},
            {"params": dec_params, "lr": args.decoder_lr},
        ],
        weight_decay=0.01,
    )
    total_steps = max(1, math.ceil(len(tr_loader) / args.accum) * args.epochs)
    warmup_steps = max(1, int(total_steps * args.warmup_frac))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    # Fixed 4 real dev sentences (>=4 words) for live per-epoch generation probes
    probe_idxs = [i for i, e in enumerate(dv_ds.entries) if len(e[3].split()) >= 4][:4]
    probe_batch = collate_glosl([dv_ds[i] for i in probe_idxs], tokenizer=tokenizer, max_label_tokens=40) if probe_idxs else None

    last_pt = out_dir / "last.pt"
    best_pt = out_dir / "best.pt"
    start_ep = 1
    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []

    if args.resume and last_pt.is_file():
        st = torch.load(last_pt, map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_ep = int(st["epoch"]) + 1
        best_val_loss = float(st["best_val_loss"])
        history = list(st.get("history", []))
        print(f"RESUMED from {last_pt} at epoch {start_ep} (best_val_loss={best_val_loss:.4f})", flush=True)

    t_start = time.monotonic()
    for ep in range(start_ep, args.epochs + 1):
        model.train()
        ep_t0 = time.monotonic()
        run_loss = 0.0
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(tr_loader, 1):
            poses = batch["poses"].to(dev)
            lens = batch["lengths"].to(dev)
            labels = batch["labels"].to(dev)
            # Quality-tier weighting (silver_source=0.75 vs weak_auto=0.35)
            tw = float(np.mean([QUALITY_WEIGHTS.get(t, 0.5) for t in batch["tiers"]]))
            enc = model.encode_sequence(lengths=lens, pose=poses, pose_schema=SCHEMA_GLOSL_543)
            loss = model.forward_translation(enc["memory"], enc["enc_pad"], labels) * max(tw, 0.25)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {ep} step {step}")
            (loss / args.accum).backward()
            run_loss += float(loss.detach())
            if step % args.accum == 0 or step == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        # Validation loss
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in dv_loader:
                enc = model.encode_sequence(
                    lengths=batch["lengths"].to(dev), pose=batch["poses"].to(dev), pose_schema=SCHEMA_GLOSL_543,
                )
                val_loss += float(model.forward_translation(enc["memory"], enc["enc_pad"], batch["labels"].to(dev)))
        tr_avg = run_loss / max(len(tr_loader), 1)
        va_avg = val_loss / max(len(dv_loader), 1)
        ep_s = time.monotonic() - ep_t0
        ex_s = len(tr_ds) / max(ep_s, 1e-3)
        mark = ""
        if va_avg < best_val_loss:
            best_val_loss = va_avg
            torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "epoch": ep, "val_loss": va_avg}, best_pt)
            mark = "  <-- BEST"
        row = {"epoch": ep, "train_loss": round(tr_avg, 4), "val_loss": round(va_avg, 4), "sec": round(ep_s, 1), "ex_per_s": round(ex_s, 1)}
        history.append(row)
        print(f"[RMCII] ep={ep}/{args.epochs} tr_loss={tr_avg:.4f} va_loss={va_avg:.4f} ({ep_s:.1f}s, {ex_s:.1f} ex/s){mark}", flush=True)
        if probe_batch is not None and (ep == 1 or ep % 2 == 0 or ep == args.epochs):
            with torch.no_grad():
                pe = model.encode_sequence(
                    lengths=probe_batch["lengths"].to(dev),
                    pose=probe_batch["poses"].to(dev),
                    pose_schema=SCHEMA_GLOSL_543,
                )
                pg = model.generate_translation(pe["memory"], pe["enc_pad"], max_new_tokens=28, num_beams=2)
                p_hyps = tokenizer.batch_decode(pg, skip_special_tokens=True)
            print(f"  probe hyps: {p_hyps}", flush=True)

        # Atomic resumable checkpoint (save every 2 epochs or final epoch to reduce disk churn)
        if ep % 2 == 0 or ep == args.epochs or ep == start_ep:
            tmp = last_pt.with_suffix(".tmp")
            payload = {
                "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "epoch": ep, "best_val_loss": best_val_loss, "history": history, "config": cfg.to_dict(),
            }
            try:
                torch.save(payload, tmp)
                tmp.replace(last_pt)
            except RuntimeError as save_exc:
                if tmp.exists():
                    tmp.unlink()
                print(f"  WARN: atomic last.pt save failed ({save_exc}); retrying direct save", flush=True)
                torch.save(payload, last_pt)

    # Evaluate BEST checkpoint on real held-out GloSL dev clips (BLEU, chrF++, ROUGE-L)
    best_st = torch.load(best_pt, map_location="cpu", weights_only=True)
    model.load_state_dict(best_st["model"])
    model.to(dev).eval()
    refs: list[str] = []
    hyps: list[str] = []
    with torch.no_grad():
        for batch in dv_loader:
            enc = model.encode_sequence(
                lengths=batch["lengths"].to(dev), pose=batch["poses"].to(dev), pose_schema=SCHEMA_GLOSL_543,
            )
            gen_ids = model.generate_translation(enc["memory"], enc["enc_pad"], max_new_tokens=36, num_beams=4)
            decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            refs.extend(batch["texts"])
            hyps.extend(decoded)

    bleu_score = float(sacrebleu.corpus_bleu(hyps, [refs]).score)
    chrf_score = float(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score)
    rouge_l = _rouge_l(refs, hyps)
    non_empty = sum(1 for h in hyps if h.strip())
    unique_hyps = len({h.strip() for h in hyps if h.strip()})
    clean_pairs = [(r, h) for r, h in zip(refs, hyps, strict=True) if len(r.split()) >= 3]
    if clean_pairs:
        c_refs, c_hyps = [p[0] for p in clean_pairs], [p[1] for p in clean_pairs]
        c_bleu = float(sacrebleu.corpus_bleu(c_hyps, [c_refs]).score)
        c_chrf = float(sacrebleu.corpus_chrf(c_hyps, [c_refs], word_order=2).score)
        c_rouge = _rouge_l(c_refs, c_hyps)
        c_non_empty = sum(1 for h in c_hyps if h.strip())
    else:
        c_bleu = c_chrf = c_rouge = 0.0
        c_non_empty = 0
    peak_vram_mb = (torch.cuda.max_memory_allocated() / 1048576) if dev.type == "cuda" else 0.0

    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    eval_report = {
        "experimental": True,
        "lane": "research_noncommercial",
        "dataset": "pedroodb/glosl-isl",
        "dataset_revision": "4e73941545f5214a53d224626f277d30db663648",
        "shards_used": [train_tar.name, dev_tar.name],
        "decoder_model": args.decoder_model,
        "fixes_applied": [
            "mem_to_t5 RMSNorm-scale matched to FLAN-T5 encoder (~0.11 std instead of 1.0)",
            "differential LR (encoder=5e-4, decoder=1e-4) + 10% linear warmup + cosine decay",
            f"train noise filter: min_words={args.min_train_words}, drop weak_auto",
            "HF_HUB_OFFLINE=1 preventing transformers 5.27.1 kernel API 429 stalls",
        ],
        "train_clips": len(tr_ds),
        "dev_clips": len(dv_ds),
        "train_quality_tiers": tr_tiers,
        "dev_quality_tiers": dv_tiers,
        "epochs_completed": args.epochs,
        "total_duration_s": round(time.monotonic() - t_start, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "best_val_loss": round(best_val_loss, 4),
        "non_empty_rate": round(non_empty / max(len(hyps), 1), 4),
        "unique_non_empty_hyps": unique_hyps,
        "metrics_dev": {
            "bleu": round(bleu_score, 2),
            "chrf_pp": round(chrf_score, 2),
            "rouge_l": round(rouge_l, 2),
        },
        "metrics_dev_clean_ge3w": {
            "n": len(clean_pairs),
            "non_empty_count": c_non_empty,
            "bleu": round(c_bleu, 2),
            "chrf_pp": round(c_chrf, 2),
            "rouge_l": round(c_rouge, 2),
        },
        "history": history,
        "sample_predictions": [{"ref": r, "hyp": h} for r, h in zip(refs[:20], hyps[:20], strict=True)],
        "signer_independent": False,
        "human_reviewed": False,
        "openSetCalibrated": False,
    }
    (out_dir / "eval_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

    manifest = {
        "name": cfg.name,
        "experimental": True,
        "promotion_state": "candidate_not_promoted",
        "source_commit": commit,
        "rights_lane": "research_noncommercial",
        "dataset_lineage": ["pedroodb/glosl-isl@4e73941545f5214a53d224626f277d30db663648 (subset: train-00000, dev-00000)"],
        "pose_schema": SCHEMA_GLOSL_543,
        "decoder_model": args.decoder_model,
        "best_pt_sha256": _sha256(best_pt),
        "parameters_total": total_p,
        "parameters_trainable": trainable,
        "config": cfg.to_dict(),
        "metrics_dev": eval_report["metrics_dev"],
        "metrics_dev_clean_ge3w": eval_report["metrics_dev_clean_ge3w"],
        "signer_independent": False,
        "human_reviewed": False,
        "openSetCalibrated": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DONE RMCII! ALL: BLEU={bleu_score:.2f} chrF++={chrf_score:.2f} ROUGE-L={rouge_l:.2f} | CLEAN(>=3w, n={len(clean_pairs)}): BLEU={c_bleu:.2f} chrF++={c_chrf:.2f} ROUGE-L={c_rouge:.2f} | VRAM={peak_vram_mb:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
