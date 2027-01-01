"""Real End-to-End Multimodal RMCII Trainer (RGB DINOv2 + Grounded Pose + Temporal + FLAN-T5-base).

Trains the COMPLETE continuous ISL architecture on `Exploration-Lab/iSign` paired RGB + pose + text
(+ optional `word-presence-dataset_v1.1.csv` auxiliary sign-identification supervision,
+ optional pose-only GloSL mixing with `rgb_mask=False`):

Anti-collapse design built directly into training (NO decoding-trick hiding!):
1. Symmetric InfoNCE contrastive alignment (`contrastive_weight`) forcing multimodal sign memory
   to map distinct videos apart in FLAN-T5's exact semantic space.
2. Optional `--freeze-decoder-epochs` warmup so DINOv2-LoRA + pose + fusion + temporal align FIRST
   before the FLAN-T5 decoder adapts.
3. Auxiliary multi-label `sign_presence` BCE loss whenever real word-presence labels exist.
4. Spatial landmark-box grounding loss (`grounding_weight`) keeping DINOv2 ROI attention strictly
   inside real hand/face/body boxes.
5. Per-epoch `encoder_cosine_sim` collapse alarm + `unique_hyp_count`, `top_repeated_hyp_share`,
   `bigram_repetition_rate`, `BLEU-1..4`, `chrF++`, `ROUGE-L`, `WER`, and 5 verbatim `(ref, hyp)` pairs!

Supports single-T4 Colab (`cuda_single`) AND real Kaggle `T4 x2` NCCL DDP (`cuda_ddp` via `torchrun`).
Never touches `models/current`, `models/full`, or `master`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .datasets import ResumableIndexSampler
from .isign_multimodal import (
    ISignMultimodalDataset,
    MultimodalSampleConfig,
    collate_multimodal,
)
from .model import RMCIIConfig, RMCIIModel, compute_quality_weighted_translation_loss
from .schemas import SCHEMA_GLOSL_543, require_lane_compatible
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
from .train_full import (
    RankShardSampler,
    _cleanup_ddp,
    _setup_ddp,
    compute_generation_metrics,
    detect_backend,
)

DEFAULT_PROMPT = (
    "Translate the meaning of the provided Indian Sign Language video and pose sequence into "
    "concise, natural English. Preserve the intended meaning. Do not invent details."
)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _resolve_amp(dev: torch.device, req: str) -> tuple[torch.dtype | None, bool]:
    if dev.type != "cuda" or req == "fp32":
        return None, False
    if req == "bf16":
        return torch.bfloat16, False
    if req == "fp16":
        return torch.float16, True
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return None, False


def _set_decoder_trainable(raw_model: RMCIIModel, trainable: bool, freeze_emb: bool = True) -> None:
    if raw_model.t5 is None:
        return
    for name, p in raw_model.t5.named_parameters():
        if trainable and freeze_emb and name.startswith("shared."):
            p.requires_grad = False
        else:
            p.requires_grad = trainable


def export_candidate_bundle(
    run_dir: Path,
    cfg: RMCIIConfig,
    word_vocab: list[str],
    eval_summary: dict[str, Any],
    best_state: dict[str, Any],
    export_dir: Path,
) -> dict[str, Any]:
    """Write a self-contained backend-loadable candidate package (never touches production models!)."""
    export_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state["model"], export_dir / "model.pt")
    (export_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    (export_dir / "word_vocab.json").write_text(json.dumps(word_vocab, indent=2), encoding="utf-8")
    (export_dir / "eval_summary.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    manifest = {
        "name": cfg.name,
        "version": "rmcii-mm-v1",
        "kind": "rmcii_multimodal",
        "lane": cfg.rights_lane,
        "promotion_state": "candidate_not_promoted",
        "vision_model": cfg.vision_model if cfg.use_rgb else None,
        "decoder_model": cfg.decoder_model,
        "prompt": DEFAULT_PROMPT,
        "word_vocab_size": len(word_vocab),
        "head_status": eval_summary.get("head_status", {}),
        "metrics_dev": eval_summary.get("metrics_dev", {}),
        "best_model_epoch": int(best_state.get("epoch", 0)),
        "exported_utc": datetime.now(timezone.utc).isoformat(),
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _build_remote(root: str) -> Any:
    if not root:
        return None
    p = Path(root)
    return ColabDriveStore(p) if str(p).startswith("/content/drive") else LocalArtifactStore(p)


def main() -> None:
    p = argparse.ArgumentParser(description="End-to-end multimodal RGB (DINOv2) + Pose + FLAN-T5-base RMCII trainer")
    p.add_argument("--manifest", required=True, help="iSign audit manifest JSONL from build_isign_audit_manifest()")
    p.add_argument("--word-vocab", default="", help="Optional word_vocab.json from build_isign_audit_manifest()")
    p.add_argument("--run-id", default="rmcii_mm_isign_v1")
    p.add_argument("--out-dir", default="models/experiments/rmcii_multimodal")
    p.add_argument("--export-dir", default="")
    p.add_argument("--remote-store", default="")
    p.add_argument("--backend", choices=("auto", "cuda_single", "cuda_ddp", "cpu_dev"), default="auto")
    p.add_argument("--precision", choices=("auto", "bf16", "fp32", "fp16"), default="auto")
    p.add_argument("--resume", choices=("auto", "required", "none"), default="auto")
    # Architecture
    p.add_argument("--vision-model", default="facebook/dinov2-base")
    p.add_argument("--vision-lora-blocks", type=int, default=2)
    p.add_argument("--vision-lora-r", type=int, default=8)
    p.add_argument("--vision-chunk-size", type=int, default=4)
    p.add_argument("--disable-rgb", action="store_true", help="Pose-only ablation; default trains REAL RGB + DINOv2")
    p.add_argument("--disable-pose", action="store_true")
    p.add_argument("--vision-pretrained", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--decoder-model", default="google/flan-t5-base")
    p.add_argument("--decoder-pretrained", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--conformer-layers", type=int, default=6)
    p.add_argument("--max-rgb-frames", type=int, default=16)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--max-target-tokens", type=int, default=128)
    # Anti-collapse multi-task weights & schedule
    p.add_argument("--contrastive-weight", type=float, default=0.25)
    p.add_argument("--presence-weight", type=float, default=0.30)
    p.add_argument("--grounding-weight", type=float, default=0.10)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--freeze-decoder-epochs", type=int, default=1, help="Warm up sign encoder+contrastive alignment before adapting FLAN-T5")
    # Training
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr-core", type=float, default=3e-4)
    p.add_argument("--lr-vision-lora", type=float, default=5e-5)
    p.add_argument("--lr-decoder", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--val-limit", type=int, default=128)
    p.add_argument("--save-every-steps", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--keep-last-n", type=int, default=3)
    args = p.parse_args()

    if args.offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    require_lane_compatible(["isign"], "research_noncommercial")
    backend_name, _, _ = detect_backend(args.backend)
    is_ddp = backend_name == "cuda_ddp"
    rank, local_rank, world_size, device = _setup_ddp(backend_name)
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    amp_dtype_opt, use_scaler = _resolve_amp(device, args.precision)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    mf = Path(args.manifest)
    word_vocab: list[str] = []
    if args.word_vocab and Path(args.word_vocab).is_file():
        word_vocab = json.loads(Path(args.word_vocab).read_text(encoding="utf-8"))
    elif (mf.parent / "word_vocab.json").is_file():
        word_vocab = json.loads((mf.parent / "word_vocab.json").read_text(encoding="utf-8"))

    scfg = MultimodalSampleConfig(
        max_rgb_frames=args.max_rgb_frames,
        image_size=args.image_size,
        use_rgb=not args.disable_rgb,
        use_pose=not args.disable_pose,
    )
    tr_ds = ISignMultimodalDataset(mf, split="train", word_vocab=word_vocab, sample_cfg=scfg, limit=args.train_limit)
    va_ds = ISignMultimodalDataset(mf, split="val", word_vocab=word_vocab, sample_cfg=scfg, limit=args.val_limit)
    if len(tr_ds) == 0:
        raise RuntimeError(f"Zero training rows loaded from {mf}; ensure video/pose files exist.")

    tok = AutoTokenizer.from_pretrained(args.decoder_model, local_files_only=args.offline)
    cfg = RMCIIConfig(
        name=args.run_id,
        d_model=args.d_model,
        nhead=4,
        conformer_layers=args.conformer_layers,
        temporal_stride=2,
        dropout=0.15,
        use_rgb=not args.disable_rgb,
        vision_model=args.vision_model,
        vision_revision=None,
        vision_pretrained=args.vision_pretrained,
        vision_chunk_size=args.vision_chunk_size,
        vision_mode="global_plus_roi",
        vision_lora_blocks=args.vision_lora_blocks,
        vision_lora_r=args.vision_lora_r,
        freeze_vision=True,
        local_files_only=args.offline,
        use_decoder=True,
        decoder_model=args.decoder_model,
        decoder_revision=None,
        decoder_pretrained=args.decoder_pretrained,
        freeze_decoder_embeddings=True,
        max_target_tokens=args.max_target_tokens,
        num_word_vocab=len(word_vocab),
        rights_lane="research_noncommercial",
    )
    raw_model = RMCIIModel(cfg).to(device)
    raw_model.set_translation_prompt(tok.encode(DEFAULT_PROMPT, add_special_tokens=True))
    if not args.disable_rgb:
        raw_model.trained_heads["rgb_grounding"] = True
    if word_vocab:
        raw_model.trained_heads["sign_presence"] = True
    raw_model.trained_heads["translation"] = True

    core_params = [pr for n, pr in raw_model.named_parameters() if pr.requires_grad and not n.startswith(("t5.", "visual.backbone."))]
    vis_params = [pr for n, pr in raw_model.named_parameters() if pr.requires_grad and n.startswith("visual.backbone.")]
    dec_params = [pr for n, pr in raw_model.named_parameters() if pr.requires_grad and n.startswith("t5.")]
    opt = torch.optim.AdamW(
        [
            {"params": core_params, "lr": args.lr_core},
            {"params": vis_params, "lr": args.lr_vision_lora},
            {"params": dec_params, "lr": args.lr_decoder},
        ],
        weight_decay=args.weight_decay,
    )
    steps_per_ep = max(1, math.ceil(math.ceil(math.ceil(len(tr_ds) / world_size) / args.batch_size) / args.accum))
    total_steps = max(1, steps_per_ep * args.epochs)
    warmup = max(1, int(0.05 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = min(1.0, float(step - warmup) / float(max(1, total_steps - warmup)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    model: Any = DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=True) if is_ddp else raw_model

    cfg_sha = _sha256_bytes(json.dumps({"cfg": cfg.to_dict(), "args": vars(args)}, sort_keys=True, default=str).encode())
    ds_sha = _sha256_bytes(mf.read_bytes())
    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    remote = _build_remote(args.remote_store)

    if is_main and remote is not None:
        rstep = restore_latest_remote_checkpoint(remote, f"checkpoints/{args.run_id}", run_dir)
        if rstep is not None:
            print(f"[RMCII-MM] restored verified remote checkpoint step={rstep}", flush=True)
    if is_ddp:
        dist.barrier()

    resume_mode: ResumeMode = args.resume  # type: ignore[assignment]
    ckpt_st, rkind = load_verified_checkpoint_v2(
        run_dir, mode=resume_mode,
        expected_config_sha256=cfg_sha,
        expected_dataset_manifest_sha256=ds_sha,
        expected_world_size=world_size,
    )
    start_ep = consumed = global_step = 0
    best_score = -1e9
    best_val_loss = float("inf")
    if ckpt_st is not None:
        raw_model.load_state_dict(ckpt_st["model"])
        opt.load_state_dict(ckpt_st["optimizer"])
        sched.load_state_dict(ckpt_st["scheduler"])
        if scaler is not None and ckpt_st.get("scaler"):
            scaler.load_state_dict(ckpt_st["scaler"])
        restore_rng_states(ckpt_st)
        start_ep = int(ckpt_st["epoch"])
        consumed = int(ckpt_st["sampler_consumed_global_samples"])
        global_step = int(ckpt_st["global_step"])
        bvs = ckpt_st.get("best_validation_state", {})
        best_val_loss = float(bvs.get("best_val_loss", float("inf")))
        best_score = float(bvs.get("best_score", -1e9))
        if is_main:
            print(f"[RMCII-MM] RESUMED ({rkind}) ep={start_ep} consumed={consumed} step={global_step}", flush=True)

    stop_requested = False

    def _sig(_s: int, _f: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    def _collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        return collate_multimodal(items, tokenizer=tok, max_label_tokens=args.max_target_tokens, image_size=args.image_size)

    if is_main:
        print(
            f"[RMCII-MM] backend={backend_name} world={world_size} dtype={amp_dtype_opt or torch.float32} "
            f"rgb={cfg.use_rgb}({cfg.vision_model}) decoder={cfg.decoder_model} "
            f"train={len(tr_ds)} val={len(va_ds)} word_vocab={len(word_vocab)} "
            f"freeze_dec_ep={args.freeze_decoder_epochs}",
            flush=True,
        )

    t0 = time.monotonic()
    last_eval_metrics: dict[str, Any] = {}
    for ep in range(start_ep, args.epochs):
        dec_unfrozen = ep >= args.freeze_decoder_epochs
        _set_decoder_trainable(raw_model, dec_unfrozen, freeze_emb=True)
        ep_cursor = consumed if ep == start_ep else 0
        base_s = ResumableIndexSampler(len(tr_ds), seed=args.seed, epoch=ep, consumed=ep_cursor)
        sampler = RankShardSampler(base_s, rank=rank, world_size=world_size) if is_ddp else base_s
        loader = DataLoader(
            tr_ds, batch_size=args.batch_size, sampler=sampler, collate_fn=_collate,
            num_workers=args.num_workers, persistent_workers=(args.num_workers > 0),
        )
        model.train()
        opt.zero_grad(set_to_none=True)
        accum_cnt = 0
        ep_consumed = ep_cursor
        sums: dict[str, float] = {"total": 0.0, "trans": 0.0, "contrast": 0.0, "presence": 0.0, "ground": 0.0, "cos": 0.0}
        n_batches = 0

        for batch in loader:
            ep_consumed += len(batch["ids"]) * world_size
            lens = batch["lengths"].to(device)
            ts = batch["timestamps"].to(device)
            labels = batch["labels"].to(device)
            qw = batch["quality_weights"].to(device)
            poses = batch["poses"].to(device) if batch["poses"] is not None else None
            rgb = batch["rgb_frames"].to(device) if batch["rgb_frames"] is not None else None
            rgb_m = batch["rgb_mask"].to(device) if rgb is not None else None
            nb = batch["norm_bounds"].to(device) if rgb is not None else None
            rcm = batch["region_crop_mask"].to(device) if rgb is not None else None

            amp_ctx = torch.autocast("cuda", dtype=amp_dtype_opt) if amp_dtype_opt is not None else nullcontext()
            with amp_ctx:
                out = model(
                    lengths=lens, pose=poses, pose_schema=batch.get("pose_schema", SCHEMA_GLOSL_543),
                    timestamps=ts, labels=labels, rgb_frames=rgb, rgb_mask=rgb_m,
                    norm_bounds=nb, region_crop_mask=rcm,
                    compute_heads=(raw_model.sign_presence_head is not None),
                    compute_contrastive=(args.contrastive_weight > 0),
                )
                t_loss, _ = compute_quality_weighted_translation_loss(
                    out["translation_logits"], labels, qw, label_smoothing=args.label_smoothing, validate_values=False
                )
                c_loss = out.get("contrastive_loss", t_loss.new_zeros(()))
                g_loss = out.get("grounding_loss")
                g_loss_t = g_loss if (g_loss is not None and torch.is_tensor(g_loss)) else t_loss.new_zeros(())
                p_loss = t_loss.new_zeros(())
                if raw_model.sign_presence_head is not None and "word_presence" in batch:
                    wp_m = batch["has_word_presence"].to(device)
                    if bool(wp_m.any()):
                        sp_logits = out["heads"]["sign_presence_logits"][wp_m]
                        sp_tgt = batch["word_presence"].to(device)[wp_m]
                        p_loss = F.binary_cross_entropy_with_logits(sp_logits.float(), sp_tgt.float())
                total_loss = (
                    t_loss
                    + args.contrastive_weight * c_loss
                    + args.presence_weight * p_loss
                    + args.grounding_weight * g_loss_t
                )
                scaled = total_loss / args.accum

            sync_ctx = model.no_sync() if (is_ddp and (accum_cnt + 1) < args.accum) else nullcontext()
            with sync_ctx:
                if scaler is not None:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()

            sums["total"] += float(total_loss.detach().float().cpu())
            sums["trans"] += float(t_loss.detach().float().cpu())
            sums["contrast"] += float(c_loss.detach().float().cpu())
            sums["presence"] += float(p_loss.detach().float().cpu())
            sums["ground"] += float(g_loss_t.detach().float().cpu())
            sums["cos"] += raw_model.encoder_cosine_sim_offdiag(out["memory"], out["enc_pad"])
            n_batches += 1
            accum_cnt += 1

            if accum_cnt >= args.accum:
                if scaler is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum_cnt = 0
                global_step += 1
                max_hit = args.max_steps > 0 and global_step >= args.max_steps
                if stop_requested or max_hit or (global_step % args.save_every_steps == 0):
                    if is_main:
                        save_atomic_checkpoint_v2(
                            run_dir,
                            {
                                "run_id": args.run_id, "config": cfg.to_dict(), "config_sha256": cfg_sha,
                                "dataset_manifest_sha256": ds_sha, "model": raw_model.state_dict(),
                                "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                                "scaler": scaler.state_dict() if scaler is not None else None,
                                "global_step": global_step, "epoch": ep, "sampler_epoch": ep,
                                "sampler_consumed_global_samples": min(ep_consumed, len(tr_ds)),
                                "world_size": world_size, "backend": backend_name,
                                "best_validation_state": {"best_val_loss": best_val_loss, "best_score": best_score},
                                **capture_rng_states(),
                            },
                            remote_store=remote, remote_prefix=f"checkpoints/{args.run_id}" if remote else None,
                            keep_last_n=args.keep_last_n,
                        )
                    if is_ddp:
                        dist.barrier()
                    if stop_requested or max_hit:
                        if is_main:
                            print(f"[RMCII-MM] Saved & stopped step={global_step} consumed={min(ep_consumed, len(tr_ds))}/{len(tr_ds)}", flush=True)
                        _cleanup_ddp(is_ddp)
                        return

        # Flush tail micro-batch
        if accum_cnt > 0:
            corr = float(args.accum) / float(accum_cnt)
            for pr in raw_model.parameters():
                if pr.grad is not None:
                    pr.grad.mul_(corr)
            if scaler is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
                opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            global_step += 1

        # Epoch validation + anti-collapse generation audit on rank 0
        raw_model.eval()
        val_loss = float("inf")
        val_cos = 0.0
        gen_metrics: dict[str, Any] = {}
        samples: list[dict[str, str]] = []
        if is_main and len(va_ds) > 0:
            vloader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate, num_workers=0)
            vlosses: list[float] = []
            vcos: list[float] = []
            refs: list[str] = []
            hyps: list[str] = []
            with torch.no_grad():
                for vb in vloader:
                    vlen = vb["lengths"].to(device)
                    vts = vb["timestamps"].to(device)
                    vlab = vb["labels"].to(device)
                    vqw = vb["quality_weights"].to(device)
                    vpose = vb["poses"].to(device) if vb["poses"] is not None else None
                    vrgb = vb["rgb_frames"].to(device) if vb["rgb_frames"] is not None else None
                    vrm = vb["rgb_mask"].to(device) if vrgb is not None else None
                    vnb = vb["norm_bounds"].to(device) if vrgb is not None else None
                    vrcm = vb["region_crop_mask"].to(device) if vrgb is not None else None
                    amp_ctx = torch.autocast("cuda", dtype=amp_dtype_opt) if amp_dtype_opt is not None else nullcontext()
                    with amp_ctx:
                        venc = raw_model.encode_sequence(
                            lengths=vlen, pose=vpose, pose_schema=vb.get("pose_schema", SCHEMA_GLOSL_543),
                            timestamps=vts, rgb_frames=vrgb, rgb_mask=vrm, norm_bounds=vnb, region_crop_mask=vrcm,
                        )
                        vlogits = raw_model.forward_translation_logits(venc["memory"], venc["enc_pad"], vlab, validate_memory=False)
                        vl, _ = compute_quality_weighted_translation_loss(vlogits, vlab, vqw, label_smoothing=0.0, validate_values=False)
                    vlosses.append(float(vl.detach().float().cpu()))
                    vcos.append(raw_model.encoder_cosine_sim_offdiag(venc["memory"], venc["enc_pad"]))
                    gen = raw_model.generate_translation(venc["memory"], venc["enc_pad"], max_new_tokens=64, num_beams=4)
                    decoded = tok.batch_decode(gen, skip_special_tokens=True)
                    refs.extend(vb["texts"])
                    hyps.extend(decoded)
            val_loss = float(np.mean(vlosses)) if vlosses else float("inf")
            val_cos = float(np.mean(vcos)) if vcos else 0.0
            gen_metrics = compute_generation_metrics(refs, hyps)
            samples = [{"ref": r, "hyp": h} for r, h in list(zip(refs, hyps, strict=True))[:5]]
            last_eval_metrics = gen_metrics

            # Composite selection favors real non-collapsed chrF++ when finite, breaking ties by lower val_loss
            score = float(gen_metrics.get("chrf_pp", 0.0)) * (1.0 if gen_metrics.get("unique_hyp_count", 0) > 1 else 0.1) - val_loss
            improved = score > best_score
            if improved:
                best_score = score
                best_val_loss = val_loss
                save_best_model_v1(
                    run_dir, raw_model.state_dict(), epoch=ep + 1, validation_loss=val_loss,
                    remote_store=remote, remote_prefix=f"checkpoints/{args.run_id}" if remote else None,
                )
            avg = {k: round(v / max(n_batches, 1), 4) for k, v in sums.items()}
            print(
                f"[RMCII-MM] ep={ep+1}/{args.epochs} dec_unfrozen={dec_unfrozen} step={global_step} "
                f"tr={avg} val_loss={val_loss:.4f} val_cos={val_cos:.3f} "
                f"BLEU={gen_metrics.get('bleu', 0)} chrF++={gen_metrics.get('chrf_pp', 0)} "
                f"uniq={gen_metrics.get('unique_hyp_count', 0)}/{len(refs)} "
                f"top_rep={gen_metrics.get('top_repeated_hyp_share', 0)} best={improved} "
                f"elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )
            for s in samples[:3]:
                print(f"  REF: {s['ref'][:120]} || HYP: {s['hyp'][:120]}", flush=True)

            save_atomic_checkpoint_v2(
                run_dir,
                {
                    "run_id": args.run_id, "config": cfg.to_dict(), "config_sha256": cfg_sha,
                    "dataset_manifest_sha256": ds_sha, "model": raw_model.state_dict(),
                    "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                    "global_step": global_step, "epoch": ep + 1, "sampler_epoch": ep + 1,
                    "sampler_consumed_global_samples": 0, "world_size": world_size, "backend": backend_name,
                    "best_validation_state": {"best_val_loss": best_val_loss, "best_score": best_score},
                    **capture_rng_states(),
                },
                remote_store=remote, remote_prefix=f"checkpoints/{args.run_id}" if remote else None,
                keep_last_n=args.keep_last_n,
            )
        consumed = 0
        if is_ddp:
            dist.barrier()
        if stop_requested:
            _cleanup_ddp(is_ddp)
            return

    if is_main:
        best_st = restore_best_model_v1(run_dir, remote_store=remote, remote_prefix=f"checkpoints/{args.run_id}" if remote else None)
        summary = {
            "run_id": args.run_id,
            "stage": "rmcii_multimodal_isign_rgb_pose_translation",
            "rgb_enabled": cfg.use_rgb,
            "vision_model": cfg.vision_model if cfg.use_rgb else None,
            "decoder_model": cfg.decoder_model,
            "backend": backend_name,
            "world_size": world_size,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "best_model_epoch": int(best_st["epoch"]) if best_st else 0,
            "metrics_dev": last_eval_metrics,
            "head_status": raw_model.head_status(),
            "rights_lane": "research_noncommercial",
            "promotion_state": "candidate_not_promoted",
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if args.export_dir and best_st is not None:
            export_candidate_bundle(run_dir, cfg, word_vocab, summary, best_st, Path(args.export_dir))
        print(f"[RMCII-MM] DONE {json.dumps(summary)}", flush=True)
    if is_ddp:
        dist.barrier()
    _cleanup_ddp(is_ddp)


if __name__ == "__main__":
    main()
