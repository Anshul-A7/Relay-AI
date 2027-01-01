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
from contextlib import nullcontext
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import sacrebleu
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler
import yaml
from transformers import AutoTokenizer

from .datasets import GloSLIndexedDataset, GloslPoseTarDataset, ResumableIndexSampler, ShardBlockResumableSampler, collate_glosl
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
    restore_latest_remote_checkpoint,
    restore_best_model_v1,
    save_best_model_v1,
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


class RankShardSampler(Sampler[int]):
    """Wrap any deterministic epoch sampler so DDP ranks partition indices without overlap or drops."""

    def __init__(self, base: Sampler[int], rank: int, world_size: int) -> None:
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}")
        self.base = base
        self.rank = int(rank)
        self.world_size = int(world_size)

    def __iter__(self) -> Iterator[int]:
        indices = list(iter(self.base))
        return iter(indices[self.rank :: self.world_size])

    def __len__(self) -> int:
        n = len(self.base)  # type: ignore[arg-type]
        return max(0, (n - self.rank + self.world_size - 1) // self.world_size)


def _setup_ddp(backend_name: str) -> tuple[int, int, int, torch.device]:
    """Initialize real torch.distributed DDP when launched under torchrun (WORLD_SIZE >= 2)."""
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if backend_name == "cuda_ddp":
        if world_size < 2:
            raise RuntimeError(
                "cuda_ddp requires launching with torchrun (WORLD_SIZE >= 2), e.g. "
                "`torchrun --standalone --nproc_per_node=2 -m islml.rmcii.train_full --backend cuda_ddp ...`"
            )
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            if not dist.is_initialized():
                dist.init_process_group(backend="nccl")
            device = torch.device("cuda", local_rank)
        else:
            if not dist.is_initialized():
                dist.init_process_group(backend="gloo")
            device = torch.device("cpu")
        return rank, local_rank, world_size, device
    if torch.cuda.is_available():
        return 0, 0, 1, torch.device("cuda", torch.cuda.current_device())
    return 0, 0, 1, torch.device("cpu")


def _cleanup_ddp(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


def detect_backend(requested: str = "auto") -> tuple[str, torch.device, bool]:
    """Detect executable backend cleanly.

    - `cuda_single`: single CUDA device (Colab T4, local RTX 3050).
    - `cuda_ddp`: genuine multi-process `torchrun` DDP (Kaggle T4 x2); fails closed if WORLD_SIZE < 2.
    - `torch_xla_spmd`: remains fail-closed until TPU v5e-8 SPMD mesh/sharding is live-tested.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if requested == "torch_xla_spmd":
        raise RuntimeError(
            "torch_xla_spmd is not yet live-verified in this source snapshot: allocate TPU v5e-8 "
            "before enabling xr.use_spmd(), Mesh and mark_sharding."
        )
    if requested == "cuda_ddp":
        if world_size < 2:
            raise RuntimeError(
                "cuda_ddp requires launching with torchrun (WORLD_SIZE >= 2), e.g. "
                "`torchrun --standalone --nproc_per_node=2 -m islml.rmcii.train_full --backend cuda_ddp ...`"
            )
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            return "cuda_ddp", torch.device("cuda", local_rank), False
        return "cuda_ddp", torch.device("cpu"), False
    if requested not in ("auto", "cuda_single", "cpu_dev"):
        raise ValueError(f"Unsupported backend request: {requested}")
    if requested == "cpu_dev":
        return "cpu_dev", torch.device("cpu"), False
    if requested == "auto":
        if world_size > 1 and torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            return "cuda_ddp", torch.device("cuda", local_rank), False
        if not torch.cuda.is_available():
            try:
                import torch_xla  # noqa: F401
            except Exception:
                pass
            else:
                raise RuntimeError(
                    "This runtime exposes torch_xla, but SPMD mesh/sharding is not yet live-verified. "
                    "Use a CUDA runtime or pass --backend cpu_dev explicitly for non-accelerator checks."
                )
    if torch.cuda.is_available():
        return "cuda_single", torch.device("cuda", torch.cuda.current_device()), False
    if requested == "cuda_single":
        raise RuntimeError("cuda_single requested but CUDA is unavailable")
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


_DURABLE_STORE_MARKER = "RMCII_CROSS_SESSION_DURABILITY_CONFIRMED_V1"


def validate_durable_store(remote_root: str) -> Path:
    """Fail closed unless the caller explicitly attests the mounted store survives a session reset."""
    path = Path(remote_root).expanduser().resolve()
    forbidden_roots = (Path("/tmp"), Path("/dev/shm"), Path("/kaggle/working"))
    if any(path == root or root in path.parents for root in forbidden_roots):
        raise RuntimeError(f"--remote-store points to session scratch ({path}); use externally mounted persistent storage")
    if path == Path("/content") or (Path("/content") in path.parents and not str(path).startswith("/content/drive/MyDrive/")):
        raise RuntimeError(f"--remote-store points to Colab session scratch ({path}); use /content/drive/MyDrive/...")
    if not path.is_dir():
        raise RuntimeError(f"--remote-store must already exist as a mounted directory: {path}")
    marker = path / ".rmcii_durable_store"
    if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != _DURABLE_STORE_MARKER:
        raise RuntimeError(
            f"--remote-store is not attested for cross-session recovery. Verify the mounted provider retains "
            f"files after a session reset, then create {marker.name} containing {_DURABLE_STORE_MARKER!r}."
        )
    probe = path / f".rmcii_write_probe_{os.getpid()}"
    try:
        probe.write_text("probe", encoding="utf-8")
        if probe.read_text(encoding="utf-8") != "probe":
            raise RuntimeError("Persistent store read-after-write probe failed")
    finally:
        probe.unlink(missing_ok=True)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description="RMCII GloSL pose-only pretraining trainer (hosted multi-device backends are fail-closed)")
    p.add_argument("--config", default="ml/configs/rmcii_final.yaml")
    p.add_argument("--run-id", default="rmcii_final_full_v1")
    p.add_argument("--out-dir", default="models/experiments/rmcii_final")
    p.add_argument("--remote-store", default="")
    p.add_argument("--backend", choices=("auto", "cuda_single", "cuda_ddp", "torch_xla_spmd", "cpu_dev"), default="auto")
    p.add_argument("--resume", choices=("auto", "required", "none"), default="auto")
    p.add_argument("--validate-checkpoint", default="")
    p.add_argument("--annotations", default="audit/data_quality/continuous_isl/annotations.csv")
    p.add_argument("--index-csv", default="audit/data_quality/continuous_isl/index.csv")
    p.add_argument("--local-tar-dir", default="data/glosl_sample")
    p.add_argument("--decoder-model", default=None)
    p.add_argument("--full", action="store_true", help="Explicit flag required to train on entire GloSL corpus")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--accum", type=int, default=None)
    p.add_argument("--pilot-limit", type=int, default=64)
    p.add_argument("--dev-eval-limit", type=int, default=None)
    p.add_argument("--save-every-steps", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=0, help="Optional hard cap on optimizer steps (0 = disabled); useful for benchmark/resume tests")
    p.add_argument("--precision", choices=("auto", "bf16", "fp32", "fp16"), default="auto", help="auto selects bf16 when hardware supports it, else fp32 to prevent FLAN-T5 fp16 NaN overflow on T4")
    p.add_argument("--contrastive-weight", type=float, default=0.50, help="Symmetric InfoNCE pose<->FLAN-T5 alignment weight to prevent output collapse")
    p.add_argument("--freeze-decoder-epochs", type=int, default=0, help="Optional initial epochs freezing FLAN-T5 weights to align pose encoder first")
    p.add_argument("--export-dir", default="", help="Optional path to export backend-loadable candidate bundle")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--cache-dir", default="data/cache/glosl_pose")
    p.add_argument("--cache-max-gb", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Training configuration not found: {cfg_path}")
    training_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    model_cfg = training_cfg.get("model", {})
    backend_cfg = training_cfg.get("backend", {})
    opt_cfg = training_cfg.get("optimization", {})
    eval_cfg = training_cfg.get("evaluation", {})
    ckpt_cfg = training_cfg.get("checkpointing", {})
    args.decoder_model = args.decoder_model or model_cfg.get("decoder_model", "google/flan-t5-base")
    args.epochs = args.epochs if args.epochs is not None else int(opt_cfg.get("epochs", 20))
    args.batch_size = args.batch_size if args.batch_size is not None else int(opt_cfg.get("per_device_batch_size", 2))
    args.accum = args.accum if args.accum is not None else int(opt_cfg.get("grad_accum_steps", 8))
    args.dev_eval_limit = args.dev_eval_limit if args.dev_eval_limit is not None else int(eval_cfg.get("dev_generation_samples", 500))
    args.save_every_steps = args.save_every_steps if args.save_every_steps is not None else int(ckpt_cfg.get("local_every_steps", 200))
    args.num_workers = args.num_workers if args.num_workers is not None else 2
    if args.batch_size <= 0 or args.accum <= 0 or args.epochs <= 0 or args.num_workers < 0:
        raise ValueError("epochs, batch-size and accum must be positive; num-workers cannot be negative")
    if args.save_every_steps <= 0:
        raise ValueError("--save-every-steps must be positive")
    if args.cache_max_gb <= 0:
        raise ValueError("--cache-max-gb must be positive")
    if args.full and not bool(training_cfg.get("hosted_full_train_enabled", False)):
        raise RuntimeError(
            "This configuration intentionally disables --full: the selected distributed backend(s) "
            "and the complete RGB+pose/iSign multimodal training stage have not passed hosted validation. "
            "Do not override this flag as a workaround."
        )
    if args.full and not args.remote_store:
        raise RuntimeError(
            "--full requires an externally mounted durable --remote-store. Kaggle /kaggle/working "
            "is session scratch and does not satisfy cross-session recovery."
        )
    if args.full:
        validate_durable_store(args.remote_store)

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
    is_ddp = backend_name == "cuda_ddp"
    rank, local_rank, world_size, device = _setup_ddp(backend_name)
    is_main = rank == 0
    if is_ddp:
        torch.manual_seed(args.seed + rank)
        np.random.seed(args.seed + rank)
    effective_run_cfg = {
        "yaml": training_cfg,
        "resolved": {
            "decoder_model": args.decoder_model, "epochs": args.epochs,
            "batch_size": args.batch_size, "accum": args.accum,
            "dev_eval_limit": args.dev_eval_limit, "seed": args.seed,
            "save_every_steps": args.save_every_steps, "num_workers": args.num_workers,
            "generation_max_new_tokens": int(eval_cfg.get("max_new_tokens", 64)),
            "generation_num_beams": int(eval_cfg.get("num_beams", 4)),
            "backend": backend_name, "training_stage": "glosl_pose_only_pose_to_text_pretraining",
        },
        "code_contract": "rmcii-training-contract-v2.2",
    }
    cfg_sha = _sha256_bytes(json.dumps(effective_run_cfg, sort_keys=True, default=str).encode("utf-8"))
    ann_path = Path(args.annotations)
    index_path = Path(args.index_csv)
    ann_sha = _sha256_bytes(ann_path.read_bytes()) if ann_path.is_file() else ""
    index_sha = _sha256_bytes(index_path.read_bytes()) if index_path.is_file() else ""
    ds_sha = _sha256_bytes(json.dumps({
        "annotations_sha256": ann_sha, "index_sha256": index_sha,
        "glosl_revision": training_cfg.get("datasets", {}).get("glosl_isl", {}).get("revision"),
        "split": "glosl-splits-v1", "text_filter": "classify_text_quality_v2",
    }, sort_keys=True).encode("utf-8"))

    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    remote = _build_remote_store(args.remote_store or None)

    limit = 0 if args.full else args.pilot_limit
    mode_tag = "FULL_CORPUS" if args.full else f"PILOT_LIMITED_{limit}"
    print(
        f"[RMCII-FULL] mode={mode_tag} stage=glosl_pose_only_pose_to_text_pretraining "
        f"rgb_enabled=False isign_enabled=False backend={backend_name} device={device} resume={args.resume}",
        flush=True,
    )

    # Prefer local tar directory for pilot, indexed Range 206 / staged SSD for --full
    local_tars = sorted(Path(args.local_tar_dir).glob("train-*.tar")) if Path(args.local_tar_dir).is_dir() else []
    dev_tars = sorted(Path(args.local_tar_dir).glob("dev-*.tar")) if Path(args.local_tar_dir).is_dir() else []
    if not args.full and local_tars and dev_tars:
        tr_ds: Any = GloslPoseTarDataset(local_tars, ann_path, max_frames=None, target_stride=1, limit=limit)
        dv_ds: Any = GloslPoseTarDataset(dev_tars, ann_path, max_frames=None, target_stride=1, limit=args.dev_eval_limit)
    else:
        glosl_revision = str(training_cfg.get("datasets", {}).get("glosl_isl", {}).get(
            "revision", "4e73941545f5214a53d224626f277d30db663648"
        ))
        tr_ds = GloSLIndexedDataset(
            ann_path, Path(args.index_csv), split="train", revision=glosl_revision,
            local_tar_dir=Path(args.local_tar_dir), cache_dir=Path(args.cache_dir),
            cache_max_bytes=int(args.cache_max_gb * (1024 ** 3)), max_frames=None, limit=limit,
        )
        dv_ds = GloSLIndexedDataset(
            ann_path, Path(args.index_csv), split="dev", revision=glosl_revision,
            local_tar_dir=Path(args.local_tar_dir), cache_dir=Path(args.cache_dir) / "dev",
            cache_max_bytes=int(args.cache_max_gb * (1024 ** 3)), max_frames=None, limit=args.dev_eval_limit,
        )

    tok = AutoTokenizer.from_pretrained(args.decoder_model, local_files_only=args.offline)
    if args.decoder_model == model_cfg.get("decoder_model"):
        resolved_dec_rev = model_cfg.get("decoder_revision")
    elif args.decoder_model == model_cfg.get("decoder_comparison"):
        resolved_dec_rev = model_cfg.get("decoder_comparison_revision")
    else:
        resolved_dec_rev = None
    if args.offline and resolved_dec_rev:
        # Cached Hugging Face snapshots on Windows/Colab often store refs/main without matching short SHA
        resolved_dec_rev = None
    cfg = RMCIIConfig(
        name=args.run_id,
        d_model=int(model_cfg.get("d_model", 256)),
        nhead=int(model_cfg.get("nhead", 4)),
        conformer_layers=int(model_cfg.get("conformer_layers", 6)),
        temporal_stride=int(model_cfg.get("temporal_stride", 2)),
        dropout=float(model_cfg.get("dropout", 0.15)),
        use_rgb=False,  # GloSL assets here are pose-only; RGB/iSign training is not integrated.
        use_decoder=True, decoder_model=args.decoder_model,
        decoder_revision=resolved_dec_rev,
        local_files_only=args.offline, num_gloss_classes=0,
        freeze_decoder_embeddings=bool(model_cfg.get("freeze_decoder_embeddings", True)),
        max_target_tokens=int(model_cfg.get("max_target_tokens", 128)),
        causal_context=int(backend_cfg.get("max_cache_len", model_cfg.get("max_cache_len", 256))),
        window_frames=int(model_cfg.get("window_frames", 256)),
        window_overlap=int(model_cfg.get("window_overlap", 64)),
        rights_lane="research_noncommercial",
    )
    raw_model = RMCIIModel(cfg).to(device)
    prompt_text = (
        "Translate the meaning of the provided Indian Sign Language sequence into concise, "
        "natural English. Preserve the intended meaning. Do not invent details or add information "
        "that is not supported by the signed sequence."
    )
    raw_model.set_translation_prompt(tok.encode(prompt_text, add_special_tokens=True))
    enc_params = [p for n, p in raw_model.named_parameters() if p.requires_grad and not n.startswith("t5.")]
    dec_params = [p for n, p in raw_model.named_parameters() if p.requires_grad and n.startswith("t5.")]
    model: Any = DDP(
        raw_model,
        device_ids=[local_rank] if device.type == "cuda" else None,
        find_unused_parameters=True,
    ) if is_ddp else raw_model
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": float(opt_cfg.get("lr_pose_fusion_temporal", 3e-4))},
            {"params": dec_params, "lr": float(opt_cfg.get("lr_decoder", 8e-5))},
        ],
        weight_decay=float(opt_cfg.get("weight_decay", 0.01)),
    )
    def _resolve_amp(dev: torch.device, req: str) -> tuple[torch.dtype | None, bool]:
        if dev.type != "cuda" or req == "fp32":
            return None, False
        if req == "bf16":
            return torch.bfloat16, False
        if req == "fp16":
            return torch.float16, True
        # FLAN-T5 activations overflow fp16 (>65504) producing NaN; use bf16 where native, else fp32!
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
        return None, False

    amp_dtype_opt, use_scaler = _resolve_amp(device, args.precision)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    amp_dtype = amp_dtype_opt if amp_dtype_opt is not None else torch.float32
    if is_main:
        print(f"[RMCII-FULL] precision={args.precision} resolved_dtype={amp_dtype} grad_scaler={use_scaler}", flush=True)

    steps_per_ep = max(1, math.ceil(math.ceil(math.ceil(len(tr_ds) / world_size) / args.batch_size) / args.accum))
    total_steps = steps_per_ep * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))

    start_ep = 0
    consumed = 0
    global_step = 0
    best_val = float("inf")

    resume_mode: ResumeMode = args.resume  # type: ignore[assignment]
    if is_main and remote is not None:
        restored_step = restore_latest_remote_checkpoint(remote, f"checkpoints/{args.run_id}", run_dir)
        if restored_step is not None:
            print(f"[RMCII-FULL] restored verified remote checkpoint step={restored_step}", flush=True)
    if is_ddp:
        dist.barrier()
    ckpt_st, resume_kind = load_verified_checkpoint_v2(
        run_dir,
        mode=resume_mode,
        expected_config_sha256=cfg_sha,
        expected_dataset_manifest_sha256=ds_sha,
        expected_world_size=world_size,
    )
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
        best_val = float(ckpt_st.get("best_validation_state", {}).get("best_val_loss", float("inf")))
        if is_main:
            print(f"[RMCII-FULL] RESUMED ({resume_kind}) ep={start_ep} consumed={consumed} step={global_step} world_size={world_size}", flush=True)

    best_state = restore_best_model_v1(
        run_dir, remote_store=remote, remote_prefix=f"checkpoints/{args.run_id}" if remote is not None else None
    )
    if ckpt_st is None and best_state is not None:
        raise RuntimeError(
            "A best-model artifact exists but no compatible full optimizer checkpoint was found. "
            "Refusing a weights-only restart that would silently reset optimizer/sampler state."
        )
    if ckpt_st is not None and np.isfinite(best_val) and best_state is None:
        raise RuntimeError(
            "Checkpoint records a best validation score but its committed best-model weights are missing/corrupt."
        )

    stop_requested = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    def _collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        return collate_glosl(items, tokenizer=tok, max_label_tokens=cfg.max_target_tokens)

    t0 = time.monotonic()
    last_local_save = time.monotonic()
    last_remote_save = time.monotonic()
    local_every_seconds = float(ckpt_cfg.get("local_every_seconds", 300))
    remote_every_seconds = float(ckpt_cfg.get("remote_every_seconds", 600))
    for ep in range(start_ep, args.epochs):
        dec_unfrozen = ep >= args.freeze_decoder_epochs
        if raw_model.t5 is not None:
            for pname, pval in raw_model.t5.named_parameters():
                if dec_unfrozen and cfg.freeze_decoder_embeddings and pname.startswith("shared."):
                    pval.requires_grad = False
                else:
                    pval.requires_grad = dec_unfrozen
        ep_cursor = consumed if ep == start_ep else 0
        if isinstance(tr_ds, GloSLIndexedDataset):
            base_sampler: Sampler[int] = ShardBlockResumableSampler(
                tr_ds, seed=args.seed, epoch=ep, consumed=ep_cursor,
                block_size=max(128, args.batch_size * 32),
            )
        else:
            base_sampler = ResumableIndexSampler(len(tr_ds), seed=args.seed, epoch=ep, consumed=ep_cursor)
        sampler: Sampler[int] = RankShardSampler(base_sampler, rank=rank, world_size=world_size) if is_ddp else base_sampler
        loader_kwargs: dict[str, Any] = {
            "dataset": tr_ds, "batch_size": args.batch_size, "sampler": sampler,
            "collate_fn": _collate, "num_workers": args.num_workers,
        }
        if args.num_workers > 0:
            loader_kwargs.update({"persistent_workers": True, "prefetch_factor": 2})
        if device.type == "cuda":
            loader_kwargs["pin_memory"] = True
        loader = DataLoader(**loader_kwargs)
        model.train()
        opt.zero_grad(set_to_none=True)
        accum_cnt = 0
        ep_consumed = consumed if ep == start_ep else 0
        for batch in loader:
            ep_consumed += len(batch["ids"]) * world_size
            poses = batch["poses"].to(device)
            ts = batch["timestamps"].to(device)
            lens = batch["lengths"].to(device)
            labels = batch["labels"].to(device)
            qw = batch["quality_weights"].to(device)
            amp_context = (
                torch.autocast(device_type="cuda", dtype=amp_dtype_opt)
                if amp_dtype_opt is not None else nullcontext()
            )
            with amp_context:
                out = model(
                    lengths=lens, pose=poses, pose_schema=SCHEMA_GLOSL_543, timestamps=ts, labels=labels,
                    compute_contrastive=(args.contrastive_weight > 0),
                )
                logits = out["translation_logits"]
                t_loss, _ = compute_quality_weighted_translation_loss(logits, labels, qw, label_smoothing=0.05, validate_values=False)
                c_loss = out.get("contrastive_loss", t_loss.new_zeros(()))
                loss = t_loss + args.contrastive_weight * c_loss
                scaled_loss = loss / args.accum
            sync_ctx = model.no_sync() if (is_ddp and (accum_cnt + 1) < args.accum) else nullcontext()
            with sync_ctx:
                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
            accum_cnt += 1
            if accum_cnt >= args.accum:
                if scaler is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg.get("grad_clip_norm", 1.0)))
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg.get("grad_clip_norm", 1.0)))
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum_cnt = 0
                global_step += 1
                if is_main and (global_step % 25 == 0 or global_step == 1):
                    cos_v = raw_model.encoder_cosine_sim_offdiag(out["memory"], out["enc_pad"])
                    print(
                        f"[RMCII-FULL] ep={ep+1}/{args.epochs} step={global_step}/{total_steps} "
                        f"dec_unfrozen={dec_unfrozen} t_loss={float(t_loss.detach()):.4f} "
                        f"c_loss={float(c_loss.detach()):.4f} enc_cos={cos_v:.3f} "
                        f"elapsed={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )
                now_mono = time.monotonic()
                max_steps_hit = args.max_steps > 0 and global_step >= args.max_steps
                local_due = (
                    stop_requested
                    or max_steps_hit
                    or (global_step % args.save_every_steps == 0)
                    or (now_mono - last_local_save >= local_every_seconds)
                )
                if local_due:
                    remote_due = remote is not None and (
                        stop_requested or max_steps_hit or (now_mono - last_remote_save >= remote_every_seconds)
                    )
                    if is_main:
                        payload = {
                            "run_id": args.run_id, "source_git_commit": _git_commit(),
                            "config": cfg.to_dict(), "config_sha256": cfg_sha,
                            "effective_run_config": effective_run_cfg,
                            "model": raw_model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                            "scaler": scaler.state_dict() if scaler is not None else None,
                            "ema_teacher": None, "global_step": global_step, "epoch": ep,
                            "sampler_epoch": ep, "sampler_consumed_global_samples": min(ep_consumed, len(tr_ds)),
                            "dataset_manifest_sha256": ds_sha, "world_size": world_size,
                            "backend": backend_name, "precision": str(amp_dtype),
                            "best_validation_state": {"best_val_loss": best_val},
                            "gradient_accumulation_counter": 0,
                            **capture_rng_states(),
                        }
                        save_atomic_checkpoint_v2(
                            run_dir, payload,
                            remote_store=remote if remote_due else None,
                            remote_prefix=f"checkpoints/{args.run_id}" if remote_due else None,
                            keep_last_n=int(ckpt_cfg.get("keep_last_n", 3)),
                        )
                    if is_ddp:
                        dist.barrier()
                    last_local_save = now_mono
                    if remote_due:
                        last_remote_save = now_mono
                    if max_steps_hit or (stop_requested and ep_consumed < len(tr_ds)):
                        if is_main:
                            print(f"[RMCII-FULL] Graceful mid-epoch exit saved step={global_step} consumed={min(ep_consumed, len(tr_ds))}/{len(tr_ds)}", flush=True)
                        _cleanup_ddp(is_ddp)
                        return

        # Flush a final incomplete accumulation group instead of silently discarding its examples.
        if accum_cnt > 0:
            correction = float(args.accum) / float(accum_cnt)
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.mul_(correction)
            if scaler is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg.get("grad_clip_norm", 1.0)))
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg.get("grad_clip_norm", 1.0)))
                opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            global_step += 1

        if stop_requested and ep_consumed < len(tr_ds):
            if is_main:
                mid_payload = {
                    "run_id": args.run_id, "source_git_commit": _git_commit(),
                    "config": cfg.to_dict(), "config_sha256": cfg_sha,
                    "effective_run_config": effective_run_cfg,
                    "model": raw_model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                    "ema_teacher": None, "global_step": global_step, "epoch": ep,
                    "sampler_epoch": ep, "sampler_consumed_global_samples": min(ep_consumed, len(tr_ds)),
                    "dataset_manifest_sha256": ds_sha, "world_size": world_size,
                    "backend": backend_name, "precision": str(amp_dtype),
                    "best_validation_state": {"best_val_loss": best_val},
                    "gradient_accumulation_counter": 0,
                    **capture_rng_states(),
                }
                save_atomic_checkpoint_v2(
                    run_dir, mid_payload, remote_store=remote,
                    remote_prefix=f"checkpoints/{args.run_id}" if remote is not None else None,
                    keep_last_n=int(ckpt_cfg.get("keep_last_n", 3)),
                )
                print(f"[RMCII-FULL] Graceful mid-epoch stop saved consumed={min(ep_consumed, len(tr_ds))}/{len(tr_ds)}", flush=True)
            if is_ddp:
                dist.barrier()
            _cleanup_ddp(is_ddp)
            return

        # Validate each epoch with teacher-forced weighted loss before saving epoch-complete state.
        raw_model.eval()
        val_losses: list[float] = []
        val_loader = DataLoader(
            dv_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate,
            num_workers=args.num_workers, persistent_workers=(args.num_workers > 0),
            prefetch_factor=2 if args.num_workers > 0 else None,
        )
        with torch.no_grad():
            for val_batch in val_loader:
                vposes = val_batch["poses"].to(device)
                vts = val_batch["timestamps"].to(device)
                vlens = val_batch["lengths"].to(device)
                vlabels = val_batch["labels"].to(device)
                vweights = val_batch["quality_weights"].to(device)
                with (torch.autocast(device_type="cuda", dtype=amp_dtype_opt) if amp_dtype_opt is not None else nullcontext()):
                    venc = raw_model.encode_sequence(
                        lengths=vlens, pose=vposes, pose_schema=SCHEMA_GLOSL_543, timestamps=vts
                    )
                    vlogits = raw_model.forward_translation_logits(venc["memory"], venc["enc_pad"], vlabels, validate_memory=False)
                    vloss, _ = compute_quality_weighted_translation_loss(
                        vlogits, vlabels, vweights, label_smoothing=0.0, validate_values=False
                    )
                val_losses.append(float(vloss.detach().float().cpu()))
        val_loss = float(np.mean(val_losses)) if val_losses else float("inf")
        if is_ddp:
            t_vl = torch.tensor([val_loss], dtype=torch.float64, device=device)
            dist.all_reduce(t_vl, op=dist.ReduceOp.SUM)
            val_loss = float(t_vl.item() / world_size)
        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            if is_main:
                best_marker = save_best_model_v1(
                    run_dir,
                    raw_model.state_dict(),
                    epoch=ep + 1,
                    validation_loss=val_loss,
                    remote_store=remote,
                    remote_prefix=f"checkpoints/{args.run_id}" if remote is not None else None,
                )
                print(
                    f"[RMCII-FULL] committed_best_model epoch={ep+1} "
                    f"sha256={best_marker['weights_sha256'][:12]}",
                    flush=True,
                )
            best_state = {
                "format_version": 1, "epoch": ep + 1,
                "validation_loss": val_loss, "model": raw_model.state_dict(),
            }
        if is_main:
            print(
                f"[RMCII-FULL] epoch_dev_loss={val_loss:.6f} best_dev_loss={best_val:.6f} "
                f"best_improved={improved}",
                flush=True,
            )
        raw_model.train()

        # Epoch boundary checkpoint
        consumed = 0
        if is_main:
            payload = {
                "run_id": args.run_id, "source_git_commit": _git_commit(),
                "config": cfg.to_dict(), "config_sha256": cfg_sha,
                "effective_run_config": effective_run_cfg,
                "model": raw_model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "ema_teacher": None, "global_step": global_step, "epoch": ep + 1,
                "sampler_epoch": ep + 1, "sampler_consumed_global_samples": 0,
                "dataset_manifest_sha256": ds_sha, "world_size": world_size,
                "backend": backend_name, "precision": str(amp_dtype),
                "best_validation_state": {"best_val_loss": best_val},
                "gradient_accumulation_counter": 0,
                **capture_rng_states(),
            }
            marker = save_atomic_checkpoint_v2(
                run_dir, payload, remote_store=remote,
                remote_prefix=f"checkpoints/{args.run_id}" if remote is not None else None,
                keep_last_n=int(ckpt_cfg.get("keep_last_n", 3)),
            )
            print(f"[RMCII-FULL] ep={ep+1}/{args.epochs} step={global_step} committed={marker['checkpoint_sha256'][:12]} elapsed={time.monotonic()-t0:.1f}s", flush=True)
        if is_ddp:
            dist.barrier()
        last_local_save = time.monotonic()
        if remote is not None:
            last_remote_save = last_local_save
        if stop_requested:
            if is_main:
                print(f"[RMCII-FULL] Graceful epoch-boundary stop saved step={global_step}", flush=True)
            _cleanup_ddp(is_ddp)
            return

    # Evaluate the committed best validation checkpoint on rank 0 only.
    if is_main:
        best_state = restore_best_model_v1(
            run_dir, remote_store=remote, remote_prefix=f"checkpoints/{args.run_id}" if remote is not None else None
        )
        if best_state is None:
            raise RuntimeError("Training finished without a committed best-model checkpoint.")
        raw_model.load_state_dict(best_state["model"])
        raw_model.eval()
        dv_loader = DataLoader(
            dv_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate,
            num_workers=args.num_workers, persistent_workers=(args.num_workers > 0),
            prefetch_factor=2 if args.num_workers > 0 else None,
        )
        refs: list[str] = []
        hyps: list[str] = []
        with torch.no_grad():
            for batch in dv_loader:
                enc = raw_model.encode_sequence(
                    lengths=batch["lengths"].to(device), pose=batch["poses"].to(device),
                    pose_schema=SCHEMA_GLOSL_543, timestamps=batch["timestamps"].to(device),
                )
                gen = raw_model.generate_translation(
                    enc["memory"], enc["enc_pad"],
                    max_new_tokens=int(eval_cfg.get("max_new_tokens", 64)),
                    num_beams=int(eval_cfg.get("num_beams", 4)),
                )
                refs.extend(batch["texts"])
                hyps.extend(tok.batch_decode(gen, skip_special_tokens=True))
        metrics = compute_generation_metrics(refs, hyps)
        raw_model.trained_heads["translation"] = True
        samples = [{"ref": r, "hyp": h} for r, h in list(zip(refs, hyps, strict=True))[:5]]
        summary = {
            "run_id": args.run_id, "mode": mode_tag, "training_stage": "glosl_pose_only_pose_to_text_pretraining",
            "rgb_enabled": False, "isign_enabled": False, "backend": backend_name, "world_size": world_size,
            "global_step": global_step, "best_dev_teacher_forced_loss": best_val,
            "best_model_epoch": int(best_state["epoch"]),
            "contrastive_weight": args.contrastive_weight,
            "freeze_decoder_epochs": args.freeze_decoder_epochs,
            "rights_lane": "research_noncommercial",
            "promotion_state": "candidate_not_promoted",
            "head_status": raw_model.head_status(),
            "metrics_dev": metrics,
            "sample_generations": samples,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if args.export_dir:
            from .train_multimodal import export_candidate_bundle
            export_candidate_bundle(run_dir, cfg, [], summary, best_state, Path(args.export_dir))
        print(f"[RMCII-FULL] DONE {json.dumps(summary)}", flush=True)
    if is_ddp:
        dist.barrier()
    _cleanup_ddp(is_ddp)


if __name__ == "__main__":
    main()
