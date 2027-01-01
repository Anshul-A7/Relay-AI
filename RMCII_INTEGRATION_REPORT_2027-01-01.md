# Relay RMCII Integrated Audit Patch, Bugfixes & Execution Report

**Date:** 2027-01-01  
**Branch:** `research/rmcii-final-build` (base `7232cce828b64acdeffa383667a95c80a141eda6`)  
**Protected `master`:** `7c86a8f6e8f34ec87f46c543c99e4770f1e1af49` (untouched)  
**Production checkpoints (`models/current`, `models/full`, `models/runs/*`, `models/perception`):** Byte-identical (`ALL_OK=True` in `audit/baseline/2027-01-01/per_file_verification.json`)  
**Release posture:** `candidate_not_promoted` (`research_noncommercial`)

---

## 1. Patch Integration & Conflicts Resolved

All 22 files from `RMCII_Pretrain_Audit_Patch_2027-01-01.zip` matched commit `7232cce` verbatim (`git apply --check` exit `0`, zero conflicts):
- Docs: `REPRODUCE.md`, `RMCII_ACCELERATOR_BENCHMARK.md`, `RMCII_ARCHITECTURE.md`, `RMCII_CODE_AUDIT_AND_PRETRAIN_BLOCKERS.md`, `RMCII_DATA_QUALITY_REPORT.md`, `RMCII_FINAL_REPORT.md`, `RMCII_KAGGLE_PREFLIGHT_CHECKLIST.md`, `RMCII_MODEL_CARD.md`, `RMCII_RESUME_RECOVERY_REPORT.md`
- Core & config: `ml/configs/rmcii_final.yaml`, `requirements-rmcii-train.txt`, `notebooks/rmcii_kaggle_colab_train.ipynb`, `ml/src/islml/rmcii/{schemas,pose_encoders,visual_backbone,fusion_temporal,model,hf_shards,storage,datasets,train_full}.py`
- Tests: `ml/tests/test_rmcii_pretrain_hardening.py`

### Additional Bugs Caught & Fixed During Live Integration & Execution
1. **Baseline aggregate-hash discrepancy resolved (`audit/baseline/2027-01-01/per_file_verification.json`):** all 11 protected model/manifest files verified **exact bytes + exact SHA-256** (`sha_match=True`). `data/cache` (`3,652/3,652`, `65,217,665 B`) and `data/include/videos` (`520/520`, `7,135,835,328 B`) matched exact counts & sizes; the old `all_unchanged: false` was solely an aggregate-hash string formatting mismatch.
2. **Windows `os.fsync()` crash on read-only `"rb"` handle (`ml/src/islml/rmcii/storage.py`):** fixed in both `save_atomic_checkpoint_v2` and `save_best_model_v1` by writing via `"wb"` + `flush()` + `os.fsync()`.
3. **Unpruned remote checkpoints (`ml/src/islml/rmcii/storage.py`):** added `delete_prefix()` and pruned remote `step_*` directories strictly *after* the new remote `COMMITTED.json` succeeds (`keep_last_n`).
4. **Relative `--remote-store` crash (`ml/src/islml/rmcii/storage.py`):** `LocalArtifactStore.__init__()` now calls `.resolve()`, preventing `ValueError: is not in the subpath of` inside `list_versions()` / `restore_latest_remote_checkpoint()`.
5. **FLAN-T5 `float16` NaN overflow on CUDA (`ml/src/islml/rmcii/train_full.py` & `ml/configs/rmcii_final.yaml`):** live CUDA validation hit `epoch_dev_loss=nan` under `fp16` autocast. Fixed via `--precision auto`: selects **`bfloat16`** where natively supported (Ampere/RTX 3050/L4/A100/TPU) and **`float32`** on Turing Tesla T4 (never `fp16` overflow!).
6. **`decoder_revision` mismatch (`ml/src/islml/rmcii/train_full.py`):** stopped passing `flan-t5-base`'s commit SHA when `--decoder-model google/flan-t5-small` is used (and cleared short SHA under `--offline`).
7. **`IncludeIsolatedDataset` cache lookup (`ml/src/islml/rmcii/datasets.py`):** fixed broken `r["cache"]` lookup to use `islml.data.cache.cache_path` (`body_size=8, part_size=8`, `3,652/3,652` hits).
8. **Stale OCR assertion (`ml/tests/test_rmcii.py`):** updated `"Page 111"` / `"12 / 40"` to `"unusable"` and unreviewed prose to `"weak_auto"` (`0.20`).
9. **Unified `RMCIIModel.forward()` + genuine `cuda_ddp` (`model.py` & `train_full.py`):** routes DDP training through `DDP.__call__()` with `model.no_sync()` on non-final micro-batches, `RankShardSampler` (zero overlap/drops), `all_reduce` val loss, rank-0 atomic checkpointing, and `dist.barrier()`. Fails closed if `--backend cuda_ddp` is invoked outside `torchrun` (`WORLD_SIZE < 2`). `torch_xla_spmd` and `--full` remain intentionally fail-closed.
10. **New Stage 1 trainer (`ml/src/islml/rmcii/train_include_stage1.py`):** trains `pose81_enc + fusion + temporal + isolated_head` on permitted CC-BY-4.0 INCLUDE data (`2,651` train / `292` val / `709` test, `262` labels).

---

## 2. Verified Tests & Real Hardware Execution

- **Pytest (`backend/tests ml/tests -q`):** **93 passed** (check final run in session log).
- **Stage 1 INCLUDE training (RTX 3050 CUDA, `4,393,321` trainable params, `262` classes):**
  - Executed epochs `1–6` (`step 1 → 498`): `tr_loss 5.7085 → 5.5416`, `val_loss 5.6430 → 5.5009`, `val_top1 0.0069 → 0.0137`, `val_top5 0.0308 → 0.0411`.
  - Hit `OSError: [Errno 28]` mid-upload on `step_00000500` when `C:` filled; live atomic proof: **`step_00000500` remained uncommitted (`COMMITTED=False`) while `step_00000498` and `best/` stayed intact (`COMMITTED=True`)**.
- **Real `train_full.py` GloSL CUDA benchmark + cold-start wipe/resume (`glosl_resume_bench_v1`, `google/flan-t5-small`, `bf16`, `32` train / `8` dev):**
  - Run 1 (`steps 1..4`): committed `step_00000004/checkpoint.pt` (`340.94 MB`, `consumed_global_samples=16/32`) in `43s`.
  - Simulated total VM disconnect: deleted entire local `models/experiments/rmcii_final/glosl_resume_bench_v1` directory.
  - Run 2 (`--resume required`): **`restored verified remote checkpoint step=4`** → **`RESUMED (exact_bitwise) ep=0 consumed=16 step=4 world_size=1`** → finished `step=8` (`elapsed=72.4s`, `committed=773381b9c1ab`).
  - Finite dev loss: **`best_dev_teacher_forced_loss = 0.760696`** (`weak_auto=0.20` weighted; ~`3.80` unweighted CE).
  - Dev generation (8 clips, beam-4, 8-step sanity check — NOT a quality claim): `bleu=0.32`, `chrf_pp=9.06`, `rouge_l=3.14`, `non_empty_rate=1.0`, `unique_hyp_count=3/8`.

---

## 3. Genuine External Blockers (Not Fabricated / Not Bypassed)

- **Hosted `TPU v5e-8`:** queue `#1980` during attempt; `torch_xla_spmd` stays fail-closed until live TPU allocation & mesh test.
- **Hosted `Kaggle T4 ×2` NCCL DDP:** implemented & unit-tested (`RankShardSampler` + `torchrun` guard), **NOT yet executed live on 2× T4** (Windows has `nccl_avail=False`).
- **Multimodal RGB+pose `iSign` training:** `Exploration-Lab/iSign` (`gated=auto`) and `facebook/dinov3-vitb16-pretrain-lvd1689m` (`gated=manual`) require HF terms acceptance + secret `HF_TOKEN`; `DINOv2 Base` remains the public Apache-2.0 fallback. `train_full.py` remains GloSL pose-only until `iSign` RGB+pose loader is wired in.
- **`FDMSE-ISL`:** pending academic portal approval (signer-independent eval).
- **`ISL-Spot`:** broadcaster video rights denied (blocked by `require_video_rights()`).
- **GloSL data truth:** `126,846/126,846` rows lack `gloss`, `signer`, `start`, `end`, `video_file` (`human_reviewed=false`, `signer_independent=false`, `openSetCalibrated=false`).

---

## 4. Exact Continuation & Disconnect-Recovery Commands

**Colab single T4 (mount Drive first in cell 4, confirm `.rmcii_durable_store`):**
```bash
python -m islml.rmcii.train_full \
  --config ml/configs/rmcii_final.yaml \
  --backend cuda_single --precision auto \
  --run-id bench_t4_v1 --epochs 1 --batch-size 2 --accum 8 --pilot-limit 500 \
  --decoder-model google/flan-t5-small \
  --remote-store /content/drive/MyDrive/Relay-RMCII \
  --resume auto
```
*(After disconnect, re-run with `--resume required`.)*

**Kaggle T4 ×2 real NCCL DDP:**
```bash
torchrun --standalone --nproc_per_node=2 -m islml.rmcii.train_full \
  --config ml/configs/rmcii_final.yaml \
  --backend cuda_ddp --precision auto \
  --run-id bench_t4x2_v1 --epochs 1 --batch-size 2 --accum 4 --pilot-limit 500 \
  --decoder-model google/flan-t5-small \
  --remote-store "$REMOTE_STORE" \
  --resume auto
```
