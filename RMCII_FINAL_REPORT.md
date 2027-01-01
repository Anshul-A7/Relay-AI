# Relay RMCII — Final Engineering Implementation Report

**Date:** 2027-01-01  
**Branch:** `research/rmcii-final-build` (branched cleanly from `b4f0aef36146b3fe0154838755350d46f629fe6a`)  
**Protected `master`:** `7c86a8f6e8f34ec87f46c543c99e4770f1e1af49` (untouched)  
**Production checkpoints (`models/current`, `models/full`, `models/runs/*`, `models/perception`):** Untouched  
**Release status:** **`candidate_not_promoted`** (`research_noncommercial` lane)

---

## 1. Exact Modules Upgraded & Built

| File | Changes Completed |
|---|---|
| `ml/src/islml/rmcii/schemas.py` | Extended `RightsEntry` metadata, `require_video_rights()` (blocks `ISL-Spot` raw pixels), `require_schema_shape()`, schema-aware aspect-preserving `extract_region_crops()` & `extract_region_crops_with_bounds()` (`553` & `543`, letterbox-undo, zeroed missing masks), backward-compatible `extract_region_crops_553()`. |
| `ml/src/islml/rmcii/pose_encoders.py` | `AdaptiveGraphBlock` (learnable edge importance + landmark ID embeddings), `StructuredFaceEncoder` with verified MediaPipe FaceMesh contour topology (`468` vs `478` refined iris, **no** empty `edges=()`), `compute_time_aware_kinematics()` (real `timestamps`/`fps`, masked missing endpoints), bone/angle geometry channels, torso-anchor cue, strict separate `553`/`543`/`81` adapters. |
| `ml/src/islml/rmcii/visual_backbone.py` | `DINOVisualBackbone` (`facebook/dinov3-vitb16-pretrain-lvd1689m` primary gated / `facebook/dinov2-base` public fallback, register-token aware, pure-PyTorch `LoRALinear` on late blocks), `LandmarkGroundedRegionEncoder` (explicit spatial box patch masks + `0.0` outside-box leakage!), shared-weight crop encoder (`global_plus_crops`), `SignDINOPretrainer` (EMA teacher/student + landmark-masked local views). |
| `ml/src/islml/rmcii/fusion_temporal.py` | `RegionAlignedCrossModalFusion` (per-region bidirectional token cross-attention, **hard `frame_valid = has_rgb_any | has_pose_any`** fixing the old `0.5/0.5` softmax bug!), strictly causal left-only downsampling (`down_kernel=3, stride=1` explicit left padding + exact `stride_rem` tracking), `StreamingState` (incl. `pose_tail`/`ts_tail`, `kv_caches`, `conv_caches`, `pos_offset`), `LongSequenceWindowAggregator` (2,370+ frames, zero silent truncation). |
| `ml/src/islml/rmcii/model.py` | Retained verified FLAN-T5 `RMSNorm` scale bridge (`~0.107 std`), `compute_quality_weighted_translation_loss()` (exact per-example/per-token weighted CE), `forward_translation_logits()`, `head_status()` honesty map, end-to-end stateful `forward_chunk()` (`pose_plus_temporal_max_abs_diff = 0.000858` on real `543×4` clip!). |
| `ml/src/islml/rmcii/hf_shards.py` | `parse_glosl_index_csv()`, strict `HTTP 206 Partial Content` + `Content-Range` check (refuses `200` append), `Retry-After` on 429, immediate `PermissionError` on 401/403, atomic `.partial -> .complete` with SHA-256, `LRUShardCache`, zero `HF_TOKEN` logging. |
| `ml/src/islml/rmcii/storage.py` | `PersistentArtifactStore` protocol, `LocalArtifactStore` / `ColabDriveStore` (`os.fsync` write-mode safe), atomic v2 checkpoint (`COMMITTED.json` written LAST, SHA corruption rejected, `config_sha256` / `dataset_manifest_sha256` / `world_size` guards, `keep_last_n=3`, full RNG capture/restore). |
| `ml/src/islml/rmcii/datasets.py` | `PoseRecordDecoder` (returns `arr`, `timestamps`, no silent truncation), `classify_text_quality_v2()`, `deduplicate_cross_source()`, `assert_video_ref_disjoint()`, `GloSLIndexedDataset` (local tar or live HTTP `206` via `index.csv`), `ISignVideoPoseDataset` (gated), `IncludeIsolatedDataset` (read-only 81-pt), `ResumableIndexSampler` (skips only consumed samples). |
| `ml/src/islml/rmcii/train_full.py` + `ml/configs/rmcii_final.yaml` | Planned backend flags are present but `cuda_ddp` and `torch_xla_spmd` now fail closed because DDP/SPMD are not implemented in this snapshot. Config sets `hosted_full_train_enabled: false`; `--full` is blocked until the multimodal path and hosted backend gates pass. |
| `notebooks/rmcii_kaggle_colab_train.ipynb` | Kaggle TPU `v5e-8` / `T4 ×2` & Colab preflight notebook reading `HF_TOKEN` strictly from Secrets (`HF_TOKEN present: True/False` only). |
| `backend/islserver/app.py` + `ml/src/islml/runtime.py` | Local model switcher exposes all 5 slots (`experimental`, `lite`, `v2_geom` (`isl-mc-v2`), `v1_bal` (`isl-mc-v1`), plus honestly disabled `rmcii_v2` pilot card returning `400`). |

## 2. Verification & Measured Results

- **Pytest (`backend/tests ml/tests`):** **`76 passed in 21.98s`** (incl. all 19 new `ml/tests/test_rmcii_spec.py` acceptance tests covering Sections 2.1–2.6 & 5.6.9).
- **Frontend:** `npx tsc --noEmit` exit `0`; `npx vitest run` **`8 passed (8)`**.
- **Live HTTP `206` Range fetch:** `1782bea75c7d-1` (`offset=512, size=995,957 B`) → `206 Partial Content`, `2,566.1 ms`, decoded `(113, 543, 4)` @ `25.0 fps`, `ts_end=4.48s`.
- **Real end-to-end stateful streaming parity (`RMCII_STREAMING_BENCHMARK.json`):** `16`-frame chunks on RTX 3050 CUDA → **`p50=91.24 ms`**, **`p95=109.43 ms`**, **`peak_vram_mb=187.2 MB`**, **`temporal_stream_vs_causal_max_abs_diff=0.000858`**, **`pose_plus_temporal_max_abs_diff=0.000858`** (fixed from `1.005834` by caching 2-frame `pose_tail`/`ts_tail`!).
- **Live switcher HTTP test:** `/api/models` listed 5 slots; `experimental`, `lite`, `v2_geom`, `v1_bal` all switched & inferred cleanly; `rmcii_v2` cleanly returned `400`.

## 3. Genuine External Blockers (Honest Status — Not Trained / Not Fabricated)

1. **Full hosted training NOT yet executed:** Full `232.38 GB` `pedroodb/glosl-isl` + `iSign` + `DINOv3` training requires Kaggle (`TPU v5e-8` / `T4 ×2`) or Colab (`T4` / `v5e-1`) + 300–500-step benchmark gate.
2. **`facebook/dinov3-vitb16-pretrain-lvd1689m`:** `gated=manual` (requires license acceptance + `HF_TOKEN` secret).
3. **`Exploration-Lab/iSign`:** `gated=auto` (requires terms acceptance + `HF_TOKEN` secret).
4. **`FDMSE-ISL`:** Pending academic portal approval (needed for official 20-signer signer-independent evaluation).
5. **`ISL-Spot / Every Sign Counts`:** Video rights belong to original broadcasters (blocked in code by `require_video_rights()`).
6. **Human Deaf/ISL signer review:** Not performed (`human_reviewed=false`).
7. **Open-set / non-sign negative calibration:** Not performed (`openSetCalibrated=false`).
8. **Empty fields in GloSL:** `126,846/126,846` rows lack `gloss`, `signer`, `start`, `end`, `video_file` (`signer_independent=false`).


## 5. Post-archive source audit addendum

The follow-up audit against the uploaded source archive added schema/cropper validation, sparse graph aggregation and frame chunking, visual ROI missing-region enforcement, causal cache-window parity, FLAN-T5 instruction conditioning, absolute quality-weight attenuation, OCR filtering, indexed shard coalescing/cache, strict resumable range validation, verified remote checkpoint restore, and separately committed best-model weights. See `RMCII_CODE_AUDIT_AND_PRETRAIN_BLOCKERS.md` for file-level findings and exact verification scope.

**Important correction to the original implementation report:** the existence of `cuda_ddp` and `torch_xla_spmd` command-line choices is not evidence those execution backends are implemented. They are explicitly rejected in the patched trainer. The active trainer is pose-only GloSL pretraining; it does not activate RGB, iSign, DINO, gloss, spotting, fingerspelling, or non-manual supervision. Do not use the term "multimodal full training" for this stage.

## 6. Baseline manifest discrepancy discovered in follow-up audit

The separate manifest archive's `audit/baseline/2027-01-01/final_verification.json` says `all_unchanged: false`; `data/cache` and `data/include/videos` are marked `hash_match: false`, while model-directory aggregate hashes differ despite `ok: true` / `hash_match: true`. The follow-up source patch contains no production weights or protected data directories, but the original baseline must be rechecked with deterministic per-file SHA-256 before claiming byte-identical preservation.
