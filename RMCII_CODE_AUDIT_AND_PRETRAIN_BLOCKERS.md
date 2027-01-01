# Relay RMCII Source Audit and Pre-Training Patch Report

**Audit target:** `RMCII_FINAL_SOURCE.zip` supplied in this conversation  
**Patch base:** exact uploaded source archive (SHA-256 recorded in `RMCII_PATCH_MANIFEST.json`)  
**Requested branch/commit:** user-reported `research/rmcii-final-build` / `7232cce828b64acdeffa383667a95c80a141eda6`  
**Git verification:** the uploaded ZIP has no `.git` directory, so the branch name and commit hash could not be independently verified from the archive. This patch is generated against the uploaded archive contents, not against a guessed Git tree.  
**Release posture:** `NO-GO` for hosted `--full` in this snapshot.

## Executive result

The source has useful foundations, including schema-specific pose handling, region-aligned fusion, a resumable range reader, checkpoint artifacts, and stateful streaming. However, the submitted reports did not mean the hosted full-training paths were launch-ready. This audit found and hardened several implementation gaps, and deliberately made the training entry point fail closed where it still lacks a genuine multi-device implementation.

**Do not run `--full` yet.** The current trainer is GloSL pose-only pose-to-text pretraining. It does not train the intended RGB + pose multimodal system, does not consume the iSign dataset, and does not activate DINOv2/DINOv3. In addition, the current source snapshot does not implement real CUDA DDP for T4 ×2 or XLA SPMD mesh/sharding for TPU v5e-8. The config and trainer now explicitly block `--full` rather than silently running a single GPU or a non-SPMD XLA device.

## Files audited and changes

| File | Audit finding / change |
|---|---|
| `ml/src/islml/rmcii/schemas.py` | Kept 543 / 553 / legacy 81 schemas distinct. Added strict one-frame cropper input validation, RGB frame channel/size checks, valid crop size, confidence threshold, finite letterbox offsets/scale, and source-frame dimensions. Prevents a batched `[T,V,4]` tensor from being misread as a single-frame landmark array. |
| `ml/src/islml/rmcii/pose_encoders.py` | Replaced dense all-pairs graph aggregation with padded sparse anatomical neighbour lists. Added bounded temporal frame processing (128 frames/chunk) and non-reentrant activation checkpointing for graph blocks. Kinematics are computed across the full clip before chunking, so chunk boundaries do not lose velocity/acceleration context. Invalid/non-monotonic time deltas are masked rather than clamped into fabricated motion. |
| `ml/src/islml/rmcii/visual_backbone.py` | ROI tokens are now marked missing when no valid landmark-derived bounds are supplied. A missing region no longer receives an entire-image patch mask and masquerades as grounded. Shared crop execution uses static crop slots instead of data-dependent boolean gather/scatter, improving compiler friendliness at the cost of computing masked placeholder crops too. This requires real accelerator throughput/memory benchmarking. |
| `ml/src/islml/rmcii/fusion_temporal.py` | Removed data-dependent boolean gather/scatter from region fusion. Offline causal attention now enforces the same maximum context window as streaming attention. Stateful chunk parity was tested beyond the cache limit, not just on a single short chunk. |
| `ml/src/islml/rmcii/model.py` | Added a fixed natural-language ISL-to-English instruction encoded by the FLAN-T5 encoder and concatenated to projected pose memory. Training and generation share the same conditioning path. T5 KV caching is disabled during training and gradient checkpointing is enabled where supported. Corrected quality-weight normalization so a uniform `0.20` weak-auto batch is attenuated to 20% gradient scale instead of being normalized back to full strength. |
| `ml/src/islml/rmcii/hf_shards.py` | Resumable downloads verify HTTP `206`, the exact `Content-Range` start/end/total and response length before appending. HTTP `200` when a Range request is ignored restarts the partial file from byte zero. `401/403` fail immediately, `429` honours `Retry-After`, and completed files are hash-verified before atomic publication. |
| `ml/src/islml/rmcii/storage.py` | Hardened artifact path containment and checkpoint fsync/commit-marker verification. Added remote checkpoint discovery/restore with marker-first and SHA-verified payload fetch, plus a separate atomically committed best-validation model artifact. A new-session resume can now restore model/optimizer/scheduler/scaler/RNG state from a verified remote checkpoint. |
| `ml/src/islml/rmcii/datasets.py` | Added bounded local pose caching and coalescing of nearby examples from the same shard into fewer HTTP Range requests. Corrected OCR regex escaping and expanded detection for embedded `Page N` furniture. Unreviewed natural-language GloSL captions are now `weak_auto` (0.20), not `silver_source` (0.75), because the audited rows lack gloss/signer/timing/video linkage and semantic alignment is not independently verified. OCR/page furniture remains excluded. Target clipping preserves EOS. |
| `ml/src/islml/rmcii/train_full.py` | YAML values are parsed and actually applied for model depth, optimizer settings, batch/accumulation, decoder revision, generation settings, data revision, and checkpoint intervals. The incomplete accumulation group is flushed correctly. Validation saves a separate best-model artifact, and final generation evaluates that best checkpoint rather than the final epoch by default. The trainer now fails closed for unsupported `cuda_ddp` and `torch_xla_spmd`, and `--full` is blocked by config plus a persistent-store attestation marker. |
| `ml/configs/rmcii_final.yaml` | Added explicit scope labels: `glosl_pose_only_pose_to_text_pretraining`, `rgb_enabled: false`, `isign_enabled: false`, and `hosted_full_train_enabled: false`. Added the GloSL unverified-caption and non-signer-independent status, and the durable-store marker contract. |
| `notebooks/rmcii_kaggle_colab_train.ipynb` | Replaced the stale commented-out install/launch cells. Detects Kaggle vs Colab correctly, mounts Colab Drive before looking for a Drive-hosted ZIP, uses safe ZIP extraction, installs training-only dependencies without replacing platform `torch` / `torch_xla`, checks manifest/config and persistent storage, and reports the multi-device blocker. It is a **preflight notebook**, not a full-training launcher. |
| `requirements-rmcii-train.txt` | Added the missing training-only runtime dependencies (`transformers`, `sentencepiece`, `sacrebleu`, `PyYAML`, `huggingface_hub`, `pose-format`) without pinning or replacing platform CUDA/TPU builds. |
| `ml/tests/test_rmcii_pretrain_hardening.py` | Added 13 focused regression tests for text filtering, weak-caption quality, schema guards, graph gradients, streaming parity beyond cache length, visual grounding masks, quality-loss attenuation, HTTP range resume/restart, checkpoint restore, best-model restore, and artifact path traversal. |

## Verification performed in this audit environment

- Python syntax compilation: **10 relevant Python files passed**.
- YAML parse: passed.
- Notebook JSON parse and compilation of all 6 code cells: passed.
- New targeted regression suite: **13 passed**.
- Long-context causal offline vs streaming test: 93 input frames, stride 2, cache length 7, chunks of 13; maximum output difference approximately `5.96e-7`. The offline API returns a **pad mask** while streaming returns a **valid mask**, so the comparison correctly uses `~offline_pad == stream_valid`.
- Sparse graph synthetic forward/backward test: finite output and finite gradients.
- Visual grounding synthetic test: global token valid; all four ROI tokens invalid when no region bounds are supplied.
- HTTP downloader tests: mocked exact `206` append, wrong-offset `206` rejection without append, and `200` restart from byte zero.
- Checkpoint tests: local filesystem remote-store round-trip restores a SHA-verified committed checkpoint and a separate best-model artifact.

**Not verified here:** Kaggle T4 ×2, Kaggle TPU v5e-8, Colab TPU v5e-1, real Google Drive persistence, actual DINOv2/DINOv3 image features, real FLAN-T5-base generation, the full live 233-shard coalesced prefetch path, full 76-test suite from the user's environment, and any hosted training. The current Python audit environment does not have the full production dependency/runtime stack. The 13 tests are synthetic/local regression tests, not a replacement for the user's previously reported 76-test suite or hosted acceptance tests.

## Critical remaining blockers

1. **Distributed backends are not implemented in this source snapshot.** `cuda_ddp` is rejected because distributed process-group initialization and gradient synchronization are absent. `torch_xla_spmd` is rejected because `xr.use_spmd`, a mesh, and `mark_sharding` are not integrated. Do not set the config gate to true to bypass this.
2. **The actual multimodal trainer is not integrated.** `train_full.py` explicitly sets `use_rgb=False`; it does not build/use the iSign RGB+pose dataset or invoke the DINO backbone. Its `--full` would mean full GloSL pose-only pretraining, not the requested end-to-end RGB + pose RMCII system.
3. **GloSL translation supervision is weak and unreviewed.** The supplied data-quality report says all 126,846 annotation rows have empty `gloss`, `gloss_type`, `signer`, `start`, `end`, and `video_file` fields. The new policy weights natural captions at 0.20 and excludes detected OCR/markup, but this cannot prove semantic sign-to-caption alignment. A language prompt cannot repair missing annotation truth.
4. **Human signer/linguist review and signer-independent evaluation remain absent.** The report flags `human_reviewed=false` and `signer_independent=false`. FDMSE-ISL access is still pending.
5. **Gated access remains external.** iSign requires terms acceptance and an HF token; DINOv3 requires separate manual license acceptance. DINOv2 remains the public fallback. ISL-Spot annotations do not authorize use of the original broadcaster video pixels.
6. **Open-set rejection is not calibrated.** Non-sign negatives and the relevant consented evaluation set are still required.
7. **Resume is checkpoint-exact, not zero-loss after every possible hard disconnect.** A graceful SIGTERM/SIGINT saves at an optimizer boundary. A sudden VM death can lose work since the last successfully committed remote checkpoint. The configured remote interval is 600 seconds; the checkpoint upload itself must be timed on the hosted filesystem. `--resume required` should be used when reconnecting to a run expected to have a checkpoint. Do not interpret a scratch-disk copy as durable.
8. **Test-set generation is not yet a signed-off translation benchmark.** The trainer's final generation report is based on its configured dev sample. Require a fixed untouched test evaluation plus Deaf signer review before making quality or promotion claims.

## Training-time answer

The code audit/patch deliverables are complete in this response. **Full-training wall time is not honestly estimable yet.** There has been no hosted 300–500 optimizer-step benchmark on either T4 ×2 or TPU v5e-8. The previous local RTX 3050 pose-only pilot is not an extrapolatable throughput measurement for the intended multimodal model. Once the correct backend and full multimodal data path exist, benchmark warm steps, first-step compile overhead, data wait time, validation generation, checkpoint upload/restore, and memory on both hosted choices; then estimate full epochs from measured examples/second with a safety margin.

## Patch application

The patch ZIP contains only changed/new source files, config, notebook, tests, and reports. Unzip it into the root of a clean checkout matching the uploaded `RMCII_FINAL_SOURCE.zip`, review the diff, run the full local suite, and keep the branch separate from `master` and production checkpoints.


## Additional findings from the separate manifest archive

The separate `RMCII_FINAL_DATA_MANIFESTS.zip` was also inspected, including the full 7.76 MB GloSL index:

- The index has **126,846 rows and 126,846 unique IDs**, maps to **233 pose tar shards**, contains no negative offsets or non-positive sizes, and has **zero overlapping indexed byte ranges within a shard**. This is a useful index-integrity check, not a complete validation of every remote tar member or every pose payload.
- The index columns are only `id, poses_tar, poses_offset, poses_size`. It is a **pose index**, not an RGB/video index. This further confirms that this trainer cannot construct the intended RGB+pose multimodal batches from this source alone.
- The GloSL split report records grouped-topic, source-video-disjoint splits for non-empty `video_ref` values (`0%` dev/test source-video overlap), but 33 rows have empty `video_ref`, and there are no signer IDs. This is not signer-independent evaluation. The report also records text overlap across splits, so text deduplication and retrieval baselines remain relevant.
- The supplied eight-case RMCII continuous pilot diagnostic is a strong translation warning: seven generations repeat the same unrelated sentence ("What do you do when you are bored?") and one produces an unrelated dog sentence. This is output collapse / semantic failure, not just a low BLEU score. The new FLAN prompt conditioning and loss correction are code-level improvements only; they do not establish translation quality.

## Baseline-integrity discrepancy that must be resolved

The attached `audit/baseline/2027-01-01/final_verification.json` reports **`all_unchanged: false`**. It reports `hash_match: false` for `data/cache` and `data/include/videos`, despite the expected file counts and total byte sizes matching. For the model directories, the summary reports `ok: true` / `hash_match: true`, but the displayed expected and actual aggregate SHA-256 values differ. This may be an aggregate-hash implementation or ordering inconsistency, but the supplied evidence does not prove that every protected artifact is byte-identical.

This patch archive itself contains no model weights, `data/cache`, `data/include/videos`, or production directories. Nevertheless, before claiming the protected baseline is verified, rerun a deterministic **per-file SHA-256 comparison** against the original baseline for `models/current`, `models/full`, `models/runs/*`, `models/perception`, `data/cache`, and `data/include/videos`. Treat any unexplained mismatch as a blocker and preserve an immutable copy before proceeding. The uploaded ZIP has no Git metadata, so the reported branch/commit cannot be independently authenticated from this archive either.
