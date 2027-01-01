# Relay RMCII Kaggle / Colab Preflight Checklist

**Current status: NO-GO for `--full`.** This checklist describes the gates. The supplied notebook performs preflight only because the current code intentionally rejects unsupported multi-device backends.

## A. Prepare the runtime

1. Add `RMCII_FINAL_SOURCE.zip` as a Kaggle input dataset, or place it in Google Drive for Colab. Set `RMCII_SOURCE_ZIP` if the default path is different.
2. Run `notebooks/rmcii_kaggle_colab_train.ipynb` from top to bottom. Confirm it identifies the right provider, hardware, Python, CUDA/XLA availability, source tree, config, and manifest.
3. The notebook installs `requirements-rmcii-train.txt` and the project with `--no-deps`; it deliberately does not reinstall or replace platform `torch` or `torch_xla`.
4. Add `HF_TOKEN` through Kaggle Secrets or Colab Secrets only. Never paste it into notebook output, code, Git, chat, or logs. Public GloSL pose shards do not require the token; iSign and DINOv3 remain gated separately.

## B. Prove persistent storage before training

1. For Colab, mount Google Drive and use a directory below `/content/drive/MyDrive/Relay-RMCII`.
2. For Kaggle, mount or connect a genuinely persistent external store and set `RMCII_REMOTE_STORE` to that mounted directory. `/kaggle/working`, `/tmp`, and other session scratch locations are rejected.
3. Manually verify that a test file in the chosen directory remains present after terminating and starting a new hosted session.
4. Only after that manual check, set `CONFIRM_CROSS_SESSION_PERSISTENCE = True` in notebook cell 5. It writes `.rmcii_durable_store`; `train_full.py --full` requires the marker and a read-after-write probe.
5. On a reconnect, use `--resume required` when you expect a committed checkpoint. `--resume auto` is appropriate for a first run or a best-effort resume, but `required` is the safer mode when losing the previous run would be unacceptable.

A hard VM loss can still discard progress since the most recently completed remote commit. The remote checkpoint interval in this config is 600 seconds. Measure actual checkpoint serialization and upload time before choosing a more frequent cadence.

## C. Backend gates that must be completed in code first

**Kaggle T4 ×2:** implement and test `torch.distributed` initialization, one process per GPU, `DistributedDataParallel`, distributed sampler semantics, rank-zero checkpoint writes, per-rank RNG capture, and correct resume/world-size validation. Verify no duplicated or skipped training examples and that both GPUs show sustained utilization.

**Kaggle TPU v5e-8:** implement and test `torch_xla` SPMD setup, the 8-chip mesh, `mark_sharding` placements for model/optimizer/batches, BF16 execution, static shape bucketing, XLA-safe graph/fusion code, collective synchronization, checkpoint save/restore, and exact handling of interrupted sessions. A regular `xm.xla_device()` is not SPMD.

**Benchmark after the backend code exists:** run at least 300–500 *optimizer steps* on each candidate with the actual model, representative sequence lengths, real dataset reader/cache, decoder, optimizer and checkpoint path. Record cold compile time, warmed step latency, examples/s, frames/s, tokens/s, peak memory per chip/GPU, input wait time, GPU/TPU utilization, checkpoint bytes/time, remote upload time, and a fresh-session restore test. The current preflight notebook does not run this benchmark because both distributed backends are blocked.

## D. Data and model gates

1. Keep the current run in `research_noncommercial`. Do not route GloSL/iSign/FDMSE-derived weights into `commercial_clean`.
2. Inspect a random sample of accepted/rejected GloSL captions after the filter. OCR and markup examples must be excluded. All unreviewed natural captions currently receive the absolute `weak_auto=0.20` loss factor.
3. Obtain native Deaf ISL signer/linguist review and a signer-independent evaluation set. GloSL's empty signer/gloss/start/end/video-file fields cannot be fixed by code.
4. Accept iSign's gated terms before using its data. Accept DINOv3's separate gated license before using that backbone. Use DINOv2 as the currently accessible fallback.
5. Do not decode or use ISL-Spot / Every Sign Counts raw video pixels without separate original-broadcaster video permission.
6. Integrate iSign RGB+pose and DINO into the training orchestration before calling the system multimodal. The current `train_full.py` is explicitly GloSL pose-only.
7. Evaluate a fixed untouched test set once after model selection, inspect generation diversity/repetition, and obtain human signer review. No translation-quality or production-promotion claim follows from low training loss alone.

## E. Interruption/recovery acceptance tests

Before any long run, simulate each of these on the hosted runtime: interruption during an HTTP range transfer; interruption after a partial file write; corrupted range response; worker restart during cache write; interruption during optimizer accumulation; SIGTERM immediately after an optimizer step; interruption during local checkpoint serialization; remote upload interrupted before marker commit; remote marker uploaded but checkpoint missing; corrupt newest remote checkpoint with an older valid checkpoint available; fresh runtime with no local cache; fresh runtime with valid remote checkpoint; missing remote mount; read-only remote mount; changed config hash; changed dataset manifest hash; changed world size; and checkpoint restore with unavailable tokenizer/model revision.

The new local tests cover the range-offset rules, one local-filesystem checkpoint round-trip, best-model restore, and path traversal. The hosted failure-injection cases above remain to be run.


## F. Resolve the supplied baseline verification discrepancy

The attached `final_verification.json` records `all_unchanged: false`, with hash mismatches for `data/cache` and `data/include/videos`. It also contains model-directory aggregate SHA-256 values that differ despite `ok: true` / `hash_match: true`. Before applying this patch to a live checkout or starting hosted training, rerun a deterministic per-file SHA-256 audit against the baseline for all protected model and data directories. Do not rely on the aggregate result until its hashing algorithm and file ordering are reconciled. The patch archive does not contain or alter those protected artifacts.
