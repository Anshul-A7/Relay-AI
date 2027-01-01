# RMCII Resume & Recovery Report (Section 5.6.7 Matrix)

**Unit-tested locally (`ml/tests/test_rmcii_spec.py`) vs pending hosted cloud session tests:**

| # | Interruption Scenario | Implemented Mechanism | Verified Status |
|---:|---|---|---|
| 1 | During HF file download | `.partial` file + `Range` resume | **Implemented** (`hf_shards.py`) |
| 2 | After partial HTTP Range chunk | Exact `Content-Range` + `206` required | **PASS** (`test_http_range_206_required_and_200_not_appended`) |
| 3 | Full HTTP 200 returned during resume | Overwrites safely, NEVER appends | **PASS** (`test_http_range_206_required_and_200_not_appended`) |
| 4 | Halfway through tar extraction chunk | Chunk-level atomic write & SHA | **Implemented** (`hf_shards.py` / `datasets.py`) |
| 5–6 | Cache write before checksum / manifest | `put_atomic` + `os.fsync` + SHA-256 check | **PASS** (`test_checkpoint_atomic_commit_corruption_and_resume`) |
| 7–9 | DataLoader / mid-accum / post-step | Saves strictly at optimizer-step boundary + `consumed_global_samples` | **PASS** (`ResumableIndexSampler` skips only consumed samples) |
| 10 | Checkpoint serialization crash | Writes `checkpoint.pt.tmp` → atomic rename | **PASS** |
| 11–12 | Upload fail / before `COMMITTED.json` | `COMMITTED.json` written **LAST**; corrupt `checkpoint.pt` rejected | **PASS** (`test_checkpoint_atomic_commit_corruption_and_resume`) |
| 13–14 | During validation / generation | `last_known_good` untouched (`keep_last_n=3`) | **Implemented** (`storage.py`) |
| 15–19 | DDP rank fail / XLA restart / 12h & 9h caps / Colab disconnect | Checkpoint format has world-size guards and signal handling, but DDP and XLA SPMD are not implemented in this source snapshot | **NOT implemented / NOT tested on hosted hardware**. Do not infer multi-device recovery from the single-process checkpoint tests. |
| 20 | Storage mount / network interruption | Bounded exponential backoff + jitter | **Implemented** (`hf_shards.py`) |
| 21 | HTTP 401/403 token error / HTTP 429 | 401/403 fail immediately (no infinite retry); 429 honours `Retry-After` | **PASS** (`test_http_range_206_required_and_200_not_appended`) |
| 22 | Code / config / dataset SHA change | `config_sha256` + `dataset_manifest_sha256` mismatch refused | **PASS** (`test_checkpoint_atomic_commit_corruption_and_resume`) |


## Post-audit correction (2027-01-01)

The local checkpoint primitives now also restore the latest verified remote checkpoint and keep a separate SHA-committed best-validation model. However, these tests use a local filesystem adapter, not a live Kaggle/Colab mount. A durable-store attestation marker is now required for `--full`. A hard VM loss can lose progress since the last completed remote commit; the configured remote interval is 600 seconds. Graceful SIGTERM/SIGINT is best-effort and cannot guarantee a final upload if the provider terminates the process or storage is unavailable.

**Backend status:** `cuda_ddp` and `torch_xla_spmd` are deliberately fail-closed. DDP rank restart, TPU SPMD restart, elastic resharding, and session-cap recovery remain unverified and are not currently usable training modes.
