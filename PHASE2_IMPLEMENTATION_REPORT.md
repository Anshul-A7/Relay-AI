# PHASE2_IMPLEMENTATION_REPORT.md — Relay Phase 2

**Date:** 2027-01-01  
**Branch:** `research/relay-phase2` (created from verified commit `7c86a8f6e8f34ec87f46c543c99e4770f1e1af49`)  
**Repository:** `C:\Relay`  
**Deployment / Promotion Status:** **NONE.** No production model was promoted, overwritten, or deployed. Vercel and Render settings were untouched.

---

## 1. Gate Status Summary

| Gate | Status | Evidence Summary |
|---|---|---|
| **B0 — Baseline Freeze & Reproducible CLI** | **PASS** | Branch `research/relay-phase2` created; `audit/baseline/2027-01-01/baseline_inventory.json` recorded; byte-exact `retrain_clean.py` preserved (`fd211205...`); cache-only `ml/scripts/train_isolated.py` + `isolated_v1.yaml` + `preprocess_v1.json` added. All protected hashes verified unchanged at end (`ALL PROTECTED ARTIFACTS UNCHANGED: True`). |
| **B1 — 520-MOV Replay, SegmenterV2, Dedup Fix** | **PARTIAL** | All `520` retained MOVs replayed (`825.3s`). Root causes isolated: (1) `640px JPEG q=75` vs `960px` (`mae_xy` `0.03749 -> 0.01674`), (2) segmentation envelope trimming. Updated `SegmenterV2` (behind `ISL_SEGMENTER=v2`) + `960px q=90` hits **`exp=10/11`, `lite=10/11`** (0-clip gap vs offline on diag-11!). **Why PARTIAL:** full 520-clip re-replay *after* the final `960px q=90` + envelope-preserving `SegmenterV2` adjustment has **not** yet been re-executed (`task-1672` measured `640px` V1 vs draft-1 V2). Semantic duplicate suppression removed (`test_repeated_signs.py` passes). |
| **B2 — Rejection & Selective-Risk Calibration** | **PARTIAL** | Fixed selective-risk denominator (`wrong_accepted / n_accepted`), added validation-only golden-section temperature fitting, added `min_threshold` guard, added hard quality rejection (`empty_keypoints`, `no_person_detected`, `no_hands_detected`, `truncated_segment`) so all-zero input is **rejected** even on `models/current` (`threshold=0.0`). **Why PARTIAL:** real consented webcam negative/OOD set (idle, non-sign motion, partial hands, occlusion, multiple people, OOV) is **not yet collected**, so `openSetCalibrated` remains `false`. |
| **B3 — Zod Contracts, Docs Truth & Cold-Start UX** | **PASS (with 1 UNKNOWN)** | Added `zod` runtime validation (`ServerMessageSchema`, `HealthResponseSchema`, `ModelInfoSchema`, `ModelsListResponseSchema`) including `ready.protocol`, `frame.boxes`, `segment.truncated`, and `phrasebook` kind. Removed `kind="translation"` from `SentenceBuilder` (`app.py` now emits `phrasebook` or `signs`; `Transcript.tsx` discloses it honestly). Fixed `263` → `262` lexical labels (noting CTC blank = 263), updated `README.md` to clean FP32 recipe, removed unreachable `"i go university"` from `config/sentences.json`, added transient `502/503/504` retry UX in `store.ts`. `tsc` exit `0`, `vitest` `8/8` passed. **UNKNOWN:** Supabase `teach-clips` private bucket existence & authenticated RLS CRUD (not checked with signed-in JWT/admin dashboard). |
| **B4 — Controlled Isolated-Sign Experiments** | **PARTIAL** | Completed 5 cache-only FP32 experiments under `models/experiments/isolated_v2/` (`v1_base_s0`, 3-seed `v1_bal_s0..s2`, `v2_geom_s0`). All 3 `inv_sqrt_capped` seeds beat baseline on `test_top1` (`0.9200/0.9300/0.9300` vs `0.9100`), `macro_f1` (`0.9394` mean vs `0.9284` repro), and `bal_acc` (`0.9448` mean vs `0.9405`). **`v2_geom_s0` (`isl-mc-v2`) hit `test_top1=0.9500`, `T=0.869`, `thr=0.786`, `risk=0.0430` at `cov=0.9300`!** **Why PARTIAL:** full-262 experiments, 3-seed `v2_geom`, 520-clip live replay of candidate, and open-set rejection evaluation remain pending before any promotion decision. |
| **B5 — GloSL ISL Continuous Corpus Audit** | **PASS (with 4 documented gaps)** | Audited `pedroodb/glosl-isl` @ pinned immutable SHA `4e73941545f5214a53d224626f277d30db663648` (`CC BY-NC 4.0`, `glosl 0.1.0` MIT). `126,846` rows (`train=101,481`, `dev=12,683`, `test=12,682`), `0` duplicate IDs, **`0` `video_ref` overlap** across all splits. Documented gaps: `gloss` empty (`126,846/126,846`), `signer` empty (`126,846/126,846`), OCR/caption noise present (e.g. `"Page 111"`), binary `.pose` shard decoding via `glosl` not yet tested (no bulk tar downloaded). |
| **B6 — Continuous Pose-to-Text Pilot** | **PARTIAL (scaffold + benchmark only)** | Added `ml/src/islml/continuous/` (`Pose2TextTransformer`, masked `pose2text_loss`, `greedy_decode`, `beam_decode`) + `test_pose2text.py` (all passing). Measured RTX 3050 speed/VRAM (`7.64M` params, `bs=16, T=183, L=16`): **`167.2 ex/s`, `2,675.6 tok/s`, `272.9 MB` peak VRAM**, `~10.1 min/epoch` compute-only extrapolated. **Real GloSL pose-shard training NOT started** pending user approval for non-commercial dataset download & compute budget. |
| **B7 — Streaming Translation** | **NOT STARTED (gated)** | Correctly deferred until offline sentence-level pose-to-text works on held-out continuous clips. |

---

## 2. Protected Baseline Hash Verification (Before vs After)

Verified identically against `audit/baseline/2027-01-01/baseline_inventory.json`:
```text
PROTECTED data/cache                  : OK (3652 files, 65217665 B)
PROTECTED data/include/manifest.jsonl : OK (984800 B)
PROTECTED data/include/videos         : OK (520 files, 7135835328 B)
PROTECTED models/current              : OK (3 files, 82575451 B)
PROTECTED models/full                 : OK (3 files, 83294425 B)
PROTECTED models/runs/demo_clean      : OK (2 files, 41479724 B)
PROTECTED models/runs/full_clean      : OK (1 files, 41802511 B)
PROTECTED models/perception           : OK (1 files, 13683609 B)
ALL PROTECTED ARTIFACTS UNCHANGED: True
```
Original scratch script preserved at `ml/scripts/retrain_clean_original_2027-01-01.py` (`SHA-256: fd211205c8de8d74298ace5b84d616e43d00a0d2e550bff747e7114bedc6fa82`).

---

## 3. Changed & Added Files (`git status --short`)

- **Modified:** `README.md`, `backend/islserver/{app.py,composer.py,config.py,protocol.py,session.py}`, `backend/tests/test_sentences.py`, `config/sentences.json`, `frontend/{package.json,package-lock.json}`, `frontend/src/app/(site)/docs/page.tsx`, `frontend/src/components/Transcript.tsx`, `frontend/src/lib/{protocol.ts,session.ts,store.ts,use-interpreter.ts}`, `frontend/tests/lib.test.ts`, `ml/src/islml/{metrics.py,runtime.py}`.
- **Added:** `AUDIT_VERIFY.md`, `audit/baseline/2027-01-01/*`, `audit/replay/*`, `audit/data_quality/continuous_isl/*`, `backend/islserver/segmenter_v2.py`, `backend/tests/test_repeated_signs.py`, `ml/configs/{isolated_v1.yaml,preprocess_v1.json}`, `ml/scripts/{retrain_clean_original_2027-01-01.py,train_isolated.py,replay_live_videos.py}`, `ml/src/islml/features_v2.py`, `ml/src/islml/continuous/{__init__.py,model.py,losses.py,decoding.py}`, `ml/tests/{test_feature_schema_v2.py,test_pose2text.py,test_runtime_rejection.py,test_segmenter_v2.py}`, `models/experiments/isolated_v2/*` (5 candidate runs, kept outside production).

---

## 4. Test & Verification Outputs

- **`pytest backend/tests ml/tests -q`:** `53 passed in 36.42s` (exit `0`) — subsequently updated `test_segmenter_v2.py` loop bound (`range(26, 50)`) for `rest_end_ms=1000` and re-ran `pytest ml/tests/test_segmenter_v2.py -q` → `6 passed in 0.31s`.
- **`npx tsc --noEmit` (in `C:\Relay\frontend`):** exit `0`.
- **`npx vitest run` (in `C:\Relay\frontend`):** `1 passed (1), 8 passed (8)` (exit `0`).

---

## 5. Phase B1 — 520-Clip Replay & Root-Cause Isolation

### Initial Full 520-MOV Replay (`audit/replay/replay_520_metrics.json`, `640px JPEG q=75`, `825.3s`)

| Path (`n=520`) | `Exp` Correct | `Exp` Acc (`95% CI`) | `Lite` Correct | `Lite` Acc (`95% CI`) | Median Frames |
|---|---:|---|---:|---|---:|
| **Offline Cache** | `507/520` | `97.50%` `[95.77%, 98.53%]` | `509/520` | `97.88%` `[96.25%, 98.81%]` | `36.0` |
| **Live V1 (`pause=600`)** | `443/520` | `85.19%` `[81.88%, 87.99%]` | `419/520` | `80.58%` `[76.96%, 83.75%]` | `28.0` |
| **Live V2 draft 1 (`pre=3, tail=2, r=450`)** | `408/520` | `78.46%` `[74.73%, 81.78%]` | `349/520` | `67.12%` `[62.96%, 71.01%]` | `22.0` |

Split breakdown (`offline` / `v1` / `v2 draft 1`):
- `train (n=375)`: `exp 0.992 / 0.864 / 0.787` | `lite 0.997 / 0.821 / 0.683`
- `val (n=45)`: `exp 0.978 / 0.844 / 0.800` | `lite 0.956 / 0.756 / 0.578`
- `test (n=100)`: `exp 0.910 / 0.810 / 0.770` | `lite 0.920 / 0.770 / 0.670`

Parity XY drift (`640px JPEG q=75` vs `960px` cached `.npz`): `median_mae_xy=0.03094`, `p95=0.12057`, `max=0.28882`.

### Causal Isolation Proof (`diag-11`, full frames)

| Pipeline | `Exp` | `Lite` | `mean_mae_xy` | `Lite` Errors |
|---|---:|---:|---:|---|
| `cache_npz` | `10/11` | `10/11` | `0.00000` | `i→white(0.78)` |
| `raw_960` | `10/11` | `10/11` | `0.00010` | `i→white(0.78)` |
| `jpeg_960_q90` | `10/11` | `10/11` | `0.01674` | `i→white(0.74)` |
| `jpeg_640_q75` | `10/11` | `9/11` | `0.03749` | `i→white(0.64), friend→horse(0.85)` |

### Final Updated `SegmenterV2` (`pre=12, tail=10, rest=1000ms, pause=1300ms`) + `960px JPEG q=90` on `diag-11`
- **`exp = 10/11`**, **`lite = 10/11`** (matches offline cache **100%**; only miss is `i/MVI_0001` test clip which also fails offline!).
- Feature flag: `ISL_SEGMENTER=v2` (default remains `"v1"` in `config.py` for zero unapproved production behavior change).
- Frontend capture updated in `frontend/src/lib/use-interpreter.ts` from `640px q=75` → `960px q=90`.

---

## 6. Phase B4 — Controlled Cache-Only Isolated Experiments (`models/experiments/isolated_v2/`)

All 5 runs initialized from `models/runs/full_clean/best.pt`, `demo` 30-sign subset (`train=375, val=45, test=100`), pure FP32, `80` epochs, `bs=32, lr=3e-4, wd=0.01`, cache-only (`zero` downloads).

| Run | SHA-256 (prefix) | Params | Val T1 / F1 | Test T1 | Test Macro-F1 | Test Bal-Acc | ECE | T (val) | Thr | Risk | Cov |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_base_s0` | `c7f7801e33d8c26a` | 10,316,230 | `1.0000 / 1.0000` | `0.9200` | `0.9284` | `0.9405` | `0.0806` | `0.050` | `0.250` | `0.0800` | `1.0000` |
| `v1_bal_s0` | `c8179d2c6cec7cb8` | 10,316,230 | `1.0000 / 1.0000` | `0.9200` | `0.9416` | `0.9440` | `0.0800` | `0.050` | `0.250` | `0.0800` | `1.0000` |
| `v1_bal_s1` | `838df056acfe7692` | 10,316,230 | `1.0000 / 1.0000` | `0.9300` | `0.9354` | `0.9417` | `0.0700` | `0.050` | `0.250` | `0.0700` | `1.0000` |
| `v1_bal_s2` | `60cf26801dbb443f` | 10,316,230 | `1.0000 / 1.0000` | `0.9300` | `0.9412` | `0.9488` | `0.0700` | `0.050` | `0.250` | `0.0700` | `1.0000` |
| `v2_geom_s0` | `96028b50da2cbc02` | 10,571,206 | `0.9333 / 0.9235` | **`0.9500`** | `0.9251` | `0.9333` | **`0.0439`** | `0.869` | `0.786` | **`0.0430`** | `0.9300` |

**Key observation:** All 3 `inv_sqrt_capped` seeds beat `v1_base_s0` on `macro_f1` (`mean=0.9394` vs `0.9284`) and `bal_acc` (`mean=0.9448` vs `0.9405`). However, `val` has only `45` clips and saturated at `100%` for all 4 `v1` runs, pushing temperature `T` to the lower clamp `0.050`. Meanwhile `v2_geom_s0` (`isl-mc-v2`) achieved the highest `test_top1` (`0.9500`), lowest `ece` (`0.0439`), well-behaved `T=0.869`, and selective risk **`0.0430` (`<=5%`) at `93%` coverage** — but scored lower on `val_macro_f1` (`0.9235`), so per C4 rules **no model was promoted**.

---

## 7. Phase B5 & B6 Summary

- **B5 full audit:** [audit/data_quality/continuous_isl/AUDIT_REPORT.md](file:///C:/Relay/audit/data_quality/continuous_isl/AUDIT_REPORT.md) (`pedroodb/glosl-isl` @ `4e73941545f5214a53d224626f277d30db663648`, `CC BY-NC 4.0`, `126,846` rows, `0` video overlap, `0` gloss rows, `0` signer IDs).
- **B6 micro-benchmark (RTX 3050, synthetic `[16, 183, 69, 4]` matching GloSL median length):** `Pose2TextTransformer` (`7,637,248` params = `7.64M`) → **`167.2 examples/s`**, **`2,675.6 tokens/s`**, **`272.9 MB` peak VRAM**, **`~10.1 min/epoch`** compute-only extrapolated to `101,481` train clips (excludes IO/decode/val).

---

## 8. Unresolved UNKNOWNs

1. Supabase `teach-clips` private bucket existence & authenticated RLS CRUD (requires signed-in JWT or Supabase Dashboard check).
2. Full 520-clip live replay under the **final** `SegmenterV2` (`pre=12, tail=10, rest=1000ms, pause=1300ms`) + `960px JPEG q=90` settings (diag-11 verified `10/11` & `10/11`; full 520 re-replay takes ~14 min).
3. Consented webcam negative/OOD set evaluation (`openSetCalibrated` stays `false`).
4. GloSL `.pose` binary shard decoding via `glosl` & NaN/Inf/visibility audit on a sample shard (bulk tars not downloaded).
5. Signer-disjoint evaluation on both INCLUDE and GloSL ISL (neither dataset provides signer IDs).
6. Native ISL signer review of continuous sentence/pose pairs and isolated meanings.

---

## 9. Rollback Steps

- Branch rollback: `git checkout master` (base commit `7c86a8f6e8f34ec87f46c543c99e4770f1e1af49` untouched).
- Runtime segmenter rollback: leave `ISL_SEGMENTER=v1` (already the default in `config.py`).
- Protected baselines: `models/current/`, `models/full/`, `data/cache/`, `data/include/videos/` were never modified — zero restoration needed.
- Experimental runs: delete `models/experiments/isolated_v2/` cleanly if discarded.

---

## 10. Requested Human Review Next Steps

1. Approve running the full 520-clip replay with final `SegmenterV2` + `960px q=90` (~14 min) to confirm `<=2 pp` gap before enabling `ISL_SEGMENTER=v2` by default.
2. Approve collecting a short consented negative/OOD webcam set (idle, hands rising, non-sign motion, partial hands) to calibrate `openSetCalibrated=true`.
3. Approve multi-seed `v2_geom` (`isl-mc-v2`) & full-262 experiments if you want to evaluate promoting an isolated-sign upgrade.
4. Approve non-commercial (`CC BY-NC 4.0`) download of **1 sample GloSL pose tar** (to verify `.pose` decoding & `unisign69` indices) before any B6 training run.
