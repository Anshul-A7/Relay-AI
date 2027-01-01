# AUDIT_VERIFY.md — Evidence-Based Verification of Relay Audit Spec

**Verified:** 2027-01-01 (local time +05:30)  
**Against:** `C:\Users\anshu\Downloads\RELAY_ANTIGRAVITY_AUDIT_AND_VERIFY_SPEC_2027-01-01.md`  
**Repository inspected:** `C:\Relay` (`master` @ `7c86a8f6e8f34ec87f46c543c99e4770f1e1af49`)  
**Non-destructive guarantee:** During this verification, INCLUDE was **not** re-downloaded, `C:\Relay\data\cache\` was **not** modified or deleted, existing checkpoints (`models/current`, `models/full`, `models/runs/*`) were **not** overwritten, the active frontend was **not** replaced, no training run was started, and no model was promoted or distributed.

---

## Summary Status Table (All 52 Items)

| # | Question | Status | Short Verdict |
|---|---|---|---|
| 1 | Repo root, branch, commit, `git status --short` | **CONFIRMED** | `C:/Relay`, `master`, `7c86a8f6e8f34ec87f46c543c99e4770f1e1af49`, only `?? frontend/.gitignore`. |
| 2 | Byte-for-byte match vs `Relay-Handoff.zip` (`ml/`, `backend/`) | **CONFIRMED** | `43/43` `ml/`+`backend/` files and `46/46` `frontend/src/` files are byte-for-byte identical (under `Relay/` prefix). |
| 3 | Exact command that started overnight job | **CONFIRMED** | `launch_train.ps1` ran `C:\Relay\.venv\Scripts\python.exe -u -m islml auto` + parallel `prefetch_include.py`. |
| 4 | Start/end times, GPU, RAM, CPU, versions, logs | **CONFIRMED** | Overnight log `2026-12-31 17:42:16` → `2027-01-01 06:22:25`; clean retrain `2027-01-01 08:55:08` → `09:13:33`. Full specs below. |
| 5 | Breakdown of the 12+ hours | **CONFIRMED** | `731 min` (12h 11m) download+extract, `22 min` full FP16 train, `<1 min` package, `7 min` demo FP16 fine-tune = `760 min` total. |
| 6 | Number of INCLUDE archives, names, whether still on disk | **PARTLY CONFIRMED** | `44/44` completed in `done.json`; `0` archives remain on disk (deleted per `prepare.py:167`). Per-archive sizes/checksums are not stored in `done.json`. |
| 7 | Raw video inventory in repo & external folders | **PARTLY CONFIRMED** | `C:\Relay\data\include\videos\` retains **520** `.MOV` clips (all 30 demo signs). `Relay-Handoff.zip` contains **11** `.MOV` clips. No INCLUDE videos in `Downloads/`. |
| 8 | Manifest counts, per-class counts, splits, missingness | **CONFIRMED** | `3,652` rows (`train=2,651`, `val=292`, `test=709`), `262` labels, `signer_id=None`, `gloss=None`, `text=None` for all `3,652`. |
| 9 | Signer/session IDs in raw INCLUDE metadata | **CONFIRMED (NOT PRESENT)** | `ml/splits/include/NOTICE.md` confirms INCLUDE publishes no signer IDs; `prepare.py` imports no signer metadata. |
| 10 | Meaning of `source_id` | **CONFIRMED** | Video-level relative path (`category/nn. sign/mvi_xxxx.mov`). `3,652/3,652` unique; `506` bare `MVI_xxxx.MOV` filenames repeat across categories. |
| 11 | Exact & near-duplicate checks | **CONFIRMED (0 FOUND IN CHECKS)** | `0` exact duplicate `.npz` files, `0` exact duplicate keypoint arrays, `0` coarse rounded-mean near-duplicate groups, `0` exact duplicate SHA-256 across 520 `.MOV`s. |
| 12 | Dataset licence & rights register | **CONFIRMED** | `ml/manifests/rights-register.csv` lists `include` as `CC-BY-4.0`, lane `research`, `status=approved` (note: verified from search excerpts). |
| 13 | Count and total size of `.npz` cache | **CONFIRMED** | `3,652` `.npz` files, `65,217,665` bytes (`62.20 MiB`). |
| 14 | Sample inspection of keys, shapes, dtypes, lengths, missingness | **CONFIRMED** | All 3,652 inspected: keys `('keypoints','mask')`, `float16` `(T,81,4)` + `bool` `(T,5)`, `T` in `[20,92]` median `36.0`, `0` NaNs, `0` all-zero clips, mean `vis>0 = 0.8856`. |
| 15 | Keypoints-only vs RGB arrays | **CONFIRMED** | `3,652/3,652` contain only `keypoints` and `mask`; `0` contain `body`/`left_hand`/`right_hand`/`face`. |
| 16 | Are 11 `.MOV` clips the only raw clips in the repo? | **PARTLY CONFIRMED** | **REFUTED for `C:\Relay`** (`520` `.MOV` clips on disk); **CONFIRMED for `Relay-Handoff.zip`** (`11` `.MOV` clips packaged for handoff size). |
| 17 | Cache-only training avoids download/decode/MediaPipe | **CONFIRMED** | `train.py` & `retrain_clean.py` read `.npz` via `SignDataset`; neither imports `prepare.py`, `cv2`, or `HolisticPerception`. |
| 18 | Checkpoint provenance & SHA-256 hashes | **CONFIRMED** | Packaged `models/current` matches `models/runs/demo_clean/best.pt` (`198/198` exact tensors); `models/full` matches `models/runs/full_clean/best.pt` (`198/198` exact tensors). |
| 19 | Head dimensions vs manifest labels | **CONFIRMED** | `current`: `cls_head (30,256)`, `ctc_head (31,256)`, 30 labels. `full`: `cls_head (262,256)`, `ctc_head (263,256)`, 262 labels. |
| 20 | Reconcile `auto.py`/`train.py` vs `training_summary.json` | **CONFIRMED (EXPLAINED)** | `training_summary.json` was written by scratch script `retrain_clean.py` (outside git), NOT by `auto.py`/`train.py`. |
| 21 | FP32 vs mixed precision | **CONFIRMED** | Overnight `auto.py` run used FP16 autocast+GradScaler (and collapsed); active packaged models came from `retrain_clean.py` in pure **FP32**. |
| 22 | CTC+CE weights, `stitch=0`, continuous gloss examples | **CONFIRMED** | Overnight `auto.py`: `1.0*CTC + 1.0*CE`, `stitch=0.0`. Clean `retrain_clean.py`: `1.0*CE + 0.05*CTC`, `stitch=0.0`. `0` continuous gloss rows. |
| 23 | Is `training_summary.json` generated by repo source revision? | **REFUTED (GENERATED BY EXTERNAL SCRATCH SCRIPT)** | Generated by `C:\Users\anshu\.gemini\antigravity\brain\7bdf94c0-6d32-4642-a80a-f5ee67b9f789\scratch\retrain_clean.py`, not checked into `C:\Relay`. |
| 24 | Raw re-evaluation of packaged safetensors vs manifest | **CONFIRMED** | `current`: `91/100` (`0.910000` top-1, `0.990000` top-5, `0.932143` macro). `full`: `646/709` (`0.911142` top-1, `0.976023` top-5, `0.912145` macro). Exact match. |
| 25 | Were test metrics used for model selection? | **REFUTED** | Both `train.py` and `retrain_clean.py` select `best.pt` strictly on held-out `val` split; `test` is evaluated once inside `package()`. |
| 26 | Active runtime model config loaded by backend | **CONFIRMED** | Local server loads `models/current` (`relay-demo v1.1`, `lite`, `video=false`, `vocab_size=0`, `threshold=0.0`, `device=cuda`). Render loads `experimental` + `lite` ONNX. |
| 27 | Does inference run RGB encoders? | **REFUTED** | `model.py:203-214` takes the `else: fused = kp` branch when `cfg.video=False`; ONNX runtime takes only `keypoints`, `mask`, `lengths`. |
| 28 | Text decoder / tokenizer / translation head present? | **REFUTED** | `decoder_layers=0`, `vocab_size=0`, `tokenizer=None`, `0` decoder/embedding keys in safetensors. |
| 29 | Continuous gloss/text pair counts in manifests | **CONFIRMED (ZERO)** | `gloss_missing=3652/3652`, `text_missing=3652/3652`. No continuous dataset exists in `C:\Relay\data/`. |
| 30 | Is `composer.py` invoked & `"translation"` stamped? | **CONFIRMED** | `app.py:27,362,385` uses `SentenceBuilder` + `compose()` and sets `kind="translation" if complete else "signs"`. |
| 31 | Any hidden/alternate translation checkpoint? | **REFUTED** | Only `current`, `full`, `runs/demo`, `runs/demo_clean`, `runs/full`, `runs/full_clean`, and `perception/holistic_landmarker.task` exist. None has a decoder. |
| 32 | Exact model dir loaded by running backend | **CONFIRMED** | Local `.env`: `ISL_MODEL_DIR=./models/current` (`experimental` active; `lite` hot-switchable). Render `/api/model` reports `id:"experimental"`. |
| 33 | Active segmentation parameters | **CONFIRMED** | `segmenter.py` defaults (`pause_ms=900, max_ms=12000`) are overridden in isolated mode (`app.py:367`) to `pause_ms=600, max_ms=5000, partials=False`. |
| 34 | Live segment windows vs cut clips | **CONFIRMED** | Heuristic motion/rest-y tracker (`segmenter.py:29-62`) with timestamps from client `performance.now()`. |
| 35 | Preroll & post-activity frames | **CONFIRMED** | `preroll = deque(maxlen=6)` (`session.py:45`) + up to `600 ms` trailing pause (`pause_ms=600`) kept inside `self.buffer`. |
| 36 | Contamination by hand raise / pause / transition | **CONFIRMED** | `session.py:124-126` resamples the entire `self.buffer` including 6-frame preroll and trailing pause without trimming idle ends. |
| 37 | Replay of all 11 handoff `.MOV` clips (offline vs live) | **CONFIRMED (MAJOR REGRESSION)** | Offline: `exp 10/11`, `lite 10/11`. Live `SignerSession`: `exp 8/11` (2 train clips failed), **`lite 5/11` (5 train clips failed & wrongly accepted!)**. |
| 38 | Live frontend FPS/schema parity with training | **PARTLY CONFIRMED** | Both use `FEATURE_SCHEMA="isl-mc-v1"`, `TARGET_FPS=15`, `build_features`. Differences: live sends `640px` JPEG & `float32`; training cache resized `960px` & stored `float16`. |
| 39 | Non-sign/unknown rejection | **REFUTED (DEMO) / PARTLY CONFIRMED (FULL)** | On all-zero 30-frame input: `current` (`threshold=0.0`) predicts `'today'` at **`0.9212` `accepted=True`**; `full` (`threshold=0.4812`) predicts `'today'` at `0.1628` `accepted=False`. |
| 40 | Duplicate suppression deletes repeated signs | **CONFIRMED** | Verified directly: `SentenceBuilder.add('good',0.9); add('good',0.9)` returns `['good']` (`composer.py:57-60`). |
| 41 | Which frontend source tree is deployed? | **CONFIRMED** | `C:\Relay\frontend` (`relay-ai` Vercel project `prj_VERBMh7BihWMVaxqit48rrT5yj0D`, live at `https://relay-ai-sandy.vercel.app/`). |
| 42 | Does deployed frontend match source snapshot? | **PARTLY CONFIRMED** | Local `frontend/src` is byte-identical to `Relay-Handoff.zip` and `claude-current-2027-01-01`. Exact Vercel deployment commit SHA/build ID was not queried via Vercel API here. |
| 43 | Frontend/backend API & WS contract alignment & gaps | **PARTLY CONFIRMED** | Works end-to-end (`tsc=0`, `vitest=6/6`, `pytest=32/32`), **but** `protocol.ts` omits `ready.protocol` and `frame.boxes` and performs no Zod runtime validation; `api<T>` casts blindly. |
| 44 | Supabase tables, bucket, RLS, auth endpoints | **PARTLY CONFIRMED** | `history_items`, `quick_phrases`, `recordings` exist (HTTP `401 / 42501` to anon); `auth/v1/settings` `200` (`google:true, email:true`). `teach-clips` bucket returned `400 / NoSuchBucket` to anon (cannot distinguish private vs missing without privileged check). |
| 45 | `frontend-snapshots/claude-current-2027-01-01/` is preservation-only | **CONFIRMED** | Verified inside `Relay_Original_Source_With_Claude_Frontend.zip`: `46/46` snapshot `src/` files match `C:\Relay\frontend\src`; `apps/web/src` (28 files) has none of the new features. |
| 46 | Earlier frontend pieces worth retaining | **CONFIRMED** | Dedicated docs (`/docs/accessibility`, `/docs/model-status`, `/docs/research-and-data`, `/docs/data-and-privacy`, `/docs/troubleshooting`) + `packages/contracts/` Zod schemas. |
| 47 | Full status list of audit findings A–H | **CONFIRMED** | Included in Section H below. |
| 48 | Counter-evidence for every refuted item | **CONFIRMED** | Included in Section H below. |
| 49 | Resolution path for every unknown item | **CONFIRMED** | Included in Section H below. |
| 50 | Additional defects discovered during audit | **CONFIRMED** | 9 concrete additional defects documented with paths/lines/evidence. |
| 51 | Proposed order of work with dependencies & rollback | **CONFIRMED** | Included in Section H below. |
| 52 | `AUDIT_VERIFY.md` created without promoting any model | **CONFIRMED** | This document; no checkpoint promoted or distributed. |

---

## Section A — Repository and Provenance

### Q1. Exact repository root, active branch, current commit hash, and `git status --short` — **CONFIRMED**
Command output:
```text
git -C C:\Relay rev-parse --show-toplevel  -> C:/Relay
git -C C:\Relay branch --show-current      -> master
git -C C:\Relay rev-parse HEAD             -> 7c86a8f6e8f34ec87f46c543c99e4770f1e1af49
git -C C:\Relay status --short             -> ?? frontend/.gitignore
```
Recent commits:
- `7c86a8f` (`2027-01-01 10:36:31 +0530`) `fix(render): run fetch_vision_model only in slim ONNX Dockerfile (no torch or node)`
- `be5a752` (`2027-01-01 10:26:13 +0530`) `feat: add Relay Sign-1 switcher, ONNX Runtime Render Free backend, fullscreen captions & eval docs`
- `c3c61db` (`2026-12-31 20:46:06 +0530`) `Add Supabase Postgres schema, private storage bucket, and cloud sync for history, phrases, and consented clips`

Note: The workspace path `c:\Users\anshu\OneDrive\Desktop\Project - Relay ISL` is empty; all active code lives in `C:\Relay`.

### Q2. Byte-for-byte equivalence with `Relay-Handoff.zip` — **CONFIRMED**
Compared `C:\Relay` against `C:\Users\anshu\Downloads\Relay-Handoff.zip` (486.12 MB, built `2027-01-01 10:30:20`, archive root prefix `Relay/`):
```text
ml/ + backend/: zip_count=43 disk_count=43 only_in_zip=[] only_on_disk=[] byte_diffs=[]
frontend/src:   zip=46       disk=46       only_in_zip=[] only_on_disk=[] byte_diffs=[]
```
(Excluding `__pycache__`, `.pytest_cache`, `.ruff_cache`.)

### Q3. Exact command that started the overnight job — **CONFIRMED**
Two PowerShell launchers outside the git repository (in the Antigravity scratch folder) ran concurrently:
1. Main job (`C:\Users\anshu\.gemini\antigravity\brain\7bdf94c0-6d32-4642-a80a-f5ee67b9f789\scratch\launch_train.ps1`, lines 22, 29):
   ```powershell
   $env:PYTHONUNBUFFERED = '1'
   & 'C:\Relay\.venv\Scripts\python.exe' -u -m islml auto 2>&1 | Tee-Object -FilePath $log -Append
   ```
   (No extra CLI flags; relied on `islml auto` defaults: `categories=["all"]`, `skip_download=False`, `config="lite"`, `stitch=0.0`, `lr=6e-4` in `ml/src/islml/auto.py:45-46`.)
2. Download accelerator (`...\scratch\launch_accel.ps1`, line 10):
   ```powershell
   & 'C:\Relay\.venv\Scripts\python.exe' -u 'C:\Users\anshu\.gemini\antigravity\brain\7bdf94c0-6d32-4642-a80a-f5ee67b9f789\scratch\prefetch_include.py' 2>&1 | Tee-Object -FilePath $log -Append
   ```
   Downloads up to 3 upcoming INCLUDE `.zip` files in parallel (2 HTTP range streams each), MD5-verified, capping disk ahead while keeping ≥ 7.0 GiB free.

The **active** packaged models (`models/current`, `models/full`) were NOT produced by that overnight `islml auto` run — they were produced by a subsequent morning scratch script:
```powershell
& "C:\Relay\.venv\Scripts\python.exe" -u C:\Users\anshu\.gemini\antigravity\brain\7bdf94c0-6d32-4642-a80a-f5ee67b9f789\scratch\retrain_clean.py
```

### Q4. Timestamps, hardware, software versions, and logs — **CONFIRMED**
- **Hardware:**
  - CPU: `AMD Ryzen 7 7445HS w/ Radeon 740M Graphics` (`6` cores / `12` logical processors)
  - RAM: `15.27 GB`
  - GPU: `NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, driver 610.64`
- **Python environment (`C:\Relay\.venv`):**
  - Python: `3.12.13` (MSC v.1944 64 bit AMD64)
  - PyTorch: `2.14.1+cu130` (`CUDA: True`, `CUDA_ver: 13.0`)
  - MediaPipe: `1.5.0`
  - ONNX Runtime: `1.32.0`
- **Log files (in `C:\Users\anshu\.gemini\antigravity\brain\7bdf94c0-6d32-4642-a80a-f5ee67b9f789\scratch\`):**
  - `train_live.log`: `46,953,762` bytes (UTF-16LE, `286,725` lines), created `2026-12-31 17:42:16`, last written `2027-01-01 06:22:25` (`760 min` elapsed).
  - `accel_live.log`: `2,032,914` bytes, created `2026-12-31 17:47:26`, last written `2027-01-01 05:53:22` (ends with `ALL 44 ARCHIVES DONE!`).
  - Clean retrain task log: `C:\Users\anshu\.gemini\antigravity\brain\7bdf94c0-6d32-4642-a80a-f5ee67b9f789\.system_generated\tasks\task-1246.log` (`112` lines), started `2027-01-01 08:55:08+05:30`, finished `09:13:33+05:30` (`18m 25s`).

### Q5. Where the 12+ hours were spent — **CONFIRMED**
Exact step markers from UTF-16LE `train_live.log`:
```text
L2:      === Step 1 of 4: download INCLUDE and extract landmarks === (0 min elapsed)
L3:      44 archives, 56.8 GB to download in total, one at a time
L4:      [1/44] Adjectives_1of8.zip (1.30 GB)
L149622: [23/44] Home_2of4.zip (1.34 GB)
L282747: [44/44] Society_3of3.zip (1.11 GB)
L286585: 3652 clips ready -> C:\Relay\data\include\manifest.jsonl
L286587: === Step 2 of 4: train on all signs (self-supervised warm-up, then supervised) === (731 min elapsed)
L286648: no improvement for 30 epochs: stopping early
L286650: === Step 3 of 4: score the full model on the official test clips === (753 min elapsed)
L286652: === Step 4 of 4: fine-tune the demo model (30 signs) === (753 min elapsed)
L286693: no improvement for 20 epochs: stopping early
L286695: === Finished in 760 minutes. Restart START.bat to use the model === (760 min elapsed)
```
**Breakdown:**
- **731 min (12 h 11 m, 96.2%)**: Downloading 44 INCLUDE zip archives (~56.8 GB) + extracting video + MediaPipe Holistic landmark extraction → 3,652 `.npz` files.
- **22 min (2.9%)**: Overnight Step 2 (`full`, FP16 AMP, 10 pretrain + supervised early stop — collapsed).
- **< 1 min**: Overnight Step 3 (packaging `models/full`).
- **7 min (0.9%)**: Overnight Step 4 (`demo`, FP16 AMP fine-tune, early stop — collapsed).
- Separately, morning clean FP32 retrain (`retrain_clean.py`): **`943.2 s`** (`full`, 100 ep) + **`122.2 s`** (`demo`, 80 ep) + packaging = **`18m 25s` total** (`18.4 min` in `training_summary.json`).

---

## Section B — Data Inventory and Provenance

### Q6. INCLUDE archives selected, names, sizes, checksums, remaining on disk — **PARTLY CONFIRMED**
- `C:\Relay\data\include\done.json` (`941` bytes, mtime `2027-01-01 05:53:20`) lists **44** completed archives:
  `Adjectives_1of8.zip`..`8of8.zip`, `Animals_1of2..2of2`, `Clothes_1of2..2of2`, `Colours_1of2..2of2`, `Days_and_Time_1of3..3of3`, `Electronics_1of2..2of2`, `Greetings_1of2..2of2`, `Home_1of4..4of4`, `Jobs_1of2..2of2`, `Means_of_Transportation_1of2..2of2`, `People_1of5..5of5`, `Places_1of4..4of4`, `Pronouns_1of2..2of2`, `Seasons_1of1.zip`, `Society_1of3..3of3`.
- **Remaining on disk:** `0` `.zip`/`.7z`/`.tar`/`.gz`/`.rar` files in `C:\Relay\data\`; `0` INCLUDE archives in `C:\Users\anshu\Downloads\`. Deleted by `ml/src/islml/data/prepare.py:167` (`archive.unlink()`).
- **Missing metadata:** Per-archive byte sizes and Zenodo MD5 checksums are not persisted in `done.json` (only checked transiently during download against `https://zenodo.org/api/records/4010759`).

### Q7. Raw-video inventory across repo and external storage — **PARTLY CONFIRMED**
- `C:\Relay\data\include\videos\`: **520** `.MOV` files retained across all **30** labels in `config/demo_signs.txt`:
  `computer:11, doctor:11, father:19, friend:19, good:21, good evening:21, good morning:21, good night:21, happy:21, he:21, hello:21, hospital:20, how are you:21, i:21, library:20, mother:19, nice:4, pleased:21, sad:8, school:20, she:21, student:11, teacher:11, thank you:21, today:11, tomorrow:11, university:20, we:21, yesterday:11, you:21`.
  Retained by `ml/src/islml/data/prepare.py:155-159` when `r.label in keep` (`set(demo)`).
- Remaining `3,132` manifest entries have `"video": "not-kept/MVI_xxxx.MOV"` (deleted with scratch directory at `prepare.py:166`).
- `C:\Users\anshu\Downloads\`: no INCLUDE raw videos (only unrelated `attention-film.mp4`).
- `C:\Users\anshu\Downloads\Relay-Handoff.zip`: contains **11** `.MOV` clips (see Q16).
- External/cloud drives or Recycle Bin were not exhaustively scanned beyond `C:\Relay` and `C:\Users\anshu\Downloads`.

### Q8. Manifest counts, per-class counts, splits, missingness — **CONFIRMED**
From `C:\Relay\data\include\manifest.jsonl`:
- **Total records:** `3,652`
- **Keys:** `['dataset', 'gloss', 'id', 'label', 'lane', 'owner', 'signer_id', 'source_id', 'split', 'text', 'video']`
- **Splits:** `train: 2,651`, `val: 292`, `test: 709`
- **Missingness:** `signer_id=None`: `3,652/3,652`; `gloss=None`: `3,652/3,652`; `text=None`: `3,652/3,652`; `not-kept`: `3,132/3,652`
- **Unique labels:** `262` (all 15 categories: `adjectives:788, animals:145, clothes:188, colours:211, days_and_time:223, electronics:110, greetings:190, home:189, jobs:177, means_of_transportation:168, people:487, places:380, pronouns:168, seasons:66, society:162`).
- **Full 262 train per-class:** `min=2`, `max=16`, `median=10.0`.
  - Lowest 10: `('newspaper', 4), ('sport', 4), ('exercise', 4), ('science', 4), ('god', 4), ('thin', 3), ('nice', 3), ('bed', 3), ('window', 3), ('second', 2)`.
  - Highest 10: `('market', 16), ('loud', 15), ('quiet', 15), ('happy', 15), ('long', 15), ('short', 15), ('tall', 15), ('wide', 15), ('narrow', 15), ('big large', 15)`.
- **Demo 30 counts:** `train=375, val=45, test=100`.
  - Train per-class: `nice:3, sad:6, doctor:8, student:8, teacher:8, computer:9, today:9, yesterday:9, tomorrow:10, father:13, friend:13, good evening:13, mother:13, library:14, school:14, good:15, good morning:15, good night:15, happy:15, he:15, hello:15, hospital:15, how are you:15, i:15, pleased:15, she:15, thank you:15, university:15, we:15, you:15`.
- **Sample record `[0]`:**
  ```json
  {"id": "include-adjectives-loud-mvi_5177", "video": "not-kept/MVI_5177.MOV", "dataset": "include", "lane": "research", "source_id": "adjectives/1. loud/mvi_5177.mov", "split": "train", "signer_id": null, "label": "loud", "gloss": null, "text": null, "owner": null}
  ```

### Q9. Signer/session IDs in raw INCLUDE metadata — **CONFIRMED (NOT PRESENT)**
`C:\Relay\ml\splits\include\NOTICE.md` (lines 1–2):
> `Official INCLUDE / INCLUDE-50 split lists, copied unchanged from https://github.com/AI4Bharat/INCLUDE (MIT licence, Copyright (c) 2021 AI4Bharat). They are NOT signer-disjoint: the dataset publishes no signer IDs.`

`prepare.py:146-149` constructs `Record` objects with no `signer_id`. Therefore, **signer-independent evaluation cannot be computed from this metadata alone.**

### Q10. Meaning of `source_id` — **CONFIRMED**
`prepare.py:146-149` sets `source_id = f"{parts[-3]}/{parts[-2]}/{parts[-1]}".lower()`. It is a **video-level relative path** (`category/nn. sign/mvi_xxxx.mov`):
- `3,652` unique `source_id` values across `3,652` records.
- `3,146` unique bare `MVI_xxxx.MOV` filenames; **`506` bare filenames appear across multiple categories** (e.g., `mvi_5177.mov` appears in both `adjectives/1. loud/mvi_5177.mov` and `clothes/44. shoes/mvi_5177.mov`; `mvi_5179.mov` is `train` in `adjectives/1. loud` and `test` in `clothes/45. pocket`).

### Q11. Duplicate and near-duplicate checks — **CONFIRMED (0 FOUND IN TESTED CHECKS)**
- Exact SHA-256 of `.npz` cache files (`3,652` files): **`0` duplicate groups**.
- Exact SHA-256 of raw `keypoints` array bytes (`3,652` clips): **`0` duplicate groups**.
- Coarse near-duplicate signature (SHA-256 of rounded temporal mean `x,y` at 3 decimals): **`0` groups**.
- Exact SHA-256 of retained raw `.MOV` files (`520` files): **`0` duplicate groups**.
- Limitation: Perceptual video frame hashing (pHash/SSIM) was not run for the `3,132` deleted videos because raw media is no longer present.

### Q12. Licence and rights register — **CONFIRMED**
`C:\Relay\ml\manifests\rights-register.csv` (lines 1–4):
```csv
include,zenodo-4010759,INCLUDE authors (AI4Bharat / IIT Madras),https://zenodo.org/records/4010759,CC-BY-4.0,recorded for the dataset,per dataset authors,yes,yes with attribution,yes with attribution,research,2026-12-26,agent (search excerpts; re-read at source before release),approved
```
Caveat recorded in the CSV itself: `verified_by` states `agent (search excerpts; re-read at source before release)`.

---

## Section C — Cache Inventory

### Q13. Count and total size of `.npz` cache — **CONFIRMED**
- Directory: `C:\Relay\data\cache\`
- Count: **`3,652`** `.npz` files
- Total size: **`65,217,665` bytes (`62.20 MiB`)**

### Q14. Array keys, shapes, dtypes, lengths, missingness — **CONFIRMED**
Scanned **all 3,652** `.npz` files:
- Key combinations: `{('keypoints', 'mask'): 3652}` (100% consistent)
- Shapes/dtypes: `keypoints: (T, 81, 4) float16`, `mask: (T, 5) bool`
- Frame lengths `T`: `min=20, p5=27.0, median=36.0, p95=55.0, max=92`
- Total `NaN` values across entire cache: **`0`**
- All-zero clips: **`0`**
- Mean landmark visibility (`keypoints[:, :, 3] > 0`): **`0.8856`**
- One sample per category (all 15 categories):
  `adjectives: (34,81,4) vis=0.9237`, `animals: (70,81,4) vis=0.7593`, `clothes: (41,81,4) vis=0.9178`, `colours: (35,81,4) vis=0.9185`, `days_and_time: (43,81,4) vis=0.8915`, `electronics: (47,81,4) vis=0.8117`, `greetings: (38,81,4) vis=0.9659`, `home: (33,81,4) vis=0.8743`, `jobs: (40,81,4) vis=0.7991`, `means_of_transportation: (55,81,4) vis=0.802`, `people: (40,81,4) vis=0.8185`, `places: (54,81,4) vis=0.9232`, `pronouns: (40,81,4) vis=0.9352`, `seasons: (47,81,4) vis=0.8842`, `society: (64,81,4) vis=0.9271`.

### Q15. Keypoints-only vs RGB crop arrays — **CONFIRMED**
`files with RGB arrays (body/left_hand/right_hand/face): 0` across all `3,652` `.npz` files. Confirmed caused by `ml/src/islml/data/prepare.py:151` (`save_video=False`) and `ml/src/islml/data/cache.py:84-85`.

### Q16. Are the 11 retained `.MOV` clips the only raw clips in the repo? — **PARTLY CONFIRMED**
- **In `C:\Relay` on disk:** **REFUTED** — `520` `.MOV` clips are retained in `C:\Relay\data\include\videos\`.
- **In `Relay-Handoff.zip`:** **CONFIRMED** — `make_handoff_zip.py:10-13` intentionally selected **11** `.MOV` clips (`friend/MVI_3826`, `good morning/MVI_0042`, `happy/MVI_5183`, `hello/MVI_0029`, `how are you/MVI_0033`, `i/MVI_0001`, `student/MVI_4462`, `teacher/MVI_4457`, `thank you/MVI_0006`, `university/MVI_3298`, `you/MVI_0015`) to keep the handoff zip compact (`486.12 MB`).

### Q17. Cache-only training avoids download/decode/MediaPipe — **CONFIRMED**
`ml/src/islml/train.py` (lines 1–247) and `retrain_clean.py` read exclusively from `data/cache/*.npz` via `SignDataset._load()` (`ml/src/islml/data/dataset.py:63-66`). Neither imports `prepare.py`, `cv2`, or `HolisticPerception`. In `ml/src/islml/auto.py:31-32`, calling `run(..., skip_download=True)` skips `fetch_include`.

---

## Section D — Checkpoint and Training Provenance

### Q18. Exact checkpoint provenance, SHA-256, timestamps — **CONFIRMED**
All files under `C:\Relay\models\`:

| Path | Size (B) | mtime (UTC) | SHA-256 |
|---|---:|---|---|
| `models/current/model.safetensors` | 41,283,328 | `2027-01-01T03:43:32Z` | `c7f7801e33d8c26aac42a837b22981623772dc46735f4adb9821e58c65a87815` |
| `models/current/model.onnx` | 41,290,116 | `2027-01-01T04:53:48Z` | `7ed16da0e16fd60ef661414993df155c21d651e8f5d57bb3f67182926b03907e` |
| `models/current/manifest.json` | 2,007 | `2027-01-01T04:53:48Z` | `e5110e3c15107ac60d9d44c0f379a74c3c6c4c0345346df25219c50182fae08c` |
| `models/runs/demo_clean/best.pt` | 41,321,807 | `2027-01-01T03:41:55Z` | `e32e8057c8c4ed9fbb6d94b8bfe906ef6fb5fcb712174925cb861d0c906cad54` |
| `models/full/model.safetensors` | 41,760,336 | `2027-01-01T03:41:22Z` | `7da3321c04c4a70aef7f729231279ee097232c1bac80aaa045f083fbc4417305` |
| `models/full/model.onnx` | 41,528,618 | `2027-01-01T04:54:01Z` | `51c92e8685aacd8023024090f4ffb35f2182bdae152fee04669cafaccce20d13` |
| `models/full/manifest.json` | 5,471 | `2027-01-01T04:54:01Z` | `0f0764ee7ae1edcb07c44e4bc3fe9540c6cad737d146662365c95a218a5788ac` |
| `models/runs/full_clean/best.pt` | 41,802,511 | `2027-01-01T03:37:24Z` | `be2ca600a87eb2f1893dfa2d5af3148ef2276fdcce4167e7a528b30f58d4312d` |
| `models/runs/demo/best.pt` *(overnight)* | 41,321,807 | `2027-01-01T00:48:01Z` | `b44807e37596a177a12b4bbf8ca7235671aa5593bedc0e44be5d4f175606896f` |
| `models/runs/full/best.pt` *(overnight)* | 41,802,511 | `2027-01-01T00:33:40Z` | `0ca588ff9dfd70cc4a9e7d1a5dbabbf3c372fefc4f00d6e6b775971393e06af1` |
| `models/perception/holistic_landmarker.task` | 13,683,609 | `2026-12-31T10:44:57Z` | `e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f6` |
| `models/training_summary.json` | 956 | `2027-01-01T03:43:32Z` | `32452d4c24aeb954ca47082ed17fd61198f7fc8739bba68ec267c8fde91bfa3a` |

Verified `torch.equal()` for every tensor:
- `models/runs/demo_clean/best.pt` == `models/current/model.safetensors`: **`198/198` exact matches, `0` mismatches**.
- `models/runs/full_clean/best.pt` == `models/full/model.safetensors`: **`198/198` exact matches, `0` mismatches**.

### Q19. Tensor head dimensions vs manifest labels — **CONFIRMED**
- `models/current`: `cls_head.weight: (30, 256)`, `cls_head.bias: (30,)`, `ctc_head.weight: (31, 256)` (`30 + 1` blank), `len(labels)=30`, `num_glosses=30`, `vocab_size=0`, `video=False`, `parameters=10,316,230`.
- `models/full`: `cls_head.weight: (262, 256)`, `cls_head.bias: (262,)`, `ctc_head.weight: (263, 256)` (`262 + 1` blank), `len(labels)=262`, `num_glosses=262`, `vocab_size=0`, `video=False`, `parameters=10,435,478`.

### Q20. Reconcile `auto.py`/`train.py` vs `training_summary.json` — **CONFIRMED (EXPLAINED)**
Two different runs occurred:
1. **Overnight run** (`auto.py` + `train.py`): `lr=6e-4`, `weight_decay=0.05`, `label_smoothing=0.1`, `1.0*CTC + 1.0*CE`, `10` pretrain epochs, FP16 AMP autocast+GradScaler, `batch_size=8`. Result: **collapsed** (`full` test top-1 `0.0085`, `demo` test top-1 `0.08`).
2. **Morning clean retrain** (`...\scratch\retrain_clean.py`, NOT checked into `C:\Relay`): `FP32`, `AdamW(lr=3e-4, wd=0.01)`, `batch_size=32`, `CosineAnnealingLR`, `ce + 0.05*ctc`, `label_smoothing=0.05`, `aug=True`, `epochs=100` (full) / `80` (demo), no pretrain warmup. Overwrote `models/training_summary.json`, `models/full/`, and `models/current/`.

### Q21. FP32 vs mixed precision — **CONFIRMED**
- Overnight `train.py:185,208` used `amp = dev.type == "cuda"` with `torch.autocast(..., torch.float16)`.
- Active packaged models (`retrain_clean.py:86-98`) ran strictly in **FP32** (no `autocast`, no `GradScaler`).

### Q22. Loss weights, `stitch=0`, continuous gloss examples — **CONFIRMED**
- Overnight `auto.py:45`: `stitch=0.0`; `train.py:49,53`: equal weight `1.0*CTC + 1.0*CE`.
- Clean `retrain_clean.py:92-97,134,151`: `ctc_weight=0.05`, `ce_weight=1.0`, `stitch=0.0`.
- Continuous gloss-labelled examples: **`0`** (`gloss_missing=3,652/3,652`).

### Q23. Was `training_summary.json` generated by the repo source revision? — **REFUTED**
Counter-evidence: `auto.py:66-68` writes only `{"minutes", "gpu", "metrics"}` (no `"recipe"` key, rounded integer minutes). `models/training_summary.json` contains `"minutes": 18.4` and `"recipe": "FP32 AdamW (lr=3e-4, wd=0.01, bs=32, cosine, ce+0.05*ctc, label_smoothing=0.05, aug=True)"`, matching `retrain_clean.py:157-166` verbatim. That script is in the Antigravity scratch directory, **not** in `C:\Relay`.

### Q24. Raw re-evaluation of packaged checkpoints vs manifest — **CONFIRMED**
Executed fresh CPU PyTorch inference on all test records:
- **`models/current` (`demo 30`, `threshold=0.0`):**
  - `test n=100`, **`91` correct, `9` incorrect**
  - `top1=0.910000` (manifest: `0.910000`) | `top5=0.990000` (manifest: `0.990000`) | `macro=0.932143` (manifest: `0.932143`)
  - `accepted=100/100` (`91` right, `9` wrong — 9% error among accepted!)
  - All 9 errors: `good evening -> good night (0.8973)`, `good evening -> good night (0.8779)`, `mother -> you (0.9617)`, `friend -> school (0.6040)`, `university -> good (0.2775)`, `university -> today (0.8740)`, `i -> you (0.9687)`, `i -> you (0.9812)`, `he -> she (0.5704)`.
- **`models/full` (`262`, `threshold=0.48115232586860657`):**
  - `test n=709`, **`646` correct, `63` incorrect**
  - `top1=0.911142` (manifest: `0.911142`) | `top5=0.976023` (manifest: `0.976023`) | `macro=0.912145` (manifest: `0.912145`)
  - `accepted=669/709` (`626` right, `43` wrong — **`43/709 = 6.06%`** overall wrong-accepted, **`43/669 = 6.43%`** selective risk!)
  - `47/258` test-present classes have `<100%` accuracy (`4` of the `262` classes have `0` test clips).

### Q25. Were test metrics used for model selection? — **REFUTED**
In `retrain_clean.py:104-112`, `best.pt` is saved strictly when `val` `isolated_top1` improves (tie-break `val` `isolated_top5`). `test` is evaluated once inside `package()` (`retrain_clean.py:137,156`). Similarly, `train.py:229-238` selects strictly on `val`.

---

## Section E — Architecture and Translation Capability

### Q26. Active runtime model config loaded by backend — **CONFIRMED**
`GET http://localhost:8000/api/model` returned:
```json
{"installed":true,"id":"experimental","displayName":"Relay Sign-1","tag":"Experimental","name":"relay-demo","version":"1.1","lane":"research","featureSchema":"isl-mc-v1","capabilities":["gloss"],"threshold":0.0,"languages":["en"],"device":"cuda"}
```
`GET https://relay-isl-api.onrender.com/api/model` returned the same `experimental` model metadata (`ONNX Runtime`).

### Q27. Does current inference execute RGB encoders? — **REFUTED**
`ml/src/islml/model.py:203-214`: when `self.cfg.video` is `False` (both `current` and `full` have `video: false`), `encode()` skips `self.body`, `self.hand`, `self.face`, and `self.fusion`, executing `else: fused = kp`. The ONNX runtime (`runtime.py:106-116`) accepts only `keypoints`, `mask`, and `lengths`.

### Q28. Text decoder / tokenizer / translation head present? — **REFUTED**
Both manifests report `vocab_size: 0`, `decoder_layers: 0`, `capabilities: ["gloss"]`, `mode: "isolated"`. Safetensors inspection found **0** decoder or token-embedding tensors (`198` keys total, heads are only `cls_head` and `ctc_head`). `Interpreter` sets `self.tokenizer = None`.

### Q29. Continuous gloss / English sentence pairs in manifests — **CONFIRMED (ZERO)**
In `C:\Relay\data\include\manifest.jsonl`: `gloss_missing=3652/3652`, `text_missing=3652/3652`. No continuous dataset manifest exists in `C:\Relay\data/`.

### Q30. `composer.py` invoked and marks `"translation"` — **CONFIRMED**
- `backend/islserver/app.py:27`: `from .composer import SentenceBuilder, load_phrases`
- `backend/islserver/app.py:362`: `builder = (SentenceBuilder(phrases) if model is not None and model.manifest.get("mode") == "isolated" else None)`
- `backend/islserver/app.py:385`: `kind="translation" if complete else "signs"` — deterministic phrase-book match is labelled `"translation"`.
- `backend/islserver/composer.py:1`: docstring explicitly says *"A phrase book plus simple rules, not a translator."*

### Q31. Any alternate/hidden learned translation checkpoint? — **REFUTED**
Complete list of model artifacts in `C:\Relay\models\`: `current`, `full`, `runs/demo`, `runs/demo_clean`, `runs/full`, `runs/full_clean`, `perception/holistic_landmarker.task`. All 6 checkpoints have `config_name=lite`, `vocab_size=0`, `video=False`, and no decoder.

---

## Section F — Live-Video Failure Path

### Q32. Exact model directory loaded by running backend — **CONFIRMED**
- Local `C:\Relay\.env`: `ISL_MODEL_DIR=./models/current` (`experimental` active at startup; `lite` in `models/full` via `POST /api/model/select`).
- Render Free: `ISL_MODEL_RELEASE_BASE=https://github.com/Anshul-A7/Relay-AI/releases/download/v1.0-models`, `ISL_RUNTIME=onnx`; `/api/models` reports `activeId:"experimental"`.

### Q33. Runtime segmentation parameters — **CONFIRMED**
- `backend/islserver/segmenter.py:17-22`: defaults `start_frames=3, pause_ms=900, max_ms=12000, on_speed=0.45, off_speed=0.18, rest_y=1.7`.
- `backend/islserver/app.py:365-367`: in isolated mode (`builder` active), overridden to `session.partials = False`, **`session.segmenter.pause_ms = 600`**, **`session.segmenter.max_ms = 5000`**.

### Q34. How live segment windows are created — **CONFIRMED**
`segmenter.py:29-62`: mean `(x,y)` of hands above `rest_y=1.7` shoulder widths; starts after `3` frames of motion/presence; ends when `t_ms - _last_active >= pause_ms` or `t_ms - _began >= max_ms`. Uses client `frame.capture_ms` (`performance.now()`).

### Q35. Preroll and post-activity frames — **CONFIRMED**
`backend/islserver/session.py:45,73`: `preroll = deque(maxlen=6)` prepended on segment start (~400 ms at 15 FPS); trailing idle frames up to `pause_ms=600` remain in `self.buffer` before `event == "end"`.

### Q36. Window contamination / truncation mismatch — **CONFIRMED**
`session.py:123-126` resamples the entire `self.buffer` (`F.stack([self.buffer[i][1] for i in keep])`) with no trimming of preroll or trailing pause. Conversely, `pause_ms=600` cuts clips aggressively short — verified empirically in Q37 below.

### Q37. Replay of all 11 handoff `.MOV` clips (Offline cache vs Live `SignerSession`) — **CONFIRMED (CRITICAL REGRESSION)**
All 11 clips replayed through **exact** live settings (`640px` max side JPEG q=75, `15 FPS`, `HolisticPerception`, `SignerSession`, `pause_ms=600`, `max_ms=5000`, `partials=False`, `finish()` on EOF if still signing):

| Clip (`split`) | Raw / Cached | Offline `Exp` (conf) | Live `Exp` (`frames`, reason, conf) | Offline `Lite` (conf) | Live `Lite` (`frames`, reason, conf) |
|---|---|---|---|---|---|
| `hello/MVI_0029` (test) | 63f / 38f | **`hello`** (0.938) | **`hello`** (31f, pause, 0.929) | **`hello`** (0.962) | **`hello`** (31f, pause, 0.967) |
| `how are you/MVI_0033` (test) | 81f / 49f | **`how are you`** (0.962) | **`how are you`** (40f, manual, 0.957) | **`how are you`** (0.965) | **`how are you`** (40f, manual, 0.968) |
| `good morning/MVI_0042` (train) | 85f / 51f | **`good morning`** (0.968) | **`good morning`** (33f, pause, 0.763) | **`good morning`** (0.958) | **WRONG: `good night`** (33f, 0.497, accepted!) |
| `teacher/MVI_4457` (train) | 67f / 40f | **`teacher`** (0.961) | **WRONG: `doctor`** (21f, pause, 0.606) | **`teacher`** (0.978) | **WRONG: `time`** (21f, 0.553, accepted!) |
| `i/MVI_0001` (test) | 66f / 40f | **WRONG: `you`** (0.969) | **WRONG: `you`** (31f, manual, 0.934) | **WRONG: `white`** (0.780) | **WRONG: `quiet`** (31f, 0.627, accepted!) |
| `university/MVI_3298` (train) | 68f / 41f | **`university`** (0.978) | **`university`** (30f, pause, 0.963) | **`university`** (0.961) | **`university`** (30f, pause, 0.940) |
| `student/MVI_4462` (train) | 87f / 52f | **`student`** (0.961) | **`student`** (26f, pause, 0.887) | **`student`** (0.962) | **WRONG: `table`** (26f, 0.577, accepted!) |
| `you/MVI_0015` (train) | 46f / 28f | **`you`** (0.986) | **`you`** (16f, pause, 0.963) | **`you`** (0.973) | **WRONG: `minute`** (16f, 0.905, accepted!) |
| `friend/MVI_3826` (train) | 61f / 37f | **`friend`** (0.980) | **WRONG: `doctor`** (22f, pause, 0.245) | **`friend`** (0.982) | **WRONG: `fish`** (22f, 0.721, accepted!) |
| `thank you/MVI_0006` (train) | 53f / 32f | **`thank you`** (0.968) | **`thank you`** (27f, pause, 0.964) | **`thank you`** (0.984) | **`thank you`** (27f, pause, 0.978) |
| `happy/MVI_5183` (train) | 71f / 43f | **`happy`** (0.973) | **`happy`** (25f, pause, 0.971) | **`happy`** (0.980) | **`happy`** (25f, pause, 0.941) |

**Totals:**
- **`Experimental`:** Offline **`10/11`** → Live **`8/11`** (2 **training** clips failed purely due to `pause_ms=600` window slicing!)
- **`Lite`:** Offline **`10/11`** → Live **`5/11`** (**5 training clips failed** purely due to live window slicing, and **ALL 6 wrong live predictions passed `threshold=0.4812` and were wrongly accepted!**)

### Q38. Live FPS / feature schema parity with training — **PARTLY CONFIRMED**
Path: `frontend/src/lib/use-interpreter.ts:45-61` (`getUserMedia` ideal `640x480`, canvas max side `640`, JPEG `0.75`, `setInterval(..., 1000 / read("settings").fps)` default `15`) → `encodeFrame` (protocol v1, `protocol.ts:5-13`) → `parse_frame` (`backend/islserver/protocol.py:21-29`) → `cv2.imdecode` + `BGR2RGB` → `HolisticPerception.detect` → `F.build_features(..., body_size=8, part_size=8)` → `SignerSession.buffer` → `F.resample_indices` → `F.stack` → `Interpreter.interpret`.  
Mismatches vs `cache.py`:
- Training resize max side `960` (`cache.py:38-39`) vs live `640` (`use-interpreter.ts:46`).
- Training saved `keypoints` as `float16` (`cache.py:83`) vs live `float32` (`session.py:66`).

### Q39. Non-sign / unknown rejection — **REFUTED (`current`) / PARTLY CONFIRMED (`full`)**
Direct test with 30 frames of all-zero `keypoints` and all-`False` `mask`:
- `models/current` (`threshold=0.0`): **`text='today', confidence=0.9212, accepted=True`** (alt: `['tomorrow', 'friend']`).
- `models/full` (`threshold=0.481152`): `text='today', confidence=0.1628, accepted=False` (alt: `['pant', 'tomorrow']`).

### Q40. Duplicate suppression removes consecutive valid signs — **CONFIRMED**
Direct test against `backend/islserver/composer.py:57-60`:
```python
sb = SentenceBuilder({})
sb.add("good", 0.9)
sb.add("good", 0.9)
# sb.words == ['good']  <-- second legitimate sign dropped!
```

---

## Section G — Frontend and Backend Compatibility

### Q41. Deployed frontend source tree — **CONFIRMED**
`C:\Relay\frontend` (`relay-ai` Vercel project `prj_VERBMh7BihWMVaxqit48rrT5yj0D`, live `HTTP 200` at `https://relay-ai-sandy.vercel.app/`).

### Q42. Deployed frontend commit / build ID — **PARTLY CONFIRMED**
- Live header check: `https://relay-ai-sandy.vercel.app/` returned `HTTP/1.1 200 OK` (`X-Vercel-Id: bom1::grct2-1798784417714-821bae048f81`, `Date: Fri, 01 Jan 2027 06:20:17 GMT`).
- Local read-only verification in `C:\Relay\frontend`: `npx tsc --noEmit` exit `0`; `npx vitest run` `6 passed (6)`; `pytest backend/tests ml/tests -q` `32 passed in 19.65s`.
- **Unknown:** Exact Vercel deployment git SHA was not fetched via Vercel API/CLI during this audit pass.

### Q43. Frontend/backend API & WS contract alignment — **PARTLY CONFIRMED**
- `contracts/fixtures.json` matches wire format v1 and both test suites pass.
- **Unvalidated / drifted fields:**
  - `frontend/src/lib/protocol.ts:34-40` only checks `TYPES.has(value.type)` and casts `as ServerMessage` (no Zod runtime validation).
  - `backend/islserver/app.py:459` emits `"protocol": PROTOCOL` inside `ready`, omitted from `protocol.ts:22`.
  - `backend/islserver/session.py:97` emits `"boxes"` inside `frame`, omitted from `protocol.ts:23-24`.
  - `frontend/src/lib/store.ts:92-104` casts arbitrary API JSON to `<T>` with no runtime schema validation.

### Q44. Supabase tables, storage bucket, RLS, auth endpoints — **PARTLY CONFIRMED**
Live read-only REST checks against `https://aswzrmruzulijpnnwlin.supabase.co` using `SUPABASE_PUBLISHABLE_KEY`:
- `public.history_items` → `HTTP 401`, `code: "42501"`, `"permission denied for table history_items"` (**table exists**, access blocked for unauthenticated `anon` role).
- `public.quick_phrases` → `HTTP 401`, `code: "42501"`, `"permission denied for table quick_phrases"` (**table exists**).
- `public.recordings` → `HTTP 401`, `code: "42501"`, `"permission denied for table recordings"` (**table exists**).
- `storage/v1/bucket/teach-clips` → `HTTP 400`, `{"statusCode":"404","error":"Bucket not found","code":"NoSuchBucket"}` (**UNKNOWN** whether private bucket is hidden from `anon` or not yet created; requires authenticated/admin dashboard check).
- `auth/v1/settings` → `HTTP 200`, `google: true`, `email: true`, `disable_signup: false`, `mailer_autoconfirm: false`.
- Authenticated per-user RLS CRUD (`select`/`insert`/`delete`) and Storage upload/delete were not executed in this read-only audit.

### Q45. `frontend-snapshots/claude-current-2027-01-01/` is preservation-only — **CONFIRMED**
Inspected `C:\Users\anshu\Downloads\Relay_Original_Source_With_Claude_Frontend.zip` (`416` entries):
- `frontend-snapshots/claude-current-2027-01-01/`: `204` entries; `46/46` `src/` files match `C:\Relay\frontend\src` with `byte_diffs: []`.
- `apps/web/src/`: `28` files; contains **none** of `lib/use-interpreter.ts`, `lib/cloud.ts`, `app/(app)/record/page.tsx`, or `app/(app)/listen/page.tsx`.
- Earlier `ml/src/islml/models/multicue.py` and `backend/inference/runtime.py` are intact.

### Q46. Earlier frontend content worth retaining — **CONFIRMED**
Verified present in `Relay_Original_Source_With_Claude_Frontend.zip`:
- `packages/contracts/src/index.ts` (+ `tests/contracts.test.ts`) — Zod contract validation.
- Dedicated doc routes: `docs/accessibility/page.tsx`, `docs/account/page.tsx`, `docs/data-and-privacy/page.tsx`, `docs/how-it-works/page.tsx`, `docs/model-status/page.tsx`, `docs/research-and-data/page.tsx`, `docs/troubleshooting/page.tsx`.

---

## Section H — Required Response, Defects, and Order of Work

### Q47. Status of Audit Findings (A–H) — **CONFIRMED**
- **Finding A (Non-signer-disjoint split):** **CONFIRMED** (`signer_id=None` on `3,652/3,652`; `NOTICE.md` confirms INCLUDE publishes no signer IDs).
- **Finding B (Cache reusable, not RGB):** **CONFIRMED** (`3,652/3,652` `.npz` files have only `keypoints` & `mask`, `0` RGB arrays).
- **Finding C (Offline vs live segment mismatch):** **CONFIRMED** (empirically proven in Q37: `Lite` drops `10/11 → 5/11`, `Exp` drops `10/11 → 8/11` even on training clips!).
- **Finding D (Duplicate suppression drops repeated signs):** **CONFIRMED** (`SentenceBuilder.add('good'); add('good') -> ['good']`).
- **Finding E (Rule-based composition, not learned translation):** **CONFIRMED** (`vocab_size=0`, `decoder_layers=0`, `app.py:385` stamps `"translation"` on phrase-book matches).
- **Finding F (Feature geometry audit needed):** **PARTLY CONFIRMED** (`features.py:92-102` applies `aspect` to `x,y` only and skips shoulder visibility check before scaling; impact not yet ablated).
- **Finding G (Class imbalance & unreproducible source recipe):** **CONFIRMED** (full train `min=2, max=16, median=10`; demo train `nice=3, sad=6` vs `15`; `training_summary.json` came from scratch `retrain_clean.py`).
- **Finding H (Threshold unsafe on arbitrary webcam input):** **CONFIRMED** (`current` `threshold=0.0` accepts all-zero input as `'today'` at `0.9212`; `full` `43/709=6.06%` wrong-accepted on test, and `6/6` wrong live replays accepted).

### Q48. Counter-evidence for refuted items — **CONFIRMED**
- **Q16 (11 raw clips only in repo):** Refuted for `C:\Relay` — `C:\Relay\data\include\videos\` has **520** `.MOV` clips (only `Relay-Handoff.zip` was trimmed to 11).
- **Q23 (`training_summary.json` from repo revision):** Refuted — `auto.py:66-68` cannot emit the `"recipe"` field or decimal `18.4`; scratch script `retrain_clean.py` wrote it.
- **Q25 (test used for model selection):** Refuted — `retrain_clean.py:104-112` and `train.py:229-238` select checkpoints strictly by `val`.
- **Q27 (RGB encoder executed):** Refuted — `model.py:203-214` skips RGB when `video=False`.
- **Q28 (text decoder/tokenizer present):** Refuted — `vocab_size=0`, `0` decoder weights, `tokenizer=None`.
- **Q31 (hidden continuous translation checkpoint):** Refuted — all 6 checkpoints under `C:\Relay\models\` are `lite` isolated classifiers.
- **Q39 (non-sign rejection on `current`):** Refuted — all-zero input returns `'today'` (`0.9212`, `accepted=True`).

### Q49. Items marked UNKNOWN and what resolves them — **CONFIRMED**
- Per-archive Zenodo byte sizes/MD5s (Q6): re-query Zenodo API record `4010759` metadata (no video download needed).
- Perceptual duplicates among `3,132` deleted clips (Q11): impossible without raw video media or previously stored frame hashes.
- Exact Vercel deployment commit SHA (Q42): inspect Vercel Dashboard / `vercel inspect`.
- `teach-clips` Storage bucket existence & authenticated RLS CRUD (Q44): check Supabase Dashboard Storage + run one signed-in upload/select/delete test.
- Feature normalization ablation impact (Finding F): run controlled ablation on cached `isl-mc-v1` vs visibility-checked / x-y-only variants.

### Q50. Additional defects discovered during audit — **CONFIRMED**
1. **`docs/page.tsx:261,375,385` & `README.md:88,113,122,169,195` say `263` signs and stale FP16 recipe** (`models/full/manifest.json` has `262` labels; `ctc_head` has `263` outputs only because index `0` is blank).
2. **`config/sentences.json:18`** maps `"i go university": "I am going to the university."`, referencing `"go"`, which does not exist in `demo_signs.txt` (30) OR `models/full/manifest.json` (262).
3. **`ml/src/islml/metrics.py:49`** computes `wrong / len(confidences) <= target` (total samples denominator) instead of selective risk `wrong / accepted`, AND `models/current` `val` hit `97.8%` (`1` error in `45` samples = `2.2% <= 5%`), collapsing `threshold` to **`0.0`**.
4. **`models/full` test coverage gap:** `4` of `262` training classes have `0` test clips (`47/258` test-present classes `<100%`).
5. **Transient Render Free `502`:** First `curl.exe` hit returned an HTML `502` page; second request immediately returned `HTTP 200` (`0.37s`). Free-tier cold-start/restart resilience should be handled cleanly by the frontend.
6. **Training/serving resize & dtype drift:** `cache.py:38-39,83` uses `960px` max side + `float16`; `use-interpreter.ts:46` + `session.py:66` use `640px` max side + `float32`.
7. **Contract drift:** `protocol.ts` omits `ready.protocol` (`app.py:459`) and `frame.boxes` (`session.py:97`) and uses type casts instead of Zod.
8. **Out-of-repo training script:** `retrain_clean.py` lives in Antigravity scratch folder, not inside `C:\Relay`, making the active checkpoints non-reproducible from git alone.
9. **Local `C:\Relay\.env` vs `Relay-Handoff.zip` / `docs`:** `README.md:113` still documents the broken overnight FP16 recipe rather than the FP32 clean recipe actually deployed.

### Q51. Proposed order of work with dependencies & rollback — **CONFIRMED**
1. **Freeze baseline (no code change):** Preserve `models/current`, `models/full`, `data/cache`, and all hashes in Q18 in a read-only baseline folder; commit `retrain_clean.py` into `ml/` as a documented reproducible config. *Rollback:* N/A (read-only).
2. **Fix live inference-window parity first (biggest immediate win, zero retraining):** Add timestamped segment tracing + `segmenter_v2` (hysteresis, static-hold preservation, idle trimming, truncation flag, visibility gating), remove semantic dedup in `composer.py`, and re-run the **11-MOV live replay** (target: `Exp 10/11`, `Lite ≥9/11`). *Depends on:* #1. *Rollback:* feature flag back to `segmenter_v1`.
3. **Fix truth & contract hygiene:** Reconcile `262` vs `263`, update `README.md`, remove unreachable `"go"` phrase or mark phrase-book helper separately from `"translation"`, fix `metrics.py` selective-risk formula, add Zod schemas matching `protocol.py` + `/api/*`, verify Supabase `teach-clips` bucket & RLS. *Depends on:* #1. *Rollback:* git revert.
4. **Add non-sign/OOD calibration (before any model swap):** Collect webcam negative/unknown clips (idle, hands rising, out-of-vocab, partial hands), fit validation temperature, set non-zero `threshold` on `current` (never `0.0`), record `openSetCalibrated`. *Depends on:* #2. *Rollback:* restore original `manifest.json`.
5. **Cache-compatible isolated-sign improvements (separate `models/experiments/`):** Multi-seed FP32 runs reusing `data/cache/*.npz`, capped class-balanced CE, feature geometry ablation (new schema `isl-mc-v2` if modified). *Depends on:* #1–#4. *Rollback:* keep `models/current` and `models/full` untouched until promotion gates pass.
6. **Continuous ISL translation (separate research track):** Inventory legal continuous ISL datasets with reviewed gloss + English sentence pairs; train neural sequence encoder + decoder (separate from INCLUDE isolated clips). *Depends on:* data availability & Deaf/native ISL linguistic review.

### Q52. Deliverable created without promoting any model — **CONFIRMED**
`AUDIT_VERIFY.md` written to `C:\Relay\AUDIT_VERIFY.md` (and copied to `C:\Users\anshu\Downloads\AUDIT_VERIFY.md`). No checkpoint, cache, frontend build, or deployment was altered or promoted.
