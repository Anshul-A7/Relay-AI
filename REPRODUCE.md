# Reproducing Relay RMCII & Verifying Baselines

Use the training-only packages listed in `requirements-rmcii-train.txt`. Do not blindly replace the hosted runtime's platform-provided `torch` or `torch_xla` builds. The commands below cover historical local reproduction and protected-baseline checks only. Hosted full training is currently blocked; see `RMCII_KAGGLE_PREFLIGHT_CHECKLIST.md`.

---

## 1. Environment & Tests

```powershell
Set-Location C:\Relay
git status --short
# Backend + ML unit tests (includes RMCII schema, fusion, causal streaming, and dataset checks)
& "C:\Relay\.venv\Scripts\pytest.exe" backend/tests ml/tests -q

# Frontend typecheck & unit tests (unchanged Phase 2 Zod contracts)
Set-Location C:\Relay\frontend
npx tsc --noEmit
npx vitest run
```

## 2. Stage Verified GloSL Pose Pilot Shards (No Bulk 232 GB Download)

Pinned immutable Hub revision: `4e73941545f5214a53d224626f277d30db663648` (`CC-BY-NC-4.0`, `research_noncommercial`):
- `data/glosl_sample/train-00000.tar` (`1,001,431,040 B`, SHA-256 `a139155a197ae28db3838b8a9797df493b58a595675c47ea215ba89e1f6c3159`)
- `data/glosl_sample/dev-00000.tar` (`1,001,830,400 B`, SHA-256 `2d737c21047dd8a39169dabf3615e4c5226ba00645a60d7ae05d390436a81720`)
- `audit/data_quality/continuous_isl/annotations.csv` (`17,729,635 B`, SHA-256 `7effbdbd937b9bd3c073ca370a536736be22c6245e818cd7bdc131ddc87b4fee`)

```powershell
# Verify RGB DINOv2 + canonical 553x4 Holistic pathway on one real INCLUDE video
Set-Location C:\Relay
& "C:\Relay\.venv\Scripts\python.exe" -u ml/scripts/verify_rmcii_rgb553.py
```

## 3. Existing Local Pilot Reproduction (Historical Run)

The command below reproduces the previously reported 530/1,200-sample local pilot, not the newly patched full trainer and not the final multimodal model. Use it only to reproduce that historical experiment.

## 4. Run Resumable RMCII Continuous Pilot Training (External Terminal)

```powershell
# Visible external PowerShell launcher (writes strictly to models/experiments/relay_final/)
Start-Process -FilePath "conhost.exe" -ArgumentList "powershell.exe","-NoExit","-ExecutionPolicy","Bypass","-File","C:\Relay\ml\scripts\launch_rmcii_training.ps1" -WindowStyle Normal
```

Direct CLI equivalent (`v2` fixed recipe — sets `HF_HUB_OFFLINE=1` to avoid unneeded Hub fetches during the historical local reproduction):
```powershell
Set-Location C:\Relay
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
& "C:\Relay\.venv\Scripts\python.exe" -u ml/scripts/train_rmcii.py `
  --out models/experiments/relay_final/rmcii_glosl_flant5_small_v2 `
  --epochs 10 --batch-size 4 --accum 2 --lr 5e-4 --decoder-lr 1e-4 `
  --max-frames 128 --min-train-words 3 --train-limit 1200 --dev-limit 160 --resume
```

### Hosted full training status: BLOCKED

Do not use the old generic scaling suggestion as a launch instruction. The patched `train_full.py` is GloSL pose-only, does not integrate iSign/RGB/DINO, and rejects both `cuda_ddp` and `torch_xla_spmd`. `hosted_full_train_enabled` is `false`; `--full` is intentionally blocked. Follow `RMCII_KAGGLE_PREFLIGHT_CHECKLIST.md` and do not flip the config gate until the missing backend and multimodal integration work is implemented and benchmarked.

## 5. Full 520-MOV Live Replay Parity Benchmark (Phase 2)

```powershell
Set-Location C:\Relay
$env:ISL_RUNTIME = "onnx"
$env:OMP_NUM_THREADS = "1"
& "C:\Relay\.venv\Scripts\python.exe" -u ml/scripts/replay_live_videos.py `
  --workers 3 --max-side 960 --jpeg-quality 90 --out-dir audit/replay_v2_960
```

## 6. Protected Baseline Verification

```powershell
& "C:\Relay\.venv\Scripts\python.exe" audit/baseline/verify_protected.py
```
Compares file counts, total bytes, and SHA-256 hashes of `data/cache`, `data/include/manifest.jsonl`, `data/include/videos`, `models/current`, `models/full`, `models/runs/demo_clean`, `models/runs/full_clean`, and `models/perception` against `audit/baseline/2027-01-01/baseline_inventory.json`.

## 6. Local Serving (Unchanged Production Models)

```powershell
Set-Location C:\Relay
# Default SegmenterV1 (rollback-safe)
& "C:\Relay\.venv\Scripts\python.exe" -m islserver

# Opt-in Phase 2 SegmenterV2
$env:ISL_SEGMENTER = "v2"
& "C:\Relay\.venv\Scripts\python.exe" -m islserver
```
Copy `.env.example` to `.env` for local configuration; never commit `.env` or secret tokens.
