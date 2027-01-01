# RMCII Reproduction Guide

## 1. Local Verification (Windows PowerShell 5.1, `C:\Relay`)
```powershell
Set-Location C:\Relay
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
& "C:\Relay\.venv\Scripts\pytest.exe" backend/tests ml/tests -q

Set-Location C:\Relay\frontend
npx tsc --noEmit
npx vitest run
```

## 2. Real HTTP 206 Range + Stateful Streaming Benchmark
```powershell
Set-Location C:\Relay
& "C:\Relay\.venv\Scripts\python.exe" -u ml/scripts/verify_rmcii_final_smoke.py
```

## 3. Local Web App with All 5 Model Slots (`SegmenterV2`)
```powershell
Set-Location C:\Relay
$env:ISL_SEGMENTER = "v2"
$env:ISL_RUNTIME = "onnx"
& "C:\Relay\.venv\Scripts\python.exe" -m islserver
# Open http://127.0.0.1:8000/model (or /interpret)
```

## 4. Hosted Full-Corpus Training (Kaggle TPU v5e-8 / T4 ×2 or Colab)
1. Upload `RMCII_FINAL_SOURCE.zip` + open `notebooks/rmcii_kaggle_colab_train.ipynb`.
2. Add read-only `HF_TOKEN` inside Colab/Kaggle **Secrets** (never paste into code/chat/logs).
3. Accept gated terms on Hugging Face UI for `Exploration-Lab/iSign` and (if using DINOv3) `facebook/dinov3-vitb16-pretrain-lvd1689m`.
4. Run the mandatory 300–500-step benchmark gate first; then run:
```bash
python -m islml.rmcii.train_full \
  --config ml/configs/rmcii_final.yaml \
  --run-id rmcii_final_full_v1 \
  --full \
  --epochs 20 \
  --decoder-model google/flan-t5-base \
  --remote-store /content/drive/MyDrive/Relay-RMCII \
  --resume auto
```
- Resume modes: `--resume auto` (default), `--resume required` (fails loudly if no verified `COMMITTED.json`), `--resume none` (fresh run only).
- Validate any checkpoint: `python -m islml.rmcii.train_full --validate-checkpoint <path>`.
