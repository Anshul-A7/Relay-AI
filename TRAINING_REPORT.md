# Relay Training Report — Real Hardware, Curves, Checkpoints & Resume Audit

**Updated:** 2027-01-01  
**Branch:** `research/relay-final-multimodal`  
**Base Phase 2 commit:** `b4bdbb8f2f43e411992f7e7c709f440da69b7151`

---

## 1. Exact Hardware & Software Environment

| Component | Verified Value |
|---|---|
| Host OS | Windows 11 (`AMD64`) |
| CPU | AMD Ryzen 7 7445HS (6 cores / 12 threads) |
| System RAM | `15.27 GB` |
| GPU | `NVIDIA GeForce RTX 3050 Laptop GPU` (`4,096 MiB` VRAM, driver `610.64`) |
| Free Disk (`C:`) | `13.06 GB` before packages/shards → `2.71 GB` peak usage → `9.26 GB` post-run |
| Python | `3.12.13` (`C:\Relay\.venv`) |
| Key packages | `torch 2.14.1+cu130`, `transformers 5.27.1`, `glosl 0.1.0`, `pose-format 0.15.0`, `sacrebleu 2.6.0`, `sentencepiece 0.2.3`, `mediapipe 1.5.0`, `onnxruntime 1.32.0`, `numpy 2.6.0` |

---

## 2. Preserved Legacy Production Baselines (NOT Modified)

| Model | Path | Dataset / Schema | Params | Val Top-1 | Test Top-1 | ONNX SHA-256 | Safetensors SHA-256 |
|---|---|---|---:|---:|---:|---|---|
| `relay-demo` (Experimental) | `models/current/` | INCLUDE 30-label (`375/45/100`), `isl-mc-v1` | `10,316,230` | `97.78%` | `91.00%` | `7ed16da0...03907e` | `c7f7801e...a87815` |
| `relay-full` (Lite) | `models/full/` | INCLUDE 262-label (`2651/292/709`), `isl-mc-v1` | `10,435,478` | `90.41%` | `91.11%` | `51c92e86...0d13` | `7da3321c...c4417305` |

Exact morning FP32 scratch recipe preserved at `ml/scripts/retrain_clean_original_2027-01-01.py` (`SHA-256: fd211205c8de8d74298ace5b84d616e43d00a0d2e550bff747e7114bedc6fa82`). Overnight FP16 run is superseded and documented as obsolete.

---

## 3. Phase 2 Isolated Cache-Only Experiments (`models/experiments/isolated_v2/`)

| Run | Schema | Seed | Balance | Test Top-1 | Macro-F1 | Balanced Acc | ECE | Notes |
|---|---|---:|---|---:|---:|---:|---:|---|
| `v1_base_s0` | `isl-mc-v1` | `0` | none | `92.00%` | `92.84%` | `94.05%` | `0.0806` | Baseline recipe |
| `v1_bal_s0` | `isl-mc-v1` | `0` | balanced | `92.00%` | `94.16%` | `94.40%` | `0.0800` | Class-balanced |
| `v1_bal_s1` | `isl-mc-v1` | `1` | balanced | `93.00%` | `93.54%` | `94.17%` | `0.0700` | Class-balanced |
| `v1_bal_s2` | `isl-mc-v1` | `2` | balanced | `93.00%` | `94.12%` | `94.88%` | `0.0700` | Class-balanced |
| **`v2_geom_s0`** | **`isl-mc-v2`** | **`0`** | none | **`95.00%`** | `92.51%` | `93.33%` | **`0.0439`** | `T=0.869`, `thr=0.786`, selective risk `4.30%`, cov `93.00%` |

*(No candidate promoted to `models/current/` or `models/full/`.)*

---

## 4. Final RMCII Continuous ISL Pilot (`rmcii_glosl_flant5_small_v1`)

Executed visibly in an external Windows PowerShell window via `ml/scripts/launch_rmcii_training.ps1` → `ml/scripts/train_rmcii.py`.

### 4.1 Run Configuration
- **Dataset:** `pedroodb/glosl-isl` @ pinned SHA `4e73941545f5214a53d224626f277d30db663648` (`CC-BY-NC-4.0`, `research_noncommercial`).
- **Shards used:** `train-00000.tar` (`779` matched clips: `750 silver_source`, `29 weak_auto`) + `dev-00000.tar` (`160` matched clips: `149 silver_source`, `11 weak_auto`).
- **Why 2 shards instead of 233:** Full GloSL pose archive is `232.38 GB`, exceeding available laptop disk (`~3–13 GB` free on `C:`).
- **Architecture:** `RMCIIConfig(d_model=256, nhead=4, conformer_layers=4, temporal_stride=2, dropout=0.15, use_rgb=False, decoder_model="google/flan-t5-small", freeze_decoder_embeddings=True, num_gloss_classes=0)`.
- **Parameters:** `84,537,280` total / `68,087,744` trainable.
- **Optimization:** `AdamW(lr=3e-4, weight_decay=0.01)`, `CosineAnnealingLR`, `epochs=4`, `batch_size=4`, `accum=4` (effective batch `16`, `~196` optimizer steps), `seed=42`, `grad_clip=1.0`, `max_frames=160`, `target_stride=2`, quality-tier loss weighting (`silver_source=0.75`, `weak_auto=0.35`).
- **Duration & VRAM:** `754.5 s` total (~`12.6 min` incl. eval), peak PyTorch CUDA allocated **`2,971.2 MB`** (Windows `nvidia-smi` reserved peaked at `3,953 / 4,096 MiB`, `65–69°C`).

### 4.2 Exact Training Curve

| Epoch | Train Loss | Dev Loss | Epoch Sec | Throughput (`ex/s`) | Best? |
|---:|---:|---:|---:|---:|:---:|
| 1 | `4.9406` | `6.2978` | `149.1` | `5.2` | YES |
| 2 | `4.3517` | `6.2811` | `147.7` | `5.3` | YES |
| **3** | **`4.2611`** | **`6.2593`** | **`145.0`** | **`5.4`** | **BEST** |
| 4 | `4.2053` | `6.2648` | `150.0` | `5.2` | — |

### 4.3 Checkpoints & Resume Verification

| Artifact | Path | Bytes | SHA-256 / Verification |
|---|---|---:|---|
| Best checkpoint | `models/experiments/relay_final/rmcii_glosl_flant5_small_v1/best.pt` | `338,308,853` | `965425af944f5af5d0c73c0635efba574075031d7170e70102c31c389cba6790` |
| Resumable checkpoint | `models/experiments/relay_final/rmcii_glosl_flant5_small_v1/last.pt` | `726,045,237` | Read-only resume check **PASS** (`weights_only=True`, `epoch=4`, `best_val_loss=6.2593`, `1` opt group, `292` AdamW state tensors, `history_len=4`) |
| Promotion state | `candidate_not_promoted` | — | Strictly isolated from `models/current/` and `models/full/` |

### 4.4 RGB Pathway Verification (Separate from Pose-Only Pilot)
Real `facebook/dinov2-base` (`223/223` weights, `Apache-2.0`) + canonical `mediapipe-holistic-553x4-v1` + 4-region crops verified end-to-end on `data/include/videos/hello/MVI_0029.MOV` (`8` frames, `audit/data_quality/rmcii_dinov2_553_verify.json`): `region_mask_means=[1.0, 1.0, 1.0, 0.875]`, `grounding_loss=0.04301`, `gate_diag={rgb: 0.4332, pose: 0.5668}`, `peak_vram_mb=392.8`, `elapsed_s=134.1`.
