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

## 4. Final RMCII Continuous ISL Pilots (`v1` Broken Ablation vs `v2` Fixed)

Executed visibly in an external Windows PowerShell window via `ml/scripts/launch_rmcii_training.ps1` → `ml/scripts/train_rmcii.py`.

### 4.1 Root Causes Found & Fixed Between `v1` and `v2`
1. **9.4× encoder hidden-state scale explosion (`mem_to_t5`):** Measured `google/flan-t5-small`'s real encoder output at `mean=0.00248, std=0.10678` (`RMSNorm`). `v1`'s `nn.LayerNorm(t5_d)` forced `proj_mem` to `std=1.0045`, exploding random step-0 CE loss from **`3.524` → `25.372`** (`27.41` in real 1-batch check) and causing immediate `<pad></s>` collapse (`BLEU=0.00`). Fixed in `model.py` using `nn.LayerNorm(t5_d, elementwise_affine=False)` × learned `mem_scale` initialized to `0.7 × t5.encoder.final_layer_norm.weight` (`proj_std ≈ 0.10`).
2. **`transformers 5.27.1` kernel API spam / HTTP 429:** Every `.train()`/`.eval()` switch hit `huggingface.co/api/kernels/...`. Fixed via `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` (**`2.4×` faster throughput**, zero 429 errors).
3. **Training hygiene:** Differential LR (`encoder=5e-4`, `decoder=1e-4`), 10% linear warmup + cosine decay, and training-only OCR noise filter (`min_train_words=3`, dropping `779 → 530` short/markup clips like `"1"`, `"2"`, `"Page 111"`, `"blank"` while keeping dev evaluation unfiltered `n=160` + clean `n=102`).

### 4.2 Side-by-Side Run Comparison (`pedroodb/glosl-isl` 2-Shard Pilot, `CC-BY-NC-4.0`)

| Metric | `v1` (LayerNorm `std=1.0`) | **`v2` (RMSNorm `std=0.10`, Fixed)** | Delta |
|---|---:|---:|---:|
| Train / Dev clips | `779 / 160` | `530 / 160` (clean train) | — |
| Epochs / Resumed live? | `4` (no) | **`10` (resumed from ep 2!)** | Live resume proven |
| Throughput (`ex/s`) | `5.2–5.4` | **`11.6–13.4`** | **`2.4×` faster** |
| Peak PyTorch VRAM | `2,971.2 MB` | **`2,560.3 MB`** | `-411 MB` |
| Best Dev Loss (CE) | `6.2593` (ep 3) | **`4.4201` (ep 6)** | **`-1.8392`** |
| `non_empty_rate` (`n=160`) | `0.00%` (`<pad></s>`) | **`100.00%`** | Collapse cured |
| `ALL (n=160)` BLEU / chrF++ / ROUGE-L | `0.00 / 0.00 / 0.00` | **`0.19 / 7.55 / 3.10`** | Real signal |
| **`CLEAN >=3w (n=102)` BLEU / chrF++ / ROUGE-L** | `0.00 / 0.00 / 0.00` | **`0.27 / 8.03 / 3.99`** | Real signal |
| `best.pt` SHA-256 | `965425af...ba6790` | **`78a1282b...91117e`** | Isolated in `relay_final/` |

### 4.3 `v2` Exact Training Curve & Live Probe Progression

| Epoch | Train Loss | Dev Loss | Epoch Sec | `ex/s` | Live Probe Sample (4 fixed dev sentences) |
|---:|---:|---:|---:|---:|---|
| 1 | `3.4287` | `4.5136` | `45.4` | `11.7` | `'Then, he sat on the floor.'` (1 unique) |
| 2 *(resumed)* | `2.8229` | `4.4341` | `45.8` | `11.6` | `'and then he sat down and sat down.'` (1 unique) |
| 3 | `2.6921` | `4.4573` | `44.3` | `12.0` | — |
| 4 | `2.5361` | `4.4270` | `41.9` | `12.7` | `'Then he sat down and sat down and sat down.'` (1 unique) |
| 5 | `2.4120` | `4.4560` | `44.7` | `11.9` | — |
| **6 (`BEST`)** | **`2.2994`** | **`4.4201`** | **`39.6`** | **`13.4`** | `'What do you do when you are bored?'` |
| 7 | `2.2150` | `4.4864` | `40.9` | `13.0` | — |
| 8 | `2.1685` | `4.4665` | `41.6` | `12.7` | **4/4 unique!** (`'Then, he sat down.'`, `'What do you do...'`, `'The dog is sitting on a tree.'`, `'...on the ground.'`) |
| 9 | `2.1280` | `4.4715` | `43.5` | `12.2` | — |
| 10 | `2.1114` | `4.4710` | `42.3` | `12.5` | **4/4 unique!** (`'The dog is sitting on a tree.'`, `'What do you do...'`, `'The dog was sitting on the grass.'`, `'...on the ground.'`) |

*(Disk safety note: `ep=2` initially hit a transient `ios_base::badbit set` writing `last.tmp`; superseded `v1/last.pt` and partial `last.tmp` were removed to free `1.44 GB`, `last.pt` saving was hardened to every 2 epochs with fallback, and `v2` resumed cleanly from `last.pt` epoch 1.)*

### 4.4 Checkpoints & Resume Verification

| Artifact | Path | Bytes | SHA-256 / Verification |
|---|---|---:|---|
| **`v2` Best checkpoint** | `models/experiments/relay_final/rmcii_glosl_flant5_small_v2/best.pt` | `338,308,000+` | `78a1282bf0f9c4cb300c383b762455510712a06b264cc994be8f447dde91117e` |
| **`v2` Resumable checkpoint** | `models/experiments/relay_final/rmcii_glosl_flant5_small_v2/last.pt` | `726 MB` | **Live-resumed** from epoch 1 → epoch 2–10 (`RESUMED ... at epoch 2`) |
| `v1` Ablation checkpoint | `models/experiments/relay_final/rmcii_glosl_flant5_small_v1/best.pt` | `338,308,853` | `965425af944f5af5d0c73c0635efba574075031d7170e70102c31c389cba6790` |
| Promotion state | `candidate_not_promoted` | — | Strictly isolated from `models/current/` and `models/full/` |

### 4.4 RGB Pathway Verification (Separate from Pose-Only Pilot)
Real `facebook/dinov2-base` (`223/223` weights, `Apache-2.0`) + canonical `mediapipe-holistic-553x4-v1` + 4-region crops verified end-to-end on `data/include/videos/hello/MVI_0029.MOV` (`8` frames, `audit/data_quality/rmcii_dinov2_553_verify.json`): `region_mask_means=[1.0, 1.0, 1.0, 0.875]`, `grounding_loss=0.04301`, `gate_diag={rgb: 0.4332, pose: 0.5668}`, `peak_vram_mb=392.8`, `elapsed_s=134.1`.
