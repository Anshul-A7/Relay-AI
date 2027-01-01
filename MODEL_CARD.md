# Model Card — Relay `RMCII` Continuous ISL Pilot (`candidate_not_promoted`)

**Model ID:** `rmcii_pose543_flant5_small_v1`  
**Artifact:** `models/experiments/relay_final/rmcii_glosl_flant5_small_v1/best.pt` (`SHA-256: 965425af944f5af5d0c73c0635efba574075031d7170e70102c31c389cba6790`)  
**Promotion state:** **`candidate_not_promoted`** (experimental research pilot — **NOT** production ready)  
**Rights lane:** **`research_noncommercial`** (`CC-BY-NC-4.0`)

---

## 1. Intended Use & Out-of-Scope Uses

- **Intended use:** Non-commercial research checkpoint verifying end-to-end `RMCII` graph-pose Conformer → pretrained `FLAN-T5-small` wiring, binary GloSL `.pose` shard decoding, quality-weighted loss scaling, atomic resumable checkpointing, and failure-mode diagnostics.
- **NOT intended for:**
  - Real-world accessibility, medical, legal, emergency, or Deaf-hearing communication.
  - Commercial deployment (trained on `CC-BY-NC-4.0` `pedroodb/glosl-isl`).
  - Live sentence translation serving (currently collapses to `<pad></s>`, `BLEU=0.00`).

## 2. Lineage, Architecture & Schemas

- **Architecture:** `RMCIIModel` (`84.54M` total / `68.09M` trainable params), pose-only mode (`use_rgb=False`).
- **Pose schema:** `glosl-holistic-543x4-v1` (`33 pose + 468 face + 21 LH + 21 RH`, shoulder-centred).
- **Decoder:** `google/flan-t5-small` (Apache-2.0, revision `0fc9ddf78a1e`), frozen shared embeddings.
- **Training data:** `pedroodb/glosl-isl` @ pinned SHA `4e73941545f5214a53d224626f277d30db663648` (`train-00000.tar`: `779` clips; `dev-00000.tar`: `160` clips — **0.61%** of the full 126,846-row corpus).
- **Required citations:** iSign (ACL 2024), ISLTranslate (ACL 2023), CISLR (EMNLP 2022), PoseStitch-SLT (EMNLP 2025), WSLP 2025 overview, and Ashutosh Modi (IIT Kanpur) pose-only usage note.

## 3. Known Limitations & Failure Modes

1. **Immediate `<pad></s>` EOS collapse (`BLEU=0.00`, `chrF++=0.00`, `ROUGE-L=0.00`):** Only `196` optimizer steps on 1 shard (`779` clips) is severely under-trained; step-0 logit for `</s>` (`-8.45`) beats all content tokens.
2. **No signer independence (`signer_independent=false`):** `pedroodb/glosl-isl` has `126,846/126,846` empty `signer` IDs.
3. **No human review (`human_reviewed=false`):** No Deaf/native ISL signer linguistic evaluation performed.
4. **No RGB training:** Trained pose-only; `DINOv2 + 553×4` RGB pathway verified structurally on `hello/MVI_0029.MOV` only.
5. **No gloss / spotting / NMF supervision:** Empty `gloss` in GloSL; `ISL-Spot` blocked on video rights; no NMF labels acquired.
6. **Caption noise:** GloSL pilot shards contain textbook OCR/markup (`"page"`, `"64"`, `"Unit 7"`, `"blank"`), mitigated via `classify_text_quality()` downweighting.
7. **Uncalibrated open-set rejection (`openSetCalibrated=false`).**

## 4. Recommended Path to a Usable Continuous ISL Model (Cloud GPU)
1. Stage all 233 `pedroodb/glosl-isl` pose shards (`232.38 GB`) on cloud storage (or obtain gated `iSign` via `HF_TOKEN`).
2. Clean/drop textbook markup noise (`page`, `unit`, `blank`, `dash`, lone numbers) strictly in the training filter while keeping raw dev/test slices audited transparently.
3. Train Stage 1 (pose-Conformer alignment warmup / CTC or contrastive objective if gloss exists, or higher-step `FLAN-T5-small/base` seq2seq with `label_smoothing=0.1` and tied/careful decoder LR `5e-5`–`1e-4`) on >=16–24 GB VRAM for tens of thousands of steps.
4. Evaluate seen vs unseen sentences separately and conduct native Deaf/ISL signer human review before any promotion.
