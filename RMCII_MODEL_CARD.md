# RMCII Model Card (`research_noncommercial` — `candidate_not_promoted`)

**Architecture:** Relay Multimodal Continuous ISL Interpreter (`RMCII`, upgraded spec build on `research/rmcii-final-build`)  
**Rights lane:** `research_noncommercial` (cannot enter `commercial_clean`)  
**Release status:** **`candidate_not_promoted`** (local source implementation and tests only; hosted multi-device training is not backend-approved and full-corpus training has NOT run)

## Trained vs Untrained Capabilities (Honest Matrix)
- **Existing local isolated baselines (`models/current`, `models/full`):** Trained on `INCLUDE` (`isl-mc-v1`), live at `http://127.0.0.1:8000` (`96.15%` / `95.38%` 520-MOV replay @ `960px q=90 + SegmenterV2`).
- **Local `v2_geom_s0` candidate (`isl-mc-v2`):** Trained on `INCLUDE` 30-sign subset (`95.0%` offline test, `ECE=0.0439`), selectable in local switcher as research candidate — **NOT promoted** (single seed, `n=100`, below 3-seed balanced `v1` mean macro-F1/bal-acc).
- **Local `RMCII v2` continuous pilot (`models/experiments/relay_final/rmcii_glosl_flant5_small_v2/`):** Trained on `530` clean GloSL clips (`0.52%` of corpus, `BLEU=0.27`, `chrF++=8.03`, `ROUGE-L=3.99`, `non_empty=100%`, `TF PPL=40.7`) — **NOT ready for user translation**.
- **Structural / untrained heads in upgraded `RMCII`:** `activity`, `boundary`, `spotting`, `gloss_ctc` (omitted on GloSL), `fingerspelling_ctc`, `non_manual` — **marked `untrained_structural_only` by `model.head_status()`**.

## Mandatory Governance Flags
- `signer_independent`: **`false`**
- `human_reviewed`: **`false`**
- `openSetCalibrated`: **`false`**
- `commercial_ok`: **`false`**


## Post-audit training scope (2027-01-01)

- The current `train_full.py` entry point is **GloSL pose-only pose-to-text pretraining**. `rgb_enabled=false` and `isign_enabled=false`; the current full trainer does not train DINOv2/DINOv3 or consume iSign RGB+pose pairs.
- Hosted `cuda_ddp` and `torch_xla_spmd` execution is **blocked** until real DDP gradient synchronization and XLA SPMD mesh/sharding are implemented and validated. `hosted_full_train_enabled=false`; `--full` fails closed.
- Unreviewed natural GloSL captions are `weak_auto` with an absolute `0.20` loss factor. OCR/page-furniture/markup examples are excluded. This does not establish that pose sequences and captions are semantically aligned.
- The final generation report uses the best committed validation checkpoint. A best checkpoint is stored separately and verified by SHA-256.
- The added local hardening suite has 13 passing tests. These tests do not establish hosted TPU/GPU execution, signer-independent quality, human review, or open-set calibration.
