# RMCII Model Card (`research_noncommercial` — `candidate_not_promoted`)

**Architecture:** Relay Multimodal Continuous ISL Interpreter (`RMCII`, upgraded spec build on `research/rmcii-final-build`)  
**Rights lane:** `research_noncommercial` (cannot enter `commercial_clean`)  
**Release status:** **`candidate_not_promoted`** (code, tests, and cloud staging complete; **full-corpus hosted training NOT yet run**)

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
