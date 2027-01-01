# RMCII Data Quality & Rights Report

**Date:** 2027-01-01  
**Branch:** `research/rmcii-final-build`  
**Rights lane:** `research_noncommercial`

## 1. Source Audit Summary

| Source | Revision | License | Access Status | Records | Missing / Quality Findings |
|---|---|---|---|---:|---|
| **INCLUDE** | `zenodo-4010759` | CC-BY-4.0 | Acquired local | `3,652` cached `isl-mc-v1` + `520` raw `.MOV` | Isolated labels only (`262`); **0 signer IDs published**. |
| **GloSL-ISL** | `4e73941545f5214a53d224626f277d30db663648` | CC-BY-NC-4.0 | Public pose shards; **HTTP 206 verified**; `index.csv` (`7,755,640 B`, sha256 `047cf1a6...`) | `126,846` (`101,481` train / `12,683` dev / `12,682` test) | `232.38 GB` across `233` shards; **`126,846/126,846` empty `gloss`, `gloss_type`, `signer`, `start`, `end`, `video_file`**. `0` duplicate IDs, `0` non-empty `video_ref` split overlap (`33` empty `video_ref` isolated). Pilot shards contain textbook OCR/markup (`"Page 111"`, `"page"`, `"64"`, `"Unit 7"`, `"blank"`, `"dash"`). |
| **iSign** | `e4ee6c5f0d9d` | CC-BY-NC-SA-4.0 | **BLOCKED (`gated=auto`)** | Pending access | Needs accepted terms + `HF_TOKEN` in Colab/Kaggle Secrets. |
| **ISLTranslate** | `github-main` | CC-BY-NC-SA-4.0 | Partial via GloSL | Pending dedup | Direct GitHub API HTTP 403 rate limit during probe; overlaps iSign/GloSL. |
| **FDMSE-ISL** | `portal-pending` | Academic reviewed | **BLOCKED (portal)** | `40,033` videos, `2,002` signs, `20` Deaf signers | Pending academic approval; official signer-independent splits. |
| **ISL-Spot / Every Sign Counts** | `everysigncounts-2026-12` | CC-BY-4.0 (annotations only) | **BLOCKED (video rights)** | `33.5K` exemplars | Video pixels strictly forbidden by `require_video_rights()`. |

## 2. Live HTTP 206 Indexed Fetch Verification
- Clip `1782bea75c7d-1` (`tars/poses/train-00000.tar`, `offset=512`, `size=995,957 B`) fetched remotely via `fetch_byte_range()` (`HTTP 206 Partial Content`, exact `Content-Range`, `0` NaN/Inf, decoded `(113, 543, 4)` @ `25.0 fps`, `ts_end=4.48s`).

## 3. Pretrained Visual / Decoder Revisions
- `facebook/dinov3-vitb16-pretrain-lvd1689m`: `sha=5931719e67bb`, **`gated=manual`** (separate custom license acceptance required).
- `facebook/dinov2-base`: `sha=f9e44c814b77`, `Apache-2.0`, public fallback (`223/223` cached).
- `google/flan-t5-base`: `sha=7bcac572ce56`, `Apache-2.0`, public primary decoder candidate.
- `google/flan-t5-small`: `sha=0fc9ddf78a1e`, `Apache-2.0`, public comparison decoder (`cached`).


## 4. Post-audit caption supervision policy

- The source manifest still has `126,846/126,846` rows with empty `gloss`, `gloss_type`, `signer`, `start`, `end`, and `video_file`.
- Natural-looking but unreviewed captions are now assigned `weak_auto` (`0.20` absolute loss factor), not `silver_source` (`0.75`). The loss denominator is the count of eligible examples, so a batch containing only `0.20` examples is actually attenuated to 20% rather than normalized back to full strength.
- OCR/page furniture and markup patterns such as `Page 111`, `Page 111. ...`, `Unit 7`, `New words`, standalone page numbers, and common HTML-like markup are excluded. This is heuristic filtering and still requires a random-sample human audit.
- `human_reviewed=false` remains true. Filtering cannot create missing gloss, signer identity, timing, video linkage, or ground-truth semantic alignment.
