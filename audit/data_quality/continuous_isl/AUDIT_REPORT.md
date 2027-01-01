# B5 Continuous ISL Pose Corpus Audit — `pedroodb/glosl-isl`

**Audited:** 2027-01-01  
**Dataset:** `pedroodb/glosl-isl` (GloSL — ISLTranslate / iSign, Indian Sign Language)  
**Pinned immutable revision SHA:** `4e73941545f5214a53d224626f277d30db663648`  
**Last modified on Hub:** `2026-12-15T14:25:24.000Z`  
**Package:** `glosl` `0.1.0` (MIT license, `requires_python >= 3.10`)  
**Bulk pose tars downloaded:** **NO** (metadata-only audit completed; no RGB downloaded).

## 1. Provenance & File Checksums

| File | Bytes | SHA-256 |
|---|---:|---|
| `card.json` | 4,540 | `8cf7e3155ca72e6866bef77fc2bddc72dc2d8024f004348f03cb90a514d7c240` |
| `diagnostics/summary.json` | 3,300 | `6f1a651d98b6c55f3702aa71712e0fabdf3dbb61f5f10191e0004ecb9ec2bac0` |
| `annotations.csv` | 17,729,635 | `7effbdbd937b9bd3c073ca370a536736be22c6245e818cd7bdc131ddc87b4fee` |

Total Hub files (`siblings`): `243` (includes `tars/poses/<split>-<NNNNN>.tar`, `index.csv`, `splits/glosl_v1.csv`, `splits/original.csv`, `diagnostics/`).

## 2. Rights & Licensing Matrix

| Dimension | Verified Status |
|---|---|
| Dataset license | **CC BY-NC 4.0** (non-commercial, attribution required) |
| Hub access | Public, `gated: false`, `private: false` |
| `glosl` Python loader license | MIT (does **not** override dataset CC BY-NC 4.0) |
| Author permission note (`card.json`) | *"Ashutosh Modi (IIT Kanpur), 8 Oct 2026: pose files may be included; do not use the video clips or any privacy-revealing information; cite the five papers above"* |
| Commercial use permitted? | **NO** (research / non-commercial only) |
| Raw videos included? | **NO** (`video_file` empty on `126,846/126,846` rows; `video_rehost: "verify"`) |
| Mandatory citations | iSign (ACL 2024), ISLTranslate (ACL 2023), CISLR (EMNLP 2022), PoseStitch-SLT (EMNLP 2025), WSLP 2025 overview |

## 3. Verified `annotations.csv` Quality Findings (`126,846` rows)

- **Splits (`glosl-splits-v1`, `grouped_topic` over `video_ref`):**
  - `train`: `101,481` (`215.38 h`, `4,845` unique `video_ref`)
  - `dev`: `12,683` (`26.59 h`, `602` unique `video_ref`)
  - `test`: `12,682` (`27.06 h`, `610` unique `video_ref`)
- **Duplicate IDs:** `0`
- **Source-video overlap (`video_ref`):**
  - `train ∩ dev`: **`0`**
  - `train ∩ test`: **`0`**
  - `dev ∩ test`: **`0`**
  - *(Note: `33` rows have empty `video_ref`.)*
- **Field missingness:**
  - `id`, `split`, `text`, `fps`, `n_frames`, `pose_file`: **`0` missing**
  - `gloss`: **`126,846 / 126,846` EMPTY** -> omit auxiliary CTC gloss head!
  - `gloss_type`: **`126,846 / 126,846` EMPTY**
  - `signer`: **`126,846 / 126,846` EMPTY** -> **NOT signer-disjoint!**
  - `start`, `end`: **`126,846 / 126,846` EMPTY**
  - `video_file`: **`126,846 / 126,846` EMPTY**
- **Exact lowercased sentence overlap across splits:**
  - `train ∩ dev`: `482` unique texts (`4.18%` unique sentences in train per `summary.json`, `5.66%` verbatim rows)
  - `train ∩ test`: `428` unique texts (`3.78%` unique sentences in train per `summary.json`, `4.80%` verbatim rows)
  - Must report seen vs unseen sentences separately during evaluation.
- **Length & FPS distributions:**
  - `text` words: `min=1`, `median=10.0`, `p95=20.0`, `max=66`
  - `n_frames`: `min=11`, `median=183.0`, `p95=437.75`, `max=2,370`
  - `fps`: `29` (`69,490`), `25` (`57,042`), `30` (`295`), `12` (`19`)
- **Transcript quality caveat:** Sample row `1782bea75c7d-1` is `"Page 111"` (caption/OCR noise present). Per the proposal/papers, only `593` (iSign) and `291` (ISLTranslate) pairs were manually validated by certified ISL signers.

## 4. Gate Decision for B5 -> B6

- **Metadata / split / license audit:** **PASS** (non-commercial research only, source-video-disjoint, pinned SHA `4e739415...`).
- **Remaining unknowns before full-scale B6 training:**
  1. `signer` IDs are absent across all 126,846 rows (cannot claim signer-disjointness).
  2. `gloss` is empty across all 126,846 rows (auxiliary CTC gloss head omitted; pure pose-to-text only).
  3. Actual `.pose` binary shard decoding via `glosl` (`unisign69` layout) & NaN/Inf/missing-part audit on downloaded sample shard **not yet executed** (no bulk tar downloaded during this pass).
  4. Native ISL signer review of held-out validation subset **not yet performed**.

**Verdict:** Ready for **architecture implementation + synthetic shape/decode unit tests** (`ml/src/islml/continuous/`) and **single-shard sample verification**. Do **NOT** bulk-download ~100+ GB of pose tars or claim commercial rights without explicit user approval.
