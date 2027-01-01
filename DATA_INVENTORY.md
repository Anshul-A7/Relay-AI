# Relay Data Inventory & Rights Register

**Audited:** 2027-01-01  
**Branch:** `research/relay-final-multimodal`  
**No fabricated records:** Every count, revision SHA, byte size, checksum, and access blocker below comes directly from local files or live Hub/portal probes.

---

## 1. Summary Access Matrix

| Dataset | Revision / Ref | License | Rights Lane | Commercial OK? | Access Status | Local Assets |
|---|---|---|---|---|---|---|
| **INCLUDE** (`AI4Bharat / IIT Madras`) | `zenodo-4010759` | CC-BY-4.0 | `research` | Yes (with attribution) | **Acquired local** | `3,652` cached `isl-mc-v1` `.npz` (`65,217,665 B`), `520` raw `.MOV` (`7,135,835,328 B`), `manifest.jsonl` (`984,800 B`) |
| **GloSL-ISL** (`pedroodb/glosl-isl`) | `4e73941545f5214a53d224626f277d30db663648` | CC-BY-NC-4.0 | `research_noncommercial` | **No** | **Public pose shards (2-shard pilot downloaded)** | `train-00000.tar` (`1,001,431,040 B`, `800` `.pose`), `dev-00000.tar` (`1,001,830,400 B`, `794` `.pose`), `annotations.csv` (`17,729,635 B`) |
| **iSign** (`Exploration-Lab/iSign`) | `e4ee6c5f0d9d` | CC-BY-NC-SA-4.0 | `research_noncommercial` | **No** | **BLOCKED** (`gated=auto`, needs accepted terms + `HF_TOKEN`) | Not downloaded |
| **ISLTranslate** (`Exploration-Lab/ISLTranslate`) | `github-main` | CC-BY-NC-SA-4.0 | `research_noncommercial` | **No** | **Partial via GloSL-ISL** (direct GitHub API returned HTTP 403 rate limit) | Not downloaded directly |
| **ISL-Spot / Every Sign Counts** | `everysigncounts-2026-12` | CC-BY-4.0 *(annotations only)* | `research_noncommercial` | **No** | **BLOCKED** (video rights belong to original broadcasters, not granted by annotation licence) | Not downloaded |
| **FDMSE-ISL** (`RKMVERI / FDMSE`) | `portal-pending` | Academic / non-commercial | `research_noncommercial` | **No** | **BLOCKED** (reviewed academic portal approval required) | Not downloaded |

### Pretrained Backbones Used (Apache-2.0)

| Model | Hub ID | Revision SHA | License | Purpose |
|---|---|---|---|---|
| **DINOv2-base** | `facebook/dinov2-base` | `f9e44c814b77` | Apache-2.0 | Visual patch backbone (verified on real INCLUDE `.MOV`, `223/223` weights) |
| **FLAN-T5-small** | `google/flan-t5-small` | `0fc9ddf78a1e` | Apache-2.0 | Pretrained English seq2seq decoder for continuous GloSL pose-to-English pilot |

---

## 2. Dataset Details & Real-Data Audits

### 2.1 INCLUDE (Isolated Signs — Frozen Baseline)
- **Schema:** `isl-mc-v1` (`15 pose + 21 LH + 21 RH + 24 face = 81 × 4`).
- **Cached total:** `3,652` files (`65,217,665 B`), `262` lexical sign labels (CTC blank index `= 263`).
- **Raw video subset on disk:** `520` `.MOV` files (`7,135,835,328 B`, demo 30-label subset: `train=375, val=45, test=100`).
- **Full split counts (`models/full/manifest.json`):** `train=2,651, val=292, test=709`.
- **Missing fields:** No signer IDs published (`signer_independent=false`); isolated labels only (no continuous sentences or non-manual annotations).
- **RGB+553 verification:** `data/include/videos/hello/MVI_0029.MOV` (`8` frames) verified with real `facebook/dinov2-base` + `mediapipe-holistic-553x4-v1` (`audit/data_quality/rmcii_dinov2_553_verify.json`): `region_mask_means=[1.0, 1.0, 1.0, 0.875]`, `grounding_loss=0.04301`, `gate_diag={rgb:0.4332, pose:0.5668}`, `peak_vram_mb=392.8`.

### 2.2 `pedroodb/glosl-isl` (Continuous ISL Pose Shards)
- **Metadata audit source:** `audit/data_quality/continuous_isl/AUDIT_REPORT.md` + `glosl_annotations_audit.json`.
- **Total corpus size:** `126,846` rows across `233` pose tar shards = **`232.38 GB` total**.
- **Genuine local storage blocker:** Only `~3–13 GB` free on laptop `C:` drive, so only a **2-shard pilot (~2.00 GB)** was downloaded locally. Full 232.38 GB corpus training requires cloud GPU/storage.
- **Splits (`glosl-splits-v1`, `grouped_topic` over `video_ref`):**
  - `train`: `101,481` rows (`215.38 h`, `4,845` unique `video_ref`)
  - `dev`: `12,683` rows (`26.59 h`, `602` unique `video_ref`)
  - `test`: `12,682` rows (`27.06 h`, `610` unique `video_ref`)
- **Overlap & uniqueness:**
  - Duplicate IDs: `0`
  - `video_ref` overlap: `train ∩ dev = 0`, `train ∩ test = 0`, `dev ∩ test = 0` (`33` rows have empty `video_ref`)
  - Exact lowercased sentence overlap: `train ∩ dev = 482` unique texts (`4.18%` unique, `5.66%` rows); `train ∩ test = 428` unique texts (`3.78%` unique, `4.80%` rows)
- **Missing fields (honest omissions):**
  - `gloss`: **`126,846 / 126,846` EMPTY** → `gloss_head` omitted (`num_gloss_classes=0`).
  - `gloss_type`: **`126,846 / 126,846` EMPTY**.
  - `signer`: **`126,846 / 126,846` EMPTY** → **cannot claim signer independence**.
  - `start`, `end`: **`126,846 / 126,846` EMPTY**.
  - `video_file`: **`126,846 / 126,846` EMPTY** (pose-only per Ashutosh Modi 8 Oct 2026 note; no raw videos).
- **Verified binary `.pose` shard audit (`audit/data_quality/continuous_isl/pose_shard_audit.json`):**

| Shard | Bytes | SHA-256 | `.pose` Members | Inspected / OK | NaN / Inf | Point Histogram | Mean Conf | Median / p95 Raw Frames | Errors |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|
| `train-00000.tar` | `1,001,431,040` | `a139155a197ae28db3838b8a9797df493b58a595675c47ea215ba89e1f6c3159` | `800` | `60 / 60` | `0 / 0` | `{543: 60}` | `0.9338` | `123.5 / 331.5` | `0` |
| `dev-00000.tar` | `1,001,830,400` | `2d737c21047dd8a39169dabf3615e4c5226ba00645a60d7ae05d390436a81720` | `794` | `60 / 60` | `0 / 0` | `{543: 60}` | `0.9390` | `119.0 / 201.25` | `0` |

- **Verified binary `.pose` component header order:**
  `[('POSE_LANDMARKS', 33), ('FACE_LANDMARKS', 468), ('LEFT_HAND_LANDMARKS', 21), ('RIGHT_HAND_LANDMARKS', 21)]` (`glosl-holistic-543x4-v1`).
- **Real caption/OCR quality findings on pilot shards:**
  - `train-00000.tar` (`800` matched): median `4` words; `<3w = 270`, `>=3w = 530`, `>=5w = 370`. Contains textbook stories (*Akbar & Birbal*) mixed with OCR/markup noise (`"Page 111"`, `"2"`, `"blank"`, `"1"`, `"4"`, `"5"`).
  - `dev-00000.tar` (`794` matched): median `4` words; `<3w = 319`, `>=3w = 475`, `>=5w = 352`. Contains textbook poems (*Puppy and I*, *Rip Van Winkle*) mixed with OCR/markup noise (`"page"`, `"64"`, `"Unit 7"`, `"blank"`, `"space"`, `"dash"`).
  - `classify_text_quality()` in `ml/src/islml/rmcii/datasets.py` automatically marks markup/OCR noise as `weak_auto` (`weight=0.35`) and drops empty/1-char strings (`unusable`). Evaluation reports **both** all dev clips and `clean (>=3 words)` dev clips transparently.
- **Metadata file SHA-256 checksums (`audit/data_quality/continuous_isl/`):**
  - `card.json`: `8cf7e3155ca72e6866bef77fc2bddc72dc2d8024f004348f03cb90a514d7c240` (`4,540 B`)
  - `summary.json`: `6f1a651d98b6c55f3702aa71712e0fabdf3dbb61f5f10191e0004ecb9ec2bac0` (`3,300 B`)
  - `annotations.csv`: `7effbdbd937b9bd3c073ca370a536736be22c6245e818cd7bdc131ddc87b4fee` (`17,729,635 B`)

---

## 3. Rights-Lane Isolation Rules

Enforced in code by `require_lane_compatible()` (`ml/src/islml/rmcii/schemas.py`):
- Any checkpoint trained with `glosl-isl`, `isign`, `isltranslate`, `isl-spot`, or `fdmse-isl` is strictly tagged `research_noncommercial` and **cannot** enter a `commercial_clean` build.
- Raw dataset videos, `.tar` shards, secrets (`.env`, `HF_TOKEN`, Supabase keys, Google credentials), and restricted weights are excluded from Git commits and source archives.
