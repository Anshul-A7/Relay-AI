# Relay Multimodal Continuous ISL Interpreter (`RMCII`) — Architecture

**Branch:** `research/relay-final-multimodal`  
**Base Phase 2 commit:** `b4bdbb8f2f43e411992f7e7c709f440da69b7151`  
**Protected production baseline (`master`):** `7c86a8f6e8f34ec87f46c543c99e4770f1e1af49`

`RMCII` combines the **ChatGPT Source** architectural foundation (`mediapipe-holistic-553x4-v1` holistic landmarks, 4-region crop grounding, multi-cue uncertainty design) with the **Antigravity Code** runtime/application foundation (FastAPI WebSocket server, `SegmenterV2`, Zod-validated Next.js frontend, preserved `isl-mc-v1` isolated baselines).

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    subgraph Inputs["Modality-Isolated Inputs"]
        RGB["RGB Frames [B,T,3,H,W] + rgb_mask"]
        P553["Pose 553x4 (mediapipe-holistic-553x4-v1)"]
        P543["Pose 543x4 (glosl-holistic-543x4-v1)"]
        P81["Pose 81x4 (isl-mc-v1 legacy)"]
    end

    subgraph Encoders["Pretrained Visual & Graph Pose Encoders"]
        DINO["DINOv2VisualBackbone (facebook/dinov2-base)<br/>+ FourRegionAttention [B,T,5,D]"]
        G553["HierarchicalHolisticPoseEncoder (553)<br/>body 33 / face 478 / LH 21 / RH 21 -> [B,T,4,D]"]
        G543["HierarchicalHolisticPoseEncoder (543)<br/>body 33 / face 468 / LH 21 / RH 21 -> [B,T,4,D]"]
        G81["LegacyInclude81Encoder (81)<br/>body 15 / LH 21 / RH 21 / face 24 -> [B,T,4,D]"]
    end

    RGB --> DINO
    P553 --> G553
    P543 --> G543
    P81 --> G81

    DINO --> FUSE["ReliabilityAwareFusion<br/>Cross-attn + modality dropout + hard-masked gates"]
    G553 --> FUSE
    G543 --> FUSE
    G81 --> FUSE

    FUSE --> CONF["TemporalConformerEncoder<br/>Conv1d stride=2 + N Conformer blocks<br/>Dual causal=False (offline) / causal=True (streaming)"]

    CONF --> H1["activity_head (4)"]
    CONF --> H2["boundary_head (3)"]
    CONF --> H3["spotting_head (1)"]
    CONF --> H4["isolated_attn + isolated_head (262)"]
    CONF --> H5["gloss_head (optional, omitted when 0 gloss)"]
    CONF --> H6["fingerspell_head (39 CTC)"]
    CONF --> H7["non_manual_head (8)"]
    CONF --> H8["mem_to_t5 -> Pretrained FLAN-T5 Decoder"]
    DINO -.-> H9["FourRegionAttention diversity/grounding loss"]
```

---

## 2. Module Inventory & Exact Tensor Contracts

| Module | File | Input Tensor(s) | Output Tensor(s) | Notes |
|---|---|---|---|---|
| Schemas & rights | `ml/src/islml/rmcii/schemas.py` | Raw RGB + `553×4` landmarks (`extract_region_crops_553`) | Crops `[4, S, S, 3]` `uint8`, mask `[4]` `bool` | Enforces 3 distinct schemas + `RIGHTS_REGISTER` + `require_lane_compatible()`. Missing regions remain zeroed with `mask=False`. |
| Graph group block | `ml/src/islml/rmcii/pose_encoders.py` (`GraphGroupEncoder`) | `[B, T, V, 4]` (`x,y,z,conf`) + optional `valid_mask` | Pooled `[B, T, D]`, present `[B, T]` | Builds 10 channels `(x,y,z,conf, vx,vy,vz, ax,ay,az)`, applies 2-layer normalized anatomical adjacency message passing (`einsum("ij,btjc->btic")`), masked mean pooling. |
| Holistic pose encoder (553 / 543) | `ml/src/islml/rmcii/pose_encoders.py` (`HierarchicalHolisticPoseEncoder`) | `[B, T, 553, 4]` or `[B, T, 543, 4]` | Tokens `[B, T, 4, D]`, present `[B, T, 4]` | Separate weights per schema; body (33, `_POSE33_EDGES`), face (478 or 468, dense), LH (21, `_HAND_EDGES`), RH (21, `_HAND_EDGES`). Learned `group_embed` and `missing_embed`. |
| Legacy 81-pt encoder | `ml/src/islml/rmcii/pose_encoders.py` (`LegacyInclude81Encoder`) | `[B, T, 81, 4]` | Tokens `[B, T, 4, D]`, present `[B, T, 4]` | Preserves `isl-mc-v1` (`15 pose, 21 LH, 21 RH, 24 face`) aligned to `(body, face, lh, rh)` without fabricating missing holistic points. |
| Pretrained visual backbone | `ml/src/islml/rmcii/visual_backbone.py` (`DINOv2VisualBackbone`) | `[B, T, 3, H, W]` + optional `rgb_mask` | Tokens `[B, T, 5, D]`, present `[B, T, 5]`, attn `[B*T, 4, P]` | Wraps `facebook/dinov2-base` (Apache-2.0) with bounded frame chunking (`chunk_size=4`), CLS + dense patch tokens, `freeze_all()`, `unfreeze_last_n_blocks(n)`, `unfreeze_all()`. |
| 4-region attention | `ml/src/islml/rmcii/visual_backbone.py` (`FourRegionAttention`) | Patch tokens `[N, P, D_in]` | Region tokens `[N, 4, D_out]`, attn `[N, 4, P]` | Anti-collapse grounding/diversity loss: cosine off-diagonal penalty (`0.05`) + mild entropy term (`0.001`). |
| Cross-modal fusion | `ml/src/islml/rmcii/fusion_temporal.py` (`ReliabilityAwareFusion`) | RGB `[B, T, 5, D]`, pose `[B, T, 4, D]`, masks | Fused `[B, T, D]`, `gate_diag` dict | Pose-over-RGB `MultiheadAttention` when both exist; training-time modality dropout (`mod_dropout=0.15`, never drops both); learned missing-modality tokens; hard-masked softmax gates. |
| Dual temporal encoder | `ml/src/islml/rmcii/fusion_temporal.py` (`TemporalConformerEncoder`) | `[B, T, D]`, `lengths [B]`, `causal: bool` | Memory `[B, ceil(T/stride), D]`, `enc_pad` `[B, T']` | `Conv1d(stride=2)` + sinusoidal PE + `N` Conformer blocks (Macaron FFN + MHA + depthwise GLU conv `k=15`). `causal=True` applies upper-triangular attention mask and left-only conv padding `(k-1, 0)`. |
| Full model & 9 heads | `ml/src/islml/rmcii/model.py` (`RMCIIModel`) | Keyword modality inputs | Heads dict + `grounding_loss` + `gate_diag` + FLAN-T5 seq2seq | Supports `encode_sequence()`, `forward_heads()`, `forward_translation()`, `generate_translation(num_beams=4)`, and `forward_streaming_chunk()` sharing identical weights. |
| GloSL tar dataset | `ml/src/islml/rmcii/datasets.py` (`GloslPoseTarDataset`) | Binary `.pose` tar shards + `annotations.csv` | Normalized `[T, 543, 4]` `float32`, text, `QualityTier` | First-class pose-only dataset (zero fake RGB). Shoulder-centred normalization using header `(w, h)`, NaN/Inf sanitized, clipped `[-8, 8]`, `classify_text_quality()` downweights textbook/OCR noise. |

---

## 3. Strictly Separated Pose Schemas

Three schemas are defined in `schemas.py` and **never silently reshaped, zero-padded, or interchanged**:

| Constant | String ID | Layout | Source |
|---|---|---|---|
| `SCHEMA_HOLISTIC_553` | `mediapipe-holistic-553x4-v1` | `33 pose + 478 face + 21 LH + 21 RH = 553 × 4` | ChatGPT Source holistic extraction |
| `SCHEMA_GLOSL_543` | `glosl-holistic-543x4-v1` | `33 pose + 468 face + 21 LH + 21 RH = 543 × 4` | `pedroodb/glosl-isl` binary `.pose` shards (verified header order) |
| `SCHEMA_LEGACY_INC81` | `isl-mc-v1` | `15 pose + 21 LH + 21 RH + 24 face = 81 × 4` | Frozen Antigravity INCLUDE cache (`data/cache`) |

Passing an unrecognized schema raises `ValueError`.

---

## 4. Task Heads & Honest Omissions

| # | Head | Shape | Active on GloSL pilot? | Notes |
|---:|---|---|:---:|---|
| 1 | `activity_head` | `[B, T', 4]` | Structural (unsupervised here) | `idle / signing / transition / unknown` |
| 2 | `boundary_head` | `[B, T', 3]` | Structural (unsupervised here) | `start / end / uncertainty` |
| 3 | `spotting_head` | `[B, T']` | Structural (unsupervised here) | Per-frame occurrence logit (`ISL-Spot` blocked on video rights) |
| 4 | `isolated_head` | `[B, 262]` | Structural (tested via `verify_rmcii_rgb553.py`) | Attention-pooled isolated head |
| 5 | `gloss_head` | `None` when `num_gloss_classes=0` | **Omitted** | `pedroodb/glosl-isl` has `126,846/126,846` empty `gloss` |
| 6 | `fingerspell_head` | `[B, T', 39]` | Structural (unsupervised here) | `a-z, 0-9, space + blank` CTC |
| 7 | `non_manual_head` | `[B, T', 8]` | Structural (unsupervised here) | Defined for future annotated NMF corpora |
| 8 | Pretrained `FLAN-T5` decoder | `mem_to_t5: Linear(d, t5_d)+LN(affine=False)` × `mem_scale` (init `0.7 × t5.encoder.final_layer_norm.weight`, **`std≈0.10`**) → `t5(encoder_outputs=...)` | **Yes (trained on real GloSL!)** | `google/flan-t5-small` (Apache-2.0), frozen shared embeddings. **Crucial fix:** unit `LayerNorm` (`std=1.0`) exploded step-0 CE loss from `3.52` → `25.37` and caused `<pad></s>` collapse; RMS-scale matching fixed it completely. |
| 9 | `FourRegionAttention` grounding | Diversity/entropy scalar | Verified on real INCLUDE MOV (`verify_rmcii_rgb553.py`) | Disabled (`use_rgb=False`) during pose-only GloSL pilot |

---

## 5. Quality-Weighted Losses & Rights Enforcement

- **Translation loss:** Teacher-forced cross-entropy from `FLAN-T5`, scaled by batch-mean `QUALITY_WEIGHTS` (`gold_reviewed=1.0`, `adjudicated=1.0`, `silver_source=0.75`, `weak_auto=0.35`, `unusable=0.0`, floor `0.25`).
- **RGB grounding loss:** `diversity_weight * off_diagonal_cosine^2 + 0.001 * entropy` masked by `rgb_present`.
- **Rights gate:** `require_lane_compatible(datasets, target_lane)` raises `PermissionError` if any non-commercial dataset (`glosl-isl`, `isign`, `isltranslate`, `isl-spot`, `fdmse-isl`) is requested under `commercial_clean`.

---

## 6. Inference Modes & Runtime Preservation

- **Offline full-context (`causal=False`):** Bidirectional attention + symmetric depthwise conv padding for evaluation benchmarks.
- **Streaming causal (`causal=True`, `forward_streaming_chunk()`):** Upper-triangular causal attention mask + left-only conv padding `(k-1, 0)` sharing the exact trained weights.
- **Current production runtime:** Unchanged (`models/current` and `models/full` ONNX isolated baselines remain default in `backend/islserver`), with Phase 2 opt-in `ISL_SEGMENTER=v2`, `960px JPEG q=90` capture parity, Zod-validated WebSocket/REST schemas, and `kind="phrasebook"` honesty labelling.
