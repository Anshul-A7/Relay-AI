# Relay RMCII: Architecture and Executable Training Scope

**Artifact audited:** `RMCII_FINAL_SOURCE.zip` supplied with the 2027-01-01 audit.  
**Patch status:** research-only, `candidate_not_promoted`.  
**Protected production models:** unchanged by this source patch.  
**Important:** this document separates implemented components from components actually activated by the current training entry point.

## 1. Current executable stage

The patched `ml/src/islml/rmcii/train_full.py` currently implements **GloSL pose-only pose-to-text pretraining**. It constructs `RMCIIModel` with `use_rgb=False`, and reads pose/text examples from GloSL. The current training orchestration does **not** train DINOv2/DINOv3, does not join RGB clips from iSign, and does not train from iSign. The config deliberately sets:

- `training_scope: glosl_pose_only_pose_to_text_pretraining`
- `rgb_enabled: false`
- `isign_enabled: false`
- `hosted_full_train_enabled: false`

The `--full` option is rejected until the complete multimodal pipeline and an executable distributed backend are implemented and tested. Do not remove these guards to force a run.

```mermaid
flowchart LR
    A["GloSL index + pose shards"] --> B["HTTP 206 / local shard reader"]
    B --> C["543-point pose decoder and validation"]
    C --> D["Text quality filter"]
    D --> E["Pose graph encoder"]
    E --> F["Causal / offline temporal encoder"]
    F --> G["FLAN-T5 encoder-decoder translation"]
    G --> H["Dev metrics and committed best checkpoint"]
    I["RGB / iSign / DINO"] -. "not connected to this training stage" .-> G
```

GloSL natural-language captions are not verified gloss translations. The supplied data audit reports that all 126,846 records have empty `gloss`, `gloss_type`, `signer`, `start`, `end`, and `video_file` fields. Therefore the current pose-to-text run is weak-caption research pretraining, not a verified semantic translation benchmark. Text filtering can remove obvious page furniture and reduce the influence of unreviewed captions; it cannot create missing ground truth.

## 2. Components present in source

| Area | Source module | Present capability | Training-stage status |
|---|---|---|---|
| Rights and coordinate schemas | `schemas.py` | Separate 553-, 543-, and legacy 81-point schemas; rights gates; landmark-based crop extraction | Used for schema / rights validation; 543-point GloSL path active |
| Pose representation | `pose_encoders.py` | Adaptive anatomical graph blocks, structured face graph, timestamp-aware kinematics, bone/angle features, schema-specific encoders | Pose path active; RGB absent |
| Visual backbone | `visual_backbone.py` | DINOv2/DINOv3 loader, LoRA helpers, landmark-patch masks, crop/region encoders | Implemented as components, **not instantiated by `train_full.py`** |
| Cross-modal fusion | `fusion_temporal.py` | Region-aligned fusion, reliability gates, temporal Conformer, causal streaming cache and long-sequence windows | Temporal pose path active; RGB cross-modal path not exercised by GloSL trainer |
| Translation model | `model.py` | Pose-memory projection, FLAN-T5 conditioning prompt, weighted token loss, generation interface | Active with `use_rgb=False`; must be validated on human-reviewed aligned data |
| Data access | `hf_shards.py` | Indexed range reads, HTTP 206 validation, resumable downloads, SHA checks, LRU shard cache | GloSL indexed pose data path |
| Dataset policy | `datasets.py` | GloSL pose records, OCR/markup quality tiers, dedup helpers, INCLUDE legacy reader, iSign dataset adapter | GloSL active; iSign adapter is not wired into this trainer |
| Checkpointing | `storage.py` | Atomic local and persistent-store artifacts, commit markers, SHA verification, RNG state, best-model artifact | Local adapter tests pass; real hosted Drive/store semantics still require live reconnect testing |
| Training orchestration | `train_full.py` | Config loading, pose-only run, validation, resume logic and generation metrics | Single-process development path only; hosted distributed choices fail closed |

## 3. Pose schemas

The code keeps these schemas separate. It must not pad one schema to another or silently reinterpret landmark order.

| Schema | Expected points | Source |
|---|---:|---|
| `SCHEMA_HOLISTIC_553` | 553 × 4 | MediaPipe Holistic 33 pose + 478 face + 21 left hand + 21 right hand |
| `SCHEMA_GLOSL_543` | 543 × 4 | GloSL pose records with 33 pose + 468 face + 21 left hand + 21 right hand |
| `SCHEMA_LEGACY_INC81` | 81 × 4 | Existing INCLUDE cache layout; retained as a separate legacy data path |

The 468-vs-478 face distinction is handled by separate schema adapters. Missing points or modalities remain missing and are represented by masks; they are not fabricated as genuine observations.

## 4. Pose and temporal path

The pose encoder derives timestamp-aware velocity and acceleration, anatomical bone features, and joint-angle features. Invalid or non-increasing time deltas are masked. Graph aggregation uses sparse anatomical neighbour lists rather than a dense all-pairs face graph. Processing is chunked to bound activation memory while computing kinematics over the whole clip before graph chunks are applied, so the chunk boundary itself does not discard velocity context.

The temporal encoder supports offline causal evaluation and stateful streaming. The offline causal context is bounded to the same cache length used for streaming. Stateful streaming carries pose/timestamp tails and attention/convolution cache state across chunks. The local parity test added in this patch exercises sequences longer than the cache window. It does not prove hosted TPU parity or application-level camera-to-English latency.

## 5. Visual path: implemented modules, not active in current trainer

`visual_backbone.py` contains DINOv2/DINOv3 loading and landmark-grounded regional token components. Region tokens without valid landmark bounds are marked unavailable rather than treated as if the whole frame were a valid crop for that region. Static crop slots are used to avoid data-dependent gather/scatter patterns that are problematic for some XLA compilation paths.

These source components are **not equivalent to a completed visual training pipeline**. Before activation, the project still needs:
1. An actual dataset join from licensed RGB frames to the correct pose/text segments.
2. A verified temporal alignment contract and RGB validity masks.
3. DINO/region token integration into the training model and optimizer groups.
4. A real multimodal batch/collator, frame sampling policy, and memory benchmark.
5. Tests that prove visual gradients flow through the intended DINO/LoRA parameters and that region boxes align with the RGB coordinate system.
6. Human review of sign-to-caption alignment.

DINOv3 access also requires its separate manual license acceptance; DINOv2 is the public fallback in the supplied reports.

## 6. FLAN-T5 translation conditioning and limits

The patched model encodes a fixed instruction prompt with the FLAN-T5 encoder and combines that prompt representation with the projected pose memory before decoding. Training and generation use the same conditioning path. Decoder KV caching is disabled during teacher-forced training; gradient checkpointing is enabled where supported. The token loss is computed per example and per target token. The quality weights are applied as absolute per-example multipliers, normalized by the count of eligible examples rather than by the sum of weights. Consequently a batch with only 0.20-quality examples remains attenuated to 0.20 scale.

This conditioning change does not fix weak labels. A fluent decoder can produce grammatical output that is semantically unsupported by the pose sequence. Required next step is to compare FLAN-T5-base and FLAN-T5-small on the same split and checkpoint budget, with human-reviewed pairs and repetition/diversity reporting. Current GloSL captions remain weak/unverified.

## 7. Data quality and rights constraints

The supplied data-quality report records:
- GloSL: 126,846 rows across 233 shards (~232.38 GB), with all records missing gloss, signer, start/end, and linked RGB video fields.
- iSign: gated access requiring terms acceptance and an HF token; CC-BY-NC-SA-4.0.
- DINOv3: manually gated license; DINOv2 is the public Apache-2.0 fallback.
- FDMSE-ISL: access pending academic portal approval.
- ISL-Spot / Every Sign Counts: supplied rights assessment permits annotation use only; the original broadcaster video pixels remain blocked without separate permission.

The current lane is `research_noncommercial`. GloSL/iSign/FDMSE-derived artifacts must not be represented as commercially cleared. `human_reviewed`, `signer_independent`, and `openSetCalibrated` remain false.

## 8. Hosted accelerators: hardware is not backend implementation

The hardware inventory reports Kaggle TPU v5e-8 (16 GiB per chip, not one pooled 128 GiB device), Kaggle T4 ×2 (16 GB per GPU, separate memory), Colab TPU v5e-1, and Colab T4. The patched trainer explicitly rejects:
- `cuda_ddp`, because process-group setup, DDP gradient synchronization, rank-aware sampling/checkpointing are not implemented in this source snapshot.
- `torch_xla_spmd`, because SPMD activation, mesh construction, and explicit sharding are not implemented.

An ordinary XLA device is not SPMD, and two visible T4 devices are not DDP merely because the CLI has a backend name. A 300–500 optimizer-step benchmark must be run only after these backends are implemented. It must include cold compile time, steady-state throughput, memory per chip/device, input stalls, optimizer, validation and checkpoint upload/restore.

## 9. Release gates

The continuous system must not be promoted until all of the following are complete:
1. Genuine multimodal RGB + pose dataset integration and training.
2. Working CUDA DDP and/or TPU v5e SPMD with multi-process/multi-chip tests.
3. Real hosted save, hard-interruption, reconnect, and verified remote checkpoint restore.
4. Human-reviewed native ISL signer/linguist validation.
5. Signer-independent evaluation.
6. Open-set/non-sign negative calibration.
7. Fixed untouched test-set generation with BLEU, chrF++, ROUGE-L, WER, repetition/diversity, and human semantic assessment.
8. Rights review confirming every model/data artifact remains in its allowed non-commercial lane.

Until then, existing production isolated models remain untouched and the RMCII branch remains a research candidate, not a user-ready continuous translator.
