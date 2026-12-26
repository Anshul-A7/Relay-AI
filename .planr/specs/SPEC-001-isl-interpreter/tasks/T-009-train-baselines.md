---
id: T-009
title: "Train baselines"
storyId: US-005
specId: SPEC-001
slug: train-baselines
schemaVersion: "1.7.0"
type: Tech
agent: backend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "BiLSTM, TCN, Conformer, GCN, pretraining experiments."
dependsOn: ["T-006", "T-007", "T-008"]
preserve: []
reviewRisks: []
browserSurfaces: []
acceptanceRefs: ["AC-001"]
---
## Objective
BiLSTM, TCN, Conformer, GCN, pretraining experiments.

## Files
### Create
ml/src/islml/{models,training}/, ml/configs/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-005; contracts in `packages/contracts`.

## Test Requirements
- AC-001: Experiments follow plan section 7.7 and are reproducible from config. Verify: overfit-one-batch test; three seeds; model card.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
