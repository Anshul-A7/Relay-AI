---
id: T-008
title: "Evaluation harness"
storyId: US-004
specId: SPEC-001
slug: evaluation-harness
schemaVersion: "1.7.0"
type: Tech
agent: backend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "Metrics, calibration, per-signer report."
dependsOn: ["T-007"]
preserve: []
reviewRisks: []
browserSurfaces: []
acceptanceRefs: ["AC-003"]
---
## Objective
Metrics, calibration, per-signer report.

## Files
### Create
ml/src/islml/evaluation/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-004; contracts in `packages/contracts`.

## Test Requirements
- AC-003: The evaluation harness reports top-k, macro-F1, calibration and risk-coverage with confidence intervals. Verify: metrics match hand-computed cases.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
