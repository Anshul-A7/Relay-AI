---
id: T-005
title: "Perception worker"
storyId: US-003
specId: SPEC-001
slug: perception-worker
schemaVersion: "1.7.0"
type: Tech
agent: backend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "Holistic Landmarker worker, self-hosted assets, masks, resampling, left/right self-test."
dependsOn: ["T-002", "T-003"]
preserve: []
reviewRisks: []
browserSurfaces: []
acceptanceRefs: ["AC-001"]
---
## Objective
Holistic Landmarker worker, self-hosted assets, masks, resampling, left/right self-test.

## Files
### Create
packages/perception/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-003; contracts in `packages/contracts`.

## Test Requirements
- AC-001: Perception runs in a worker without queue growth. Verify: recorded-video run shows bounded queue and correct handedness.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
