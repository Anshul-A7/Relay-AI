---
id: T-011
title: "Streaming inference and abstention"
storyId: US-006
specId: SPEC-001
slug: streaming-inference-and-abstention
schemaVersion: "1.7.0"
type: Tech
agent: backend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "Sliding window, merge, calibrated threshold, stage timings, replay harness (F25)."
dependsOn: ["T-005", "T-010"]
preserve: []
reviewRisks: []
browserSurfaces: []
acceptanceRefs: ["AC-001", "AC-002", "AC-003"]
---
## Objective
Sliding window, merge, calibrated threshold, stage timings, replay harness (F25).

## Files
### Create
packages/inference/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-006; contracts in `packages/contracts`.

## Test Requirements
- AC-001: Sliding-window recognition emits each sign once. Verify: replay fixtures: repeats, silence, unknown sign.
- AC-002: Low-confidence input leads to clarification, never a final result. Verify: replay fixtures: repeats, silence, unknown sign.
- AC-003: Latency per stage is measured against plan targets. Verify: replay fixtures: repeats, silence, unknown sign.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
