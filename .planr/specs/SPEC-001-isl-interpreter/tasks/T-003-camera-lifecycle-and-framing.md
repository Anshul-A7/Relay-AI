---
id: T-003
title: "Camera lifecycle and framing"
storyId: US-002
specId: SPEC-001
slug: camera-lifecycle-and-framing
schemaVersion: "1.7.0"
type: Tech
agent: backend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "CameraProvider, FrameSource, framing rules."
dependsOn: ["T-002"]
preserve: []
reviewRisks: []
browserSurfaces: []
acceptanceRefs: ["AC-001", "AC-002"]
---
## Objective
CameraProvider, FrameSource, framing rules.

## Files
### Create
packages/capture/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-002; contracts in `packages/contracts`.

## Test Requirements
- AC-001: Denied, missing and lost camera states are recoverable and stop releases all tracks. Verify: fake media streams cover every state.
- AC-002: Framing feedback identifies missing hands and several people. Verify: fake media streams cover every state.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
