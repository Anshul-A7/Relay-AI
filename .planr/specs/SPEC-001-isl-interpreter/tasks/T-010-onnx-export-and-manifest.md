---
id: T-010
title: "ONNX export and manifest"
storyId: US-005
specId: SPEC-001
slug: onnx-export-and-manifest
schemaVersion: "1.7.0"
type: Tech
agent: backend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "Export, hash, manifest, parity in Node and browser."
dependsOn: ["T-009"]
preserve: []
reviewRisks: []
browserSurfaces: []
acceptanceRefs: ["AC-002"]
---
## Objective
Export, hash, manifest, parity in Node and browser.

## Files
### Create
ml/src/islml/export/, packages/inference/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-005; contracts in `packages/contracts`.

## Test Requirements
- AC-002: ONNX output matches PyTorch within 1e-3 on WASM and WebGPU. Verify: parity tests on both providers.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
