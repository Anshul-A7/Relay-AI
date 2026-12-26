---
id: US-005
title: "Baseline sign model"
specId: SPEC-001
slug: baseline-sign-model
schemaVersion: "1.7.0"
status: pending
created: "2026-12-26"
updated: "2026-12-26"
acceptanceCriteria:
  - id: AC-001
    text: "Experiments follow plan section 7.7 and are reproducible from config"
  - id: AC-002
    text: "ONNX output matches PyTorch within 1e-3 on WASM and WebGPU"
---
## User Story
As a signer, I want my isolated signs recognised, so that the app is useful at level 1.

## Scope
Baseline sign model.

## Acceptance Criteria
- AC-001: Experiments follow plan section 7.7 and are reproducible from config
- AC-002: ONNX output matches PyTorch within 1e-3 on WASM and WebGPU

## Task Breakdown
- T-009: Train baselines
- T-010: ONNX export and manifest

## Dependencies
See task `dependsOn`.

## Notes
Plan sections and review blocks apply.
