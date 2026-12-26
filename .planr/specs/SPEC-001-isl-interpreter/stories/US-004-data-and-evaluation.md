---
id: US-004
title: "Data and evaluation"
specId: SPEC-001
slug: data-and-evaluation
schemaVersion: "1.7.0"
status: pending
created: "2026-12-26"
updated: "2026-12-26"
acceptanceCriteria:
  - id: AC-001
    text: "Every dataset used has a complete rights-register row"
  - id: AC-002
    text: "Splits are disjoint by source video and signer, or the limitation is recorded"
  - id: AC-003
    text: "The evaluation harness reports top-k, macro-F1, calibration and risk-coverage with confidence intervals"
---
## User Story
As a researcher, I want rights-checked data and leak-free splits, so that reported numbers can be trusted.

## Scope
Data and evaluation.

## Acceptance Criteria
- AC-001: Every dataset used has a complete rights-register row
- AC-002: Splits are disjoint by source video and signer, or the limitation is recorded
- AC-003: The evaluation harness reports top-k, macro-F1, calibration and risk-coverage with confidence intervals

## Task Breakdown
- T-007: Data registry and splits
- T-008: Evaluation harness

## Dependencies
See task `dependsOn`.

## Notes
Plan sections and review blocks apply.
