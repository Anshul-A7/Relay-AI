---
id: US-003
title: "Perception"
specId: SPEC-001
slug: perception
schemaVersion: "1.7.0"
status: pending
created: "2026-12-26"
updated: "2026-12-26"
acceptanceCriteria:
  - id: AC-001
    text: "Perception runs in a worker without queue growth"
  - id: AC-002
    text: "Python and TypeScript features match within 1e-4 on shared fixtures"
---
## User Story
As the recogniser, I want stable landmark features from live and recorded video, so that training and runtime see the same input.

## Scope
Perception.

## Acceptance Criteria
- AC-001: Perception runs in a worker without queue growth
- AC-002: Python and TypeScript features match within 1e-4 on shared fixtures

## Task Breakdown
- T-005: Perception worker
- T-006: Python extractor parity

## Dependencies
See task `dependsOn`.

## Notes
Plan sections and review blocks apply.
