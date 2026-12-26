---
id: T-012
title: "Session state machine and transcript"
storyId: US-006
specId: SPEC-001
slug: session-state-machine-and-transcript
schemaVersion: "1.7.0"
type: Tech
agent: backend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "States, events, cancellation by generation id."
dependsOn: ["T-002", "T-011"]
preserve: []
reviewRisks: []
browserSurfaces: []
acceptanceRefs: ["AC-001", "AC-002"]
---
## Objective
States, events, cancellation by generation id.

## Files
### Create
packages/session/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-006; contracts in `packages/contracts`.

## Test Requirements
- AC-001: Sliding-window recognition emits each sign once. Verify: every transition and stale-result case.
- AC-002: Low-confidence input leads to clarification, never a final result. Verify: every transition and stale-result case.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
