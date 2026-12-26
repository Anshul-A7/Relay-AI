---
id: T-004
title: "Setup and camera screens"
storyId: US-002
specId: SPEC-001
slug: setup-and-camera-screens
schemaVersion: "1.7.0"
type: UI
agent: frontend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "Welcome and camera check per design spec."
dependsOn: ["T-003"]
preserve: []
reviewRisks: []
browserSurfaces: ["interpreter"]
acceptanceRefs: ["AC-001", "AC-002"]
---
## Objective
Welcome and camera check per design spec.

## Files
### Create
apps/web/, packages/ui/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-002; contracts in `packages/contracts`.

## Test Requirements
- AC-001: Denied, missing and lost camera states are recoverable and stop releases all tracks. Verify: Playwright with fake camera, keyboard and denied permission.
- AC-002: Framing feedback identifies missing hands and several people. Verify: Playwright with fake camera, keyboard and denied permission.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
