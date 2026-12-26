---
id: T-017
title: "Speech-to-text mode"
storyId: US-010
specId: SPEC-001
slug: speech-to-text-mode
schemaVersion: "1.7.0"
type: Tech
agent: backend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "On-device first, consent before remote."
dependsOn: ["T-014"]
preserve: []
reviewRisks: []
browserSurfaces: []
acceptanceRefs: ["AC-001"]
---
## Objective
On-device first, consent before remote.

## Files
### Create
packages/speech/, apps/web/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-010; contracts in `packages/contracts`.

## Test Requirements
- AC-001: Microphone use is explicit, visible and stoppable, and remote processing needs consent. Verify: stop releases microphone; consent gate test.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
