---
id: T-014
title: "Interpreter workspace"
storyId: US-007
specId: SPEC-001
slug: interpreter-workspace
schemaVersion: "1.7.0"
type: UI
agent: frontend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "Interpret screen, candidates, corrections, scope banner."
dependsOn: ["T-004", "T-012", "T-013"]
preserve: []
reviewRisks: []
browserSurfaces: ["interpreter"]
acceptanceRefs: ["AC-001", "AC-002", "AC-003"]
---
## Objective
Interpret screen, candidates, corrections, scope banner.

## Files
### Create
apps/web/, packages/ui/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-007; contracts in `packages/contracts`.

## Test Requirements
- AC-001: Only final or typed text is spoken and can be stopped immediately. Verify: end-to-end replay; network assertion; accessibility checks.
- AC-002: Phrase board works offline without a camera. Verify: end-to-end replay; network assertion; accessibility checks.
- AC-003: No off-origin request occurs during a session. Verify: end-to-end replay; network assertion; accessibility checks.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
