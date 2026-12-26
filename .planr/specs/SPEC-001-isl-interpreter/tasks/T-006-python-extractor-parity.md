---
id: T-006
title: "Python extractor parity"
storyId: US-003
specId: SPEC-001
slug: python-extractor-parity
schemaVersion: "1.7.0"
type: Tech
agent: backend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "Python extraction with the same model file and normalisation."
dependsOn: ["T-002", "T-005"]
preserve: []
reviewRisks: []
browserSurfaces: []
acceptanceRefs: ["AC-002"]
---
## Objective
Python extraction with the same model file and normalisation.

## Files
### Create
ml/src/islml/preprocessing/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-003; contracts in `packages/contracts`.

## Test Requirements
- AC-002: Python and TypeScript features match within 1e-4 on shared fixtures. Verify: cross-language golden fixtures.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
