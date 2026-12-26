---
id: T-015
title: "Phrase recognition and sentence layer"
storyId: US-008
specId: SPEC-001
slug: phrase-recognition-and-sentence-layer
schemaVersion: "1.7.0"
type: Tech
agent: backend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "Boundaries, CTC, fingerspelling, constrained gloss-to-English. Needs reviewed data."
dependsOn: ["T-014"]
preserve: []
reviewRisks: []
browserSurfaces: []
acceptanceRefs: ["AC-001", "AC-002"]
---
## Objective
Boundaries, CTC, fingerspelling, constrained gloss-to-English. Needs reviewed data.

## Files
### Create
ml/, packages/inference/, packages/session/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-008; contracts in `packages/contracts`.

## Test Requirements
- AC-001: Sign error rate on unseen-signer phrases meets the L2 gate. Verify: L2 gate report; trace check rejects invented words.
- AC-002: Every content word in output traces to a recognised token. Verify: L2 gate report; trace check rejects invented words.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
