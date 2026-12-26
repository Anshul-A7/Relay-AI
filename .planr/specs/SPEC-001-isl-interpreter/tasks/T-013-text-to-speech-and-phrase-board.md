---
id: T-013
title: "Text to speech and phrase board"
storyId: US-007
specId: SPEC-001
slug: text-to-speech-and-phrase-board
schemaVersion: "1.7.0"
type: Tech
agent: backend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "Speech queue, voices, F23 phrases, service worker."
dependsOn: ["T-002"]
preserve: []
reviewRisks: []
browserSurfaces: []
acceptanceRefs: ["AC-001", "AC-002"]
---
## Objective
Speech queue, voices, F23 phrases, service worker.

## Files
### Create
packages/speech/, apps/web/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-007; contracts in `packages/contracts`.

## Test Requirements
- AC-001: Only final or typed text is spoken and can be stopped immediately. Verify: mock synth queue and cancel; offline Playwright.
- AC-002: Phrase board works offline without a camera. Verify: mock synth queue and cancel; offline Playwright.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
