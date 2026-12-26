---
id: T-007
title: "Data registry and splits"
storyId: US-004
specId: SPEC-001
slug: data-registry-and-splits
schemaVersion: "1.7.0"
type: Tech
agent: backend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "Rights rows, manifests, INCLUDE adapter, signer/video grouping; check ISL-Connect and ISL-5K terms."
dependsOn: ["T-002"]
preserve: []
reviewRisks: []
browserSurfaces: []
acceptanceRefs: ["AC-001", "AC-002"]
---
## Objective
Rights rows, manifests, INCLUDE adapter, signer/video grouping; check ISL-Connect and ISL-5K terms.

## Files
### Create
ml/src/islml/data/, ml/manifests/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-004; contracts in `packages/contracts`.

## Test Requirements
- AC-001: Every dataset used has a complete rights-register row. Verify: split leakage test fails on a planted duplicate.
- AC-002: Splits are disjoint by source video and signer, or the limitation is recorded. Verify: split leakage test fails on a planted duplicate.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
