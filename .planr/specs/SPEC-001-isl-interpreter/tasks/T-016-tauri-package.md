---
id: T-016
title: "Tauri package"
storyId: US-009
specId: SPEC-001
slug: tauri-package
schemaVersion: "1.7.0"
type: Tech
agent: backend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "WebView2 proof, installer, integrity check."
dependsOn: ["T-014"]
preserve: []
reviewRisks: []
browserSurfaces: []
acceptanceRefs: ["AC-001"]
---
## Objective
WebView2 proof, installer, integrity check.

## Files
### Create
apps/desktop/

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-009; contracts in `packages/contracts`.

## Test Requirements
- AC-001: A clean machine installs, uses the camera, speaks and uninstalls. Verify: clean-machine checklist.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
