---
id: T-001
title: "Workspace and static web shell"
storyId: US-001
specId: SPEC-001
slug: workspace-and-static-web-shell
schemaVersion: "1.7.0"
type: UI
agent: frontend
status: pending
created: "2026-12-26"
updated: "2026-12-26"
rationale: "Create the Next.js static app with COOP/COEP dev headers and wire CI."
dependsOn: []
preserve: []
reviewRisks: []
browserSurfaces: ["interpreter"]
acceptanceRefs: ["AC-001"]
---
## Objective
Create the Next.js static app with COOP/COEP dev headers and wire CI.

## Files
### Create
apps/web/, package.json, .github/workflows/ci.yml

### Modify
`docs/progress.md` and related READMEs.

### Preserve (do not touch)
Build-plan original text and approved decisions.

## Technical Spec
Build plan: the features and review blocks for US-001; contracts in `packages/contracts`.

## Test Requirements
- AC-001: A static web build succeeds and CI runs typecheck and tests. Verify: pnpm build exports static files; CI green.

## Definition of Done
Tests run and pass, docs updated, limits recorded, committed.
