---
id: US-001
title: "Foundation and contracts"
specId: SPEC-001
slug: foundation-and-contracts
schemaVersion: "1.7.0"
status: pending
created: "2026-12-26"
updated: "2026-12-26"
acceptanceCriteria:
  - id: AC-001
    text: "A static web build succeeds and CI runs typecheck and tests"
  - id: AC-002
    text: "Contract schemas reject invalid payloads and are versioned"
---
## User Story
As a developer, I want a typed monorepo with shared contracts, so that modules can be built independently.

## Scope
Foundation and contracts.

## Acceptance Criteria
- AC-001: A static web build succeeds and CI runs typecheck and tests
- AC-002: Contract schemas reject invalid payloads and are versioned

## Task Breakdown
- T-001: Workspace and static web shell
- T-002: Contracts v1

## Dependencies
See task `dependsOn`.

## Notes
Plan sections and review blocks apply.
