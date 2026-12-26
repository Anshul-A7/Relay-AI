---
id: US-006
title: "Live recognition"
specId: SPEC-001
slug: live-recognition
schemaVersion: "1.7.0"
status: pending
created: "2026-12-26"
updated: "2026-12-26"
acceptanceCriteria:
  - id: AC-001
    text: "Sliding-window recognition emits each sign once"
  - id: AC-002
    text: "Low-confidence input leads to clarification, never a final result"
  - id: AC-003
    text: "Latency per stage is measured against plan targets"
---
## User Story
As a signer, I want live results that admit uncertainty, so that I am not misrepresented.

## Scope
Live recognition.

## Acceptance Criteria
- AC-001: Sliding-window recognition emits each sign once
- AC-002: Low-confidence input leads to clarification, never a final result
- AC-003: Latency per stage is measured against plan targets

## Task Breakdown
- T-011: Streaming inference and abstention
- T-012: Session state machine and transcript

## Dependencies
See task `dependsOn`.

## Notes
Plan sections and review blocks apply.
