# Decisions

Status: **approved by the project owner on 2026-12-26**. Full register: build plan, Appendix C.1.

| ID | Question | Recommended | Alternative and its cost | Approved |
|---|---|---|---|---|
| A1 | Data lane | Non-commercial research first | Commercial-clean: drops iSign and ISLTranslate; INCLUDE (CC BY 4.0) remains | [x] 2026-12-26 |
| A2 | Release scope | L1 to L4 levels with exit gates | One open translation model: current published ISL results make it unusable | [x] 2026-12-26 |
| A3 | Weights | Our own, random init, plus our own self-supervised pretraining | External sign checkpoints: faster, non-commercial licences, weaker originality claim | [x] 2026-12-26 |
| A4 | Spoken output | English | Add Hindi now: no validated data or reviewers | [x] 2026-12-26 |
| A5 | First vocabulary | INCLUDE-50, then 263 | Custom domain list: needs our own recordings first | [x] 2026-12-26 |

## Open questions only you can answer
1. Can you reach Deaf ISL signers or a qualified reviewer (school, association, ISLRTC)? L1 can be built without one; no public claim can be made.
2. Do you plan to sell or deploy this for an organisation? It settles A1.

## Unknowns that experiments will settle
- Whether landmarks keep enough finger detail (T-009).
- Whether INCLUDE signer identity can support a signer-disjoint split (T-007).
- WebView2 camera, WASM threads and WebGPU behaviour (T-016).
- ISL-Connect access and ISL-5K licence (T-007).

## Changes approved 2026-12-26 (final directive)
- Server-side inference; no browser-local model. Website only. Full multi-cue RGB continuous model from the start.
- L1-L4 are evaluation labels, not release gates (supersedes the framing of A2). A5 is auxiliary training vocabulary.
- Deaf signer / reviewer available: not yet. All linguistic validation is PENDING.
- Privacy hardening and local-first are deferred by the owner.

## Engineering decisions (see docs/adr/)
ADR-001 server-side WebSocket pipeline; ADR-002 frontend/backend/ml layout; ADR-003 perception and model.
