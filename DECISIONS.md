# Decisions

Status: **awaiting approval**. Full register: build plan, Appendix C.1.

| ID | Question | Recommended | Alternative and its cost | Approved |
|---|---|---|---|---|
| A1 | Data lane | Non-commercial research first | Commercial-clean: drops iSign and ISLTranslate; INCLUDE (CC BY 4.0) remains | [ ] |
| A2 | Release scope | L1 to L4 levels with exit gates | One open translation model: current published ISL results make it unusable | [ ] |
| A3 | Weights | Our own, random init, plus our own self-supervised pretraining | External sign checkpoints: faster, non-commercial licences, weaker originality claim | [ ] |
| A4 | Spoken output | English | Add Hindi now: no validated data or reviewers | [ ] |
| A5 | First vocabulary | INCLUDE-50, then 263 | Custom domain list: needs our own recordings first | [ ] |

## Open questions only you can answer
1. Can you reach Deaf ISL signers or a qualified reviewer (school, association, ISLRTC)? L1 can be built without one; no public claim can be made.
2. Do you plan to sell or deploy this for an organisation? It settles A1.

## Unknowns that experiments will settle
- Whether landmarks keep enough finger detail (T-009).
- Whether INCLUDE signer identity can support a signer-disjoint split (T-007).
- WebView2 camera, WASM threads and WebGPU behaviour (T-016).
- ISL-Connect access and ISL-5K licence (T-007).
