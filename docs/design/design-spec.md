# Design system
Tokens live in `frontend/src/app/globals.css`. Light by default, dark via device or Settings.

| Token | Light | Dark | Use |
|---|---|---|---|
| primary / left | #2b3a9e / #4656d8 | #aab6ff / #93a0ff | actions, left hand |
| right | #e79b12 | #ffbd45 | right hand, notes (never body text) |
| signing | #0b6e66 | #5fd0c4 | signing activity |
| text / muted | #17213f / #525d7a | #eaedf8 / #aab3d0 | copy |

Type: Bricolage Grotesque (headings), Atkinson Hyperlegible Next (body, transcript 20-40 px), both
self-hosted (OFL). Radius 10-20. Targets 48 px (small 38 px). No looping motion.
Signature: the stage, with two-colour hand tracking and the signing-activity ribbon.
Components: btn (primary, danger, small), chip, panel, note, field, stage, transcript line
(pending, final, uncertain, discarded), phrase tile, table.

## Critique, 2026-12-27 (screenshots at 1280x800 and 390x780)
| Finding | Severity | Status |
|---|---|---|
| Session controls below the fold | critical | fixed: above the camera, camera height capped |
| "Say it" label wrapped | minor | fixed |
| Hero hands overlapped | minor | fixed |
| Record/Model hard to reach on phones | moderate | fixed: links under More |
| "More" opens Settings, not a menu | minor | open |
Not done: screen-reader pass, automated contrast audit, Deaf-user testing.
