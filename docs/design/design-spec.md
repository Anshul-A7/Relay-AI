# Relay design system
Source of truth: `frontend/src/app/globals.css`. White by default; dark and system are optional.

| Token | Value | Use |
|---|---|---|
| bg / soft / line | #ffffff / #faf9f6 / #e9e5de | paper, panels, hairlines |
| ink / muted | #1f1e1b / #6e6a62 | text |
| clay | #b4532f | primary action |
| left / right | #3f63a8 / #c2603b | the two hands, everywhere |
| sage | #3c7453 | signing, success |

Type: Source Serif 4 (headings, transcript), Instrument Sans (interface). Pills 99px, panels 24-32px.
Signature: the two "living hands". Components: btn, icon, pills, status, notice, stage + dock, line,
composer, tile, switch, segmented, entry, group, steps.

Motion: GSAP for the hands and headline; Motion for navigation, feed, lists and state changes.
`prefers-reduced-motion` turns it off. Vendored from React Bits (MIT + Commons Clause, licence beside the
files): SplitText, Magnet, SpotlightCard. GSAP uses its own no-charge licence, not an OSI licence.
This departs from the "CSS motion first" UI rule by owner request.

Copy: short, plain, one idea per line. Say what works; never imply translation without a model.

Layouts: public site (cinematic scroll story), sign-in split screen, dashboard (sidebar 248/80 px, drawer and
bottom bar on phones).

## Critique, 2026-12-27
| Finding | Status |
|---|---|
| Newest message scrolled out of view | fixed |
| "0 ms" shown before the tracker had loaded | fixed: shows "Starting" |
| Hero hands too small | fixed |
| Screen reader pass, contrast audit, Deaf-user testing, performance profile | not done |
