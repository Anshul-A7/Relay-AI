# Design specification

> Selected direction: quiet — calm, light-first conversation tool
> Status: **unverified** (written from the plan; no rendered studio or browser check yet). content_provenance: inferred.

## 1. Color Palette
| Role | Light | Dark | Usage |
|---|---|---|---|
| Primary | `#1F5FBF` | `#8AB4F8` | main action, focus |
| Accent | `#0F6E66` | `#5FD0C4` | signing detected |
| Background | `#FFFFFF` | `#0F1216` | page |
| Surface | `#F4F6F8` | `#1A1F26` | panels |
| Text | `#1A1F2B` | `#E8EBF0` | body |
| Muted | `#55606E` | `#A8B1BE` | secondary |
| Success / Warn / Danger | `#1E6B3A` / `#8A5300` / `#B3261E` | `#7BD69A` / `#F2C266` / `#FF9C94` | status, always with icon and words |

Light is the default; dark is a user setting. Text-role colors compute to at least 5.6:1 on Surface in both themes.

## 2. Typography
| Role | Family | Weight | Size / line |
|---|---|---|---|
| H1 | system-ui stack | 650 | 28/36 |
| Heading | system-ui | 600 | 20/28 |
| Body | system-ui, Noto Sans Devanagari fallback | 400 | 16/24 |
| Transcript | system-ui | 500 | 28/38, user-scalable to 40 |
| Label | system-ui | 500 | 14/20 |

## 3. Spacing & Layout
Scale 4, 8, 12, 16, 24, 32, 48. Radius 8 and 12. Max width 1200. Phone (<768): camera on top (max 45dvh), transcript below, controls fixed at bottom. Desktop: camera 7 of 12 columns, transcript 5.

## 4. Components Inventory
- **Button** primary, secondary, danger; default, hover, focus, active, disabled, busy. Minimum 48×48.
- **CameraView** permission-needed, loading, live, paused, denied, lost. Mirrored preview.
- **FramingHint** one instruction at a time: ok, hands out, too far, too dark, several people.
- **StatusChip** idle, watching, signing, checking, please repeat, speaking.
- **TranscriptLine** provisional (muted, dashed edge, "checking"), final, corrected, typed, rejected.
- **CandidatePicker** up to three choices plus "none of these".
- **SpeechControls** stop, repeat, speed.
- **PhraseBoard** grid, edit mode, empty state.
- **PrivacyBadge** "on this device"; changes if anything would leave it.
- **ScopeBanner** current level and vocabulary.

## 5. Navigation & Layout Patterns
Three destinations: Interpret, Phrases, Settings. Bottom tabs on phone, top bar on desktop. No modals during a session except permission and destructive actions.

## 6. Iconography
Lucide line icons, 20 and 24 px, always labelled.

## 7. Motion & Interaction Hints
120–180 ms fades only for state changes. No looping animation near the camera. `prefers-reduced-motion` removes transitions. Optional screen flash or vibration mirrors audio events, since a Deaf user cannot hear them.

## 8. Component Overrides
None.

## 9. Screen Inventory
| Screen | Purpose | Key components | States |
|---|---|---|---|
| Welcome | language, privacy, permission | Button, PrivacyBadge | skip, denied |
| Camera check | get framed | CameraView, FramingHint | ready, not ready, error |
| Interpret | sign and be heard | CameraView, StatusChip, TranscriptLine, CandidatePicker, SpeechControls, ScopeBanner | empty, active, abstain, error |
| Phrases | fallback speech | PhraseBoard | empty, offline |
| Settings | voice, text, privacy, data | form controls | no voices |

## 10. Open Questions
- Do Deaf users prefer word-by-word text or one confirmed phrase? Default: provisional words, then confirm.
- Auto-speak or tap-to-speak? Default: tap-to-speak until false acceptance is measured.
