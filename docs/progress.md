# Progress

## 2026-12-27
Built: restructured repo; website (10 pages); streaming server; shared features; multi-cue model; INCLUDE and
iSign preparation; feature cache; pretraining + supervised training with resume; evaluation; packaging;
recording tool; START/TRAIN scripts; notebook; Docker and Render files.

Verified in the Linux dev container:
- 25 Python tests, 6 frontend tests, ruff, tsc and the production build pass.
- Real MediaPipe Holistic through the live server; headless Chromium with a fake camera for session, typing,
  pause, stop, record, delete. No browser errors, no horizontal overflow.
- Train -> resume -> package -> load -> reject tampered weights, on **synthetic** clips only.
- Dependencies resolve for Windows (not installed or run on Windows).

Pending / not verified: START.bat and TRAIN.bat on Windows; downloads from Zenodo, Hugging Face and the vision
model URL (no network access here; tests used a third-party copy of the model that is not shipped);
base/large training; accuracy; GPU latency; segmentation on real signing; Docker build; speech output and
speech recognition on real devices; Deaf signer review.

Old `.planr` tasks describe the superseded in-browser design and are kept for history only.

## Redesign as Relay (same day)
White theme, new type, motion, shorter copy, ten pages restyled. Verified in headless Chromium at 1440x900 and
390x844: no overflow or console errors; session, typing, pause, stop, record, delete and phrase editing work.
Not measured: animation performance on low-end devices.

## Next task
Run START.bat on Windows, then train the Greetings + Pronouns baseline on a GPU and record per-split results.
