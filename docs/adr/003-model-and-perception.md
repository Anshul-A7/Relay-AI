# ADR-003: Perception and model
Status: accepted. MediaPipe Holistic (Apache-2.0, general landmark detector) locates hands, face and pose;
it is not our sign model. Recognition uses RGB crops plus keypoints in our own randomly initialised network.
(2+1)D CNN + Conformer chosen over a video Transformer: trains on less data and memory.
`tokenizers` is pinned below 1.0 (1.0 removed the trainer module). Revisit after the first real baseline,
with per-cue ablations.
