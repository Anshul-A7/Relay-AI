# System design

## Requirements
Live camera to English text and speech; all inference on the server; continuous phrases; honest uncertainty;
bounded latency under slow networks. Constraints: no trained model or continuous annotations yet; CPU-only
development machine; small team.

## Data flow
```mermaid
flowchart LR
  cam[Browser camera] -->|JPEG + capture time, max 3 unacked| ws[WebSocket]
  ws --> slot[latest-frame slot]
  slot --> percep[MediaPipe Holistic]
  percep --> crops[hand, face, body crops + keypoints]
  crops --> seg[phrase segmenter]
  seg -->|phrase| model[SignModel: CTC + decoder]
  model --> ws2[transcript event] --> ui[review, then speech]
```

## Interfaces
Protocol: `contracts/README.md`. HTTP: `GET /api/health`, `GET /api/model`,
`GET|POST|DELETE /api/recordings`. API docs at `/api/docs`.

## Model (features `isl-mc-v1`, 15 fps, up to 192 frames)
Video encoders for body, hands (shared) and face ((2+1)D residual CNN), a keypoint encoder, cross-cue
attention with missing-cue tokens, 2x temporal downsampling, Conformer blocks, then CTC, isolated-sign and
English-decoder heads. Presets: tiny 1.25M (tests), base 65.8M, large 346M parameters (263 signs, 8k vocab).
Training: masked-span keypoint prediction, then CTC + classification + translation, resumable.

## Measured (development container, 1 CPU core, no GPU)
| Stage | Result | Conditions |
|---|---|---|
| Vision + crops | 41 ms median, 57 ms p95 | 60 copies of one 480x562 photo, hands absent |
| Frame round trip | 46 ms median, 62 ms p95 | same, localhost |
| Base model encode | 1.48 s / 30 frames, 3.15 s / 75 frames | random weights, excludes text decoding |

Not measured: accuracy (no model), GPU latency, hands-visible vision cost, Windows, real networks, load.

## Reliability and scale
Latest-frame slot (drop, never queue); stale capture times ignored; per-session state; session limit;
frame size and idle limits; reconnect with backoff, unfinished phrases discarded; model hash and feature
schema checked at load; one inference at a time per process.
To scale: one process per GPU behind a sticky load balancer. Revisit when more than a few sessions are
concurrent: batched inference, a separate perception pool, WebRTC if measured jitter requires it.

## Known gaps
- Phrase boundaries are a motion heuristic. A learned boundary head needs annotated continuous data.
- Partial results re-encode the growing phrase; there is no cached streaming encoder.
- Fingerspelling, numbers and non-manual grammar need labelled data; no separate heads exist.
- No video augmentation beyond speed, brightness and cue dropout (flips/rotations change meaning).
