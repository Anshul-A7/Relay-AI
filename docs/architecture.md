# Architecture (Release 1)

```mermaid
flowchart LR
  Cam[capture] -->|latest frame| W1[perception worker]
  W1 -->|landmarks + masks| W2[inference worker]
  W2 -->|scores| P[abstention policy]
  P --> S[session state machine]
  S --> UI[ui transcript]
  S --> TTS[speech]
```

- Everything runs on the device. The host serves static files only.
- Workers exchange typed, versioned messages from `contracts`; transfer buffers, do not copy.
- `generation` id on every message: stop or restart bumps it, stale results are dropped.
- Offline: service worker caches app, WASM and model after first load.

## Session states
idle, observing, signing, provisional, clarify, final, speaking; any state can go to cancelled or error.

## Failure behaviour
No camera: phrase board and typing. No WebGPU: WASM. No WebGL: explain and stop capture. Model hash mismatch: refuse to load.
