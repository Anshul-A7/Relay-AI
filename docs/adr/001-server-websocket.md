# ADR-001: Server inference over WebSocket
Status: accepted (owner directive 2026-12-26).
| Option | For | Against |
|---|---|---|
| WebSocket + JPEG frames | simple, ordered, one port, easy to host and test | more bandwidth, TCP stalls on bad links |
| WebRTC | better on lossy networks | TURN server, much more to operate |

Decision: WebSocket with a 3-frame window. About 40 KB per 480x562 frame was observed, so 15 fps is roughly
5 Mbit/s upload; lower fps or JPEG quality on slow links. Revisit WebRTC if field measurements require it.
Replaces the earlier local-first / ONNX-in-browser plan and the .planr tasks built on it.
