# Wire protocol v1
Client -> server: JSON `start {protocol, token?}`, `pause`, `resume`, `done`, `stop`, `ping {t}`; binary frames:
16-byte header `<BBHId` (version, kind=1 JPEG, reserved, seq, captureMs) + JPEG.
Server -> client: `ready`, `frame` (tracking, activity, framing hint, timing), `ack`, `segment`, `transcript`,
`error`, `pong`. `fixtures.json` is checked by both the Python and TypeScript tests.
