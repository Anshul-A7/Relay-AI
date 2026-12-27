# ADR-002: frontend / backend / ml layout
Status: accepted. The pnpm `apps/ + packages/` scaffold was for in-browser inference. Now: `frontend`
(npm, ships prebuilt), `backend` (imports `ml`), `ml`, `contracts`. Trade-off: protocol types are written
twice; a shared fixture test guards the binary header. Plain CSS tokens replace Tailwind/Radix/Motion:
fewer dependencies for ten pages. Frame encoding uses async `canvas.toBlob`, not a Web Worker.
