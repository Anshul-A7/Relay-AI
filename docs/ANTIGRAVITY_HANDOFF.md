# Brief for the frontend agent (paste this into Antigravity)

You are improving the look of **Relay**, an Indian Sign Language interpreter website. The backend and model work; do not change them.

## You may change
- `frontend/src/**` (pages, components, `app/globals.css` design tokens).

## You must not change
- `backend/`, `ml/`, `contracts/`, `config/`, `models/`, `START.bat`, `TRAIN.bat`, `pyproject.toml`, `requirements.lock`.
- `frontend/src/lib/protocol.ts`, `session.ts`, `use-interpreter.ts`, `auth.ts`: the server contract. Change only with tests.
- Keep `output: "export"` in `next.config.ts`. No server-side rendering or API routes.

## Behaviour that must keep working
- Camera start, pause, resume, Done, stop; tracking overlay; preview mirrored but frames sent unmirrored.
- Provisional text (signs so far), then the final sentence; uncertain results need a tap before speaking.
- Supabase sign-in when configured, guest mode when not. Listen mic meter, Phrases, History, Teach Relay.
- Accessible names used by tests: "Start signing", "Done", "Stop", "Say it", "Record", "Save clip".
- Never show a translation the model did not produce.

## After every change
```
cd frontend
npm ci        (first time only)
npm run typecheck && npm test && npm run build
```
The website served by START.bat is the built folder `frontend/out`, so **always run `npm run build`**, then restart START.bat.
For live editing: `npm run dev`, set `ISL_ALLOWED_ORIGINS=http://localhost:3000` in `.env`, and set the server
address `http://localhost:8000` in the site's Settings page. Needs Node 24 LTS.
