# Rules for coding agents

## Before any work
Read the build plan, `DECISIONS.md`, `docs/progress.md`, then the task file.

## Loop for each task
1. Take the next task in `docs/progress.md` (the .planr tasks are superseded).
2. Set its `status: in-progress`.
3. Check current official docs for any API you use.
4. Write tests with the code. Run them.
5. Update the package README, `docs/progress.md`, and task status (`done` only with passing evidence).
6. Commit: `T-NNN: summary`.

## Hard rules
- Never fabricate results, demo output or metrics. Label mocks as mocks.
- Never claim a test passed without running it.
- Frames stream to our server only; store video only via the consented Record tool. No telemetry or runtime CDN assets.
- No dataset use without a rights-register row. Never mix `research` and `commercial` lanes.
- Splits are disjoint by signer and source video.
- Feature preprocessing changes bump the feature-schema version and update both languages.
- No new dependency without a stated module, licence and reason.
- `frontend -> contracts`; `backend -> ml`; the ML code never imports the server.
- A rejected or changed decision gets an ADR in `docs/adr/`.

## Stop and ask only when
A decision in `DECISIONS.md` is unapproved and the task needs it; data access, a licence or a consent form is missing; a release gate fails after the planned experiments; or an action is destructive or costs money.

## Writing
Be concise. Report: what changed, commands run, results, what is blocked.
