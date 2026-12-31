# Relay

Indian Sign Language to English text and speech. The browser captures the camera; a Python
server does all vision and model inference.

> **No trained sign model is included.** Camera, tracking, phrase detection, transcript, typing, speech,
> phrases, captions and recording work now. Signs are not translated until you train and install a model.
> Nothing is faked. Not validated by Deaf signers. Not for medical, legal or emergency use.

## Run it (Windows)
Double-click **`START.bat`**. First run installs `uv`, Python 3.12, the libraries and the vision model
(needs internet), then opens http://localhost:8000. The website is already built, so Node is not needed.

macOS/Linux: `uv venv --python 3.12 && uv pip install -c requirements.lock -e . && .venv/bin/python scripts/setup.py && .venv/bin/python -m islserver --open`

## Accounts (optional)
Add two Supabase values to `.env` to require sign-in: [docs/supabase.md](docs/supabase.md).

## Get sign recognition working
Run `START.bat` once, then `TRAIN.bat`. Full instructions: [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md).
It trains on INCLUDE (263 signs, CC BY 4.0), then a demo model on `config/demo_signs.txt`. Signs are recognised
one at a time (hands down between them) and composed into sentences with `config/sentences.json`.
This is not open-domain translation. Frontend work: [docs/ANTIGRAVITY_HANDOFF.md](docs/ANTIGRAVITY_HANDOFF.md).

## Layout
```
frontend/   Next.js website (static export in frontend/out)
backend/    FastAPI server: streaming, phrase detection, recording tool   (islserver)
ml/         features, model, data, training, evaluation, packaging        (islml)
contracts/  wire protocol shared by both sides, with a fixture both test
deploy/     Dockerfile        docs/   architecture, deployment, data, design, progress
```

## Develop
```
uv pip install -e ".[dev]" && pytest && ruff check ml backend scripts tests
cd frontend && npm ci && npm run typecheck && npm test && npm run build
```
