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

## Get translation working
1. **`TRAIN.bat`** (NVIDIA GPU) or `ml/notebooks/train_isl.ipynb` (Colab/Kaggle).
2. The trained model lands in `models/current/`. Restart `START.bat`. The Model page shows what it can do.

| Data | Gives | Note |
|---|---|---|
| INCLUDE Greetings + Pronouns, `include50` | 6 signs, proves the loop | over 5 GB download |
| INCLUDE, all | 263 isolated signs | 57 GB |
| iSign | sentence translation | gated, research only, very large |
| Your own clips (Record page) | your domain | add more manifests to `train --manifest` |

Single-sign data does not teach sentences. Expect weak results for new signers.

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
