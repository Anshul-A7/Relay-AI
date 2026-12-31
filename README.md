# Relay AI

**Indian Sign Language (ISL) recognition and two-way communication platform.**

Relay tracks hands, face, and upper-body landmarks in real time, recognizes isolated ISL signs using a PyTorch Conformer model, and composes everyday English sentences with rule-based phrase matching and honest confidence abstention.

> **Honest scope:** Relay performs **isolated-sign recognition over a closed vocabulary with rule-based sentence composition** — not open-domain continuous ISL translation. No trained sign weights are committed to this repository. Confidence scores are never fabricated, signs have not yet been reviewed by Deaf signers, and Relay is not intended for emergencies, medical diagnosis, or safety-critical use.

---

## Core Capabilities

- **Live Interpret (`/interpret/`)** — Browser webcam capture streamed over WebSocket (`/ws/interpret`) to MediaPipe Holistic (81 normalized landmarks per frame), automatic pause segmentation, HiDPI skeleton overlay with connected facial contours and fingertip highlights, confidence abstention, and optional speech output.
- **Live Captions (`/listen/`)** — Two-way conversation companion turning spoken English (`en-IN`, `en-US`, `en-GB`) or Hindi (`hi-IN`) into large real-time captions with adjustable size, transcript copy/export, and one-click handoff to Sign Studio.
- **Phrases / Sign Studio (`/phrases/`)** — Type or speak a phrase to preview matching sign sequences with playback speed control (`0.5×`–`1.25×`) and editable quick phrases.
- **Teach Relay (`/record/`)** — Consent-gated webcam clip recording (up to 12 s) with anonymous signer codes for personal adaptation; custom recordings are weighted **3×** during demo model fine-tuning.
- **Model Inspector (`/model/`)** — Displays live model readiness, feature schema compatibility, validation-calibrated abstention threshold, honest evaluation flags, and `val`/`test` metrics straight from the backend.
- **Documentation & Site Map (`/docs/`, `/sitemap.xml`)** — End-to-end user guide, architecture diagrams, dataset overview, external reference baselines, live model telemetry, and XML/human-readable sitemaps.
- **Accounts & Security** — Optional Supabase Auth (Email verification, Google OAuth, password recovery, persistent sessions, profile avatars, and JWT-protected private routes).

---

## Architecture

| Layer | Technology | Responsibility |
|---|---|---|
| **Frontend** | Next.js 16 (static export), React, TypeScript, Motion, GSAP | Responsive web UI served statically from `frontend/out` (Vercel-ready) |
| **Backend** | FastAPI, Uvicorn, WebSocket Protocol v1 | Streaming inference, pause segmentation, safe media streaming, JWT checks |
| **Perception** | MediaPipe Holistic Landmarker | Extracts 81 landmarks/frame (15 pose, 21 left hand, 21 right hand, 24 face) |
| **ML Pipeline** | PyTorch, safetensors (`isl-mc-v1`) | Resumable download, landmark caching, SSL pretraining, supervised training, SHA-256 packaging |
| **Identity** | Supabase Auth | Email/password, Google OAuth, recovery emails, persistent sessions |

Strict module boundaries are enforced across the repository:
- `frontend` → `contracts`
- `backend` → `ml`
- `ml` never imports `backend`

---

## Model & Data

- **Dataset:** **INCLUDE** (Indian Lexicon Sign Language Dataset, IIT Madras & AI4Bharat, CC BY 4.0) — 4,287 videos across 263 everyday signs.
- **Feature schema (`isl-mc-v1`):** 81 landmarks × 4 values (`x, y, z, visibility`) = 324 dims, shoulder-centered and shoulder-width-scaled, concatenated with 324 velocity dims and 5 presence masks (653 dims/frame). Meaning-preserving augmentations only — **never horizontally mirrored** (handedness changes meaning in ISL).
- **Default real-time model (`lite`):** 10.4M-parameter landmark-only Conformer (`dim=256`, `4 heads`, `6 layers`, FP16 AMP). Trained from random initialization (10 self-supervised masked-span pretraining epochs + supervised training) on all 263 signs, then fine-tuned into the focused 30-sign vocabulary in `config/demo_signs.txt`.
- **Integrity:** Packaged as `model.safetensors` with a SHA-256 verified `manifest.json` and validation-only abstention threshold (target false acceptance ≤ 0.05).

### Model Presets (`ml/src/islml/model.py`)

| Preset | Input | Size | Decoder / Fusion | Use case |
|---|---|---|---|---|
| `tiny` | RGB + Keypoints | 1.25M | 1 / 1 | Unit tests & smoke checks |
| `lite` *(active)* | Landmarks only | 10.4M | 0 / 0 | Standard real-time inference & single-GPU training |
| `base` | RGB + Keypoints | 65.8M | 4 / 2 | Multi-GPU continuous sentence research |
| `large` | RGB + Keypoints | 346M | 6 / 3 | Cluster-scale research |

---

## Repository Layout

```text
frontend/     Next.js static web application (out/)
backend/      FastAPI server, WebSocket streaming, segmenter, composer (islserver)
ml/           Features, Conformer model, data loaders, training & packaging (islml)
config/       Demo vocabulary (demo_signs.txt) and phrase book (sentences.json)
contracts/    Shared wire protocol and test fixtures
deploy/       Production Dockerfile
docs/         Engineering guides, architecture notes, and Supabase setup
scripts/      Environment setup utilities
```

---

## Quick Start (Local)

### Windows
1. Run `START.bat` once to install dependencies, download the MediaPipe Holistic landmarker, and launch the server at `http://localhost:8000`.
2. Run `TRAIN.bat` to execute the resumable 4-stage pipeline (download INCLUDE → extract landmarks → train full 263-sign model → fine-tune 30-sign demo model).
3. Restart `START.bat` to load `models/current/`.

### macOS / Linux
```bash
uv venv --python 3.12
uv pip install -c requirements.lock -e .
.venv/bin/python scripts/setup.py
.venv/bin/python -m islserver --open
```

### Environment Variables
Copy `.env.example` to `.env` (never commit `.env` or secret keys):
- `SUPABASE_URL` / `SUPABASE_PUBLISHABLE_KEY` — optional Supabase Auth (public keys only; never use `service_role` keys here).
- `ISL_MODEL_DIR` — `models/current` (default, 30 demo signs) or `models/full` (263 signs).
- `ISL_ENABLE_RECORDING` — `1` to enable Teach Relay recording endpoints.
- `NEXT_PUBLIC_ISL_SERVER` — backend HTTPS URL when deploying the frontend separately (e.g. on Vercel).
- `NEXT_PUBLIC_SITE_URL` — production frontend origin used to generate `/sitemap.xml`.

---

## Verification & Checks

```bash
# Python backend & ML
uv pip install -e ".[dev]"
pytest
ruff check ml backend scripts tests

# Frontend
cd frontend
npm ci
npx tsc --noEmit
npm test
npm run build
```

---

## Deployment

- **Frontend (Vercel):** Set Root Directory to `frontend` (static export via `output: "export"`). Add `NEXT_PUBLIC_ISL_SERVER` once the backend is hosted, and `NEXT_PUBLIC_SITE_URL` for canonical sitemap URLs.
- **Backend (Render / Docker):** See `render.yaml` and `deploy/Dockerfile`. The Python API requires a container with enough memory for PyTorch and MediaPipe Holistic (free 512 MB instances are insufficient).

---

## Credits & Licences

- **Landmarks:** Google MediaPipe Holistic
- **Dataset:** INCLUDE (Indian Lexicon Sign Language Dataset, IIT Madras & AI4Bharat) — CC BY 4.0
- **Continuous reference:** iSign (IIT Kanpur) — CC BY-NC-SA 4.0 (not bundled)
- **Privacy:** Local history stays in browser storage; Teach Relay recordings are consent-gated and excluded from git.
