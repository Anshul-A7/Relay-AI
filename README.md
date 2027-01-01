<div align="center">

# Relay AI

**Indian Sign Language (ISL) recognition and two-way communication platform.**

Real-time MediaPipe Holistic landmark tracking · Compact 10.4M-parameter Conformer · Honest confidence abstention · Live Captions · Sign Studio

[![Live Demo](https://img.shields.io/badge/Live_Demo-relay--ai--sandy.vercel.app-b4532f?style=flat-square)](https://relay-ai-sandy.vercel.app)
[![Documentation](https://img.shields.io/badge/Docs-%2Fdocs-1f1e1b?style=flat-square)](https://relay-ai-sandy.vercel.app/docs/)
[![Next.js](https://img.shields.io/badge/Frontend-Next.js_16-1f1e1b?style=flat-square&logo=nextdotjs)](frontend/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-3c7453?style=flat-square&logo=fastapi)](backend/)
[![PyTorch](https://img.shields.io/badge/ML-PyTorch-c2603b?style=flat-square&logo=pytorch)](ml/)
[![Dataset](https://img.shields.io/badge/Dataset-INCLUDE_(CC_BY_4.0)-3f63a8?style=flat-square)](https://zenodo.org/records/4010759)

[Live Frontend](https://relay-ai-sandy.vercel.app) · [System Documentation](https://relay-ai-sandy.vercel.app/docs/) · [Architecture](#architecture) · [Model & Training](#model--training) · [Quick Start](#quick-start) · [Deployment](#deployment)

</div>

---

## Overview

Relay AI converts Indian Sign Language (ISL) into readable English text and optional speech through a browser-based camera interface. It pairs deterministic motion-landmark tracking (**MediaPipe Holistic**, 81 points per frame) with a PyTorch Conformer classifier trained from scratch on the **INCLUDE** dataset, alongside two-way conversation tools (**Live Captions** and **Sign Studio**).

> **Engineering honesty & scope**
> - Relay performs **isolated-sign recognition over a closed vocabulary with rule-based sentence composition** — not open-domain continuous ISL translation.
> - **No trained model weights are bundled in this repository.** Live predictions activate once a verified `model.safetensors` package is installed.
> - **Nothing is fabricated:** unknown or low-confidence gestures trigger abstention rather than guessed text.
> - Signs vary across regions; Deaf signer review is pending. Not intended for emergencies, medical diagnosis, or safety-critical use.

---

## Key Features

| Module | Route | Description |
|---|---|---|
| **Live Interpret** | `/interpret/` | Webcam capture streamed over WebSocket (`/ws/interpret`) with HiDPI skeleton overlay, connected facial contours, fingertip highlights, pause segmentation, confidence abstention, and optional speech. |
| **Live Captions** | `/listen/` | Two-way conversation companion turning spoken English (`en-IN`, `en-US`, `en-GB`) or Hindi (`hi-IN`) into large real-time captions with copy/export and one-click handoff to Sign Studio. |
| **Phrases (Sign Studio)** | `/phrases/` | Type or speak a phrase to break it into a sign sequence, preview matching clips at `0.5×`–`1.25×` speed, and reuse customizable quick phrases. |
| **Teach Relay** | `/record/` | Consent-gated webcam clip recording (up to 12 s) with anonymous signer codes. Custom clips are weighted **3×** during demo model fine-tuning. |
| **Model Inspector** | `/model/` | Displays live service status, schema compatibility, validation-calibrated abstention threshold, evaluation flags, and real `val`/`test` scores. |
| **System Guide & Sitemap** | `/docs/` · `/sitemap.xml` | End-to-end user documentation, architecture diagrams, external reference baselines, live model telemetry, and XML/human-readable sitemaps. |
| **Accounts & Privacy** | `/login/` · `/signup/` · `/account/` | Supabase Auth with email confirmation, Google OAuth, password recovery, persistent sessions, custom avatars, and JWT-protected private endpoints. |

---

## Architecture

Strict unidirectional module boundaries keep the codebase maintainable and testable:

- `frontend` → `contracts`
- `backend` → `ml`
- `ml` never imports `backend`

<p align="center">
  <img src="frontend/public/diagrams/01-streaming-architecture.png" alt="Relay AI End-to-End Streaming Architecture" width="920" />
</p>

| Layer | Directory | Stack | Responsibility |
|---|---|---|---|
| **Web Client** | `frontend/` | Next.js 16 (static export), React, TypeScript, Motion, GSAP | Camera capture, Live Captions, Sign Studio, History, Teach Relay, Docs, Auth UI |
| **API & Streaming** | `backend/` | FastAPI, Uvicorn, WebSocket Protocol v1 | Frame processing, pause segmentation, phrase-book composition, JWT auth, safe video streaming |
| **Perception** | `models/perception/` | MediaPipe Holistic Landmarker | Extracts 15 upper-body pose, 21 left-hand, 21 right-hand, and 24 face landmarks per frame |
| **ML Pipeline** | `ml/` | PyTorch, safetensors (`isl-mc-v1`) | Resumable data preparation, landmark caching, SSL pretraining, supervised training, SHA-256 packaging |
| **Protocol Contract** | `contracts/` | JSON fixtures & schema | Shared wire protocol verified by both Python and TypeScript test suites |

---

## Feature Schema (`isl-mc-v1`)

Instead of passing raw faces or room backgrounds to the classifier, every frame is reduced to **81 normalized landmarks × 4 values (`x, y, z, visibility`) = 324 dimensions**, centered on the shoulders and scaled by shoulder width. Concatenating 324 frame-to-frame velocity values and 5 stream presence masks produces a **653-dimensional vector per frame**.

<p align="center">
  <img src="frontend/public/diagrams/03-feature-schema.png" alt="Relay AI Feature Schema isl-mc-v1" width="920" />
</p>

**Meaning-preserving augmentations only:** edge trimming (0–8%), speed warping (`÷[0.75, 1.3]`), rotation (`±9°`), scale (`[0.85, 1.15]`), shift (`±0.15` shoulder widths), Gaussian noise (`σ = 0.012`), and hand dropout (`p = 0.15`). **Clips are never horizontally mirrored** because handedness changes meaning in ISL.

---

## Model & Training

### Dataset Comparison

| Dataset | Scale | Licence / Access | Role in Relay AI |
|---|---|---|---|
| **INCLUDE** *(IIT Madras & AI4Bharat)* | 4,287 videos · 262 extracted lexical labels (published INCLUDE-263; CTC head has 263 outputs incl. 1 blank) | CC BY 4.0 ([Zenodo 4010759](https://zenodo.org/records/4010759)) | **Primary training corpus.** Isolated-sign classification only (no sentence translations). |
| **Teach Relay** | Consented user clips (≤ 12 s each) | Private per account | **Adaptation layer.** Weighted **3×** stronger during demo fine-tuning. |
| **CISLR** | 4,765 words (~1.5 clips/sign) | Research dataset | Excluded — too few examples per class for closed-set training. |
| **iSign** *(IIT Kanpur)* | 118,000+ sentence videos | Gated research-only | Excluded from standard runs — published baselines score ≤ 1.5 BLEU-4 on cluster GPUs. |

### Neural Architecture & Presets (`ml/src/islml/model.py`)

<p align="center">
  <img src="frontend/public/diagrams/02-model-architecture.png" alt="Relay AI SignModel Architecture" width="920" />
</p>

| Preset | Input Modality | Dimensions | Decoder / Fusion | Parameters | Target Tier |
|---|---|---|---|---|---|
| `tiny` | Video + Keypoints | `64 / 4h / 2L` | 1 / 1 | `1.25M` | Unit tests & CI smoke checks |
| **`lite`** *(active)* | **Landmarks only** | **`256 / 4h / 6L`** | **0 / 0** | **`10.4M`** | **Standard real-time inference & single-GPU training** |
| `base` | Video + Keypoints | `384 / 6h / 8L` | 4 / 2 | `65.8M` | Multi-GPU continuous sentence research |
| `large` | Video + Keypoints | `768 / 12h / 14L` | 6 / 3 | `346M` | Cluster-scale research |

### Four-Stage Resumable Training Pipeline

<p align="center">
  <img src="frontend/public/diagrams/04-training-pipeline.png" alt="Relay AI Four-Stage Training Pipeline" width="920" />
</p>

1. **Data & Landmark Extraction** — Downloads INCLUDE archives one at a time (HTTP Range resume + MD5 check), extracts `isl-mc-v1` `.npz` landmark caches (`< 1 GB` total), keeps reference videos only for the 30 demo signs, and deletes each raw archive immediately after processing.
2. **Full 262-Sign `lite` Training (clean FP32 recipe)** — FP32 `AdamW` (`lr = 3e-4`, `wd = 0.01`, `bs = 32`, cosine decay, `CE + 0.05 * CTC`, `label_smoothing = 0.05`, augmentation enabled; `100` epochs full, `80` epochs demo). *(Obsolete: the earlier overnight FP16 AMP + pretrain warm-up + `lr = 6e-4` recipe collapsed and is no longer used.)*
3. **Evaluation & Packaging (`models/full/`)** — Evaluates `best.pt` on official `val`/`test` splits, calibrates the abstention threshold on `val` only (false acceptance ≤ `0.05`), and exports `model.safetensors` with a SHA-256 `manifest.json`.
4. **Demo Fine-Tuning (`models/current/`)** — Transfers encoder weights to the 30-sign vocabulary in `config/demo_signs.txt`, weights Teach Relay clips **3×**, trains with early stopping (patience 20), and writes `models/training_summary.json`.

### Reference Benchmarks

| Source | Task | Result | Attribution |
|---|---|---|---|
| **INCLUDE-50** | Isolated sign (50 signs) | `94.5%` top-1 | Published external baseline (IIT Madras / AI4Bharat, pretrained video networks) |
| **INCLUDE-263** | Isolated sign (263 signs) | `85.6%` top-1 | Published external baseline (official non-signer-disjoint split) |
| **iSign** | Open continuous translation | `≤ 1.5` BLEU-4 | Published external baseline (IIT Kanpur, multi-GPU cluster) |
| **Relay `lite` (local)** | Isolated sign (`full` & `demo`) | *Pending training* | Populated automatically in `/model/` and `/docs/#benchmarks` from `manifest.json` |

---

## Repository Structure

```text
Relay-AI/
├── frontend/          Next.js 16 static web app (App Router, out/)
├── backend/           FastAPI server, WebSocket v1, segmenter, composer (islserver)
├── ml/                Features, Conformer model, data loaders, training & packaging (islml)
├── config/            Demo sign list (demo_signs.txt) & phrase book (sentences.json)
├── contracts/         Shared wire protocol definition & cross-language test fixtures
├── deploy/            Production multi-stage Dockerfile
├── docs/              Architecture specs, training guide & Supabase setup
├── scripts/           Environment & perception model setup utilities
├── render.yaml        Render Blueprint configuration
├── START.bat          One-click Windows launcher
└── TRAIN.bat          One-click resumable training launcher
```

---

## Quick Start

### 1. Run Locally (Windows)

```bat
START.bat
```

Installs dependencies via `uv`, downloads the MediaPipe Holistic landmarker, and opens `http://localhost:8000`.

### 2. Run Locally (macOS / Linux)

```bash
uv venv --python 3.12
uv pip install -c requirements.lock -e .
.venv/bin/python scripts/setup.py
.venv/bin/python -m islserver --open
```

### 3. Train the Sign Model

```bat
:: Full resumable run (262 lexical labels + 30-sign demo model)
TRAIN.bat

:: Fast pilot check on a smaller subset
TRAIN.bat --categories Greetings Pronouns --variant include50 --epochs 60

:: Lower GPU memory usage if needed
TRAIN.bat --batch-size 8

:: Retrain after adding Teach Relay clips (skips downloading)
TRAIN.bat --skip-download

:: Export cached landmarks for Kaggle / Colab training
TRAIN.bat --features-only
```

---

## Configuration

Copy `.env.example` to `.env` (never commit `.env` or secret keys):

| Variable | Scope | Purpose |
|---|---|---|
| `SUPABASE_URL` | Backend | Supabase project URL for authentication |
| `SUPABASE_PUBLISHABLE_KEY` | Backend | Public publishable key (never use `service_role` keys) |
| `ISL_MODEL_DIR` | Backend | `models/current` (30 demo signs, default) or `models/full` (262 lexical labels) |
| `ISL_ENABLE_RECORDING` | Backend | `1` to enable Teach Relay recording endpoints |
| `ISL_ALLOWED_ORIGINS` | Backend | Allowed frontend origins (e.g. your Vercel URL) |
| `NEXT_PUBLIC_ISL_SERVER` | Frontend | Backend HTTPS base URL when hosted separately |
| `NEXT_PUBLIC_SITE_URL` | Frontend | Production origin used for canonical `/sitemap.xml` URLs |

---

## Verification

```bash
# Backend & ML tests + lint
uv pip install -e ".[dev]"
pytest
ruff check ml backend scripts tests

# Frontend typecheck, unit tests & production build
cd frontend
npm ci
npx tsc --noEmit
npm test
npm run build
```

---

## Deployment

- **Frontend (Live on Vercel):** Deployed at **[relay-ai-sandy.vercel.app](https://relay-ai-sandy.vercel.app)** as a static Next.js export (`frontend/` root directory, `output: "export"`). Set `NEXT_PUBLIC_ISL_SERVER` once the backend is deployed and `NEXT_PUBLIC_SITE_URL` for canonical sitemap URLs.
- **Backend (Render / Docker):** Deploy via [render.yaml](render.yaml) and [deploy/Dockerfile](deploy/Dockerfile). Requires a container plan with sufficient RAM for PyTorch and MediaPipe Holistic (`standard` tier or equivalent; 512 MB free instances are insufficient).
- **Auth Redirect URLs:** Add your deployed frontend URL (`https://<domain>/**`) to **Supabase → Authentication → URL Configuration** and your Google OAuth **Authorized JavaScript origins**.

---

## Security & Privacy

- All loaded models pass **SHA-256 checksum** and **feature schema (`isl-mc-v1`)** verification prior to inference.
- Sign-clip streaming enforces strict path-traversal protection and JWT ownership checks on private recordings.
- No secrets, datasets, local recordings, or model weights are tracked in version control (`.gitignore` excludes `.env`, `.venv/`, `data/`, and `models/`).
- Protected workspace routes require an active Supabase session; signed-out visitors are redirected to `/login/`.

---

## Acknowledgements & Licences

- **Landmark Tracking:** [Google MediaPipe Holistic](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- **Dataset:** [INCLUDE — Indian Lexicon Sign Language Dataset](https://zenodo.org/records/4010759) (IIT Madras & AI4Bharat, CC BY 4.0)
- **External Translation Reference:** iSign (IIT Kanpur, CC BY-NC-SA 4.0 — not bundled)
