# ISL Interpreter

Real-time Indian Sign Language to text and speech. Runs locally in the browser; Windows desktop build later.

**State: specification and scaffold only. There is no application code and no trained model yet.**

## Read in this order
1. `isl_interpreter_agent_build_plan.md` (reviewed spec; blocks marked "Review 2026-12-26" override the original text)
2. `DECISIONS.md` (what needs your approval)
3. `AGENTS.md` (how to work here)
4. `.planr/specs/SPEC-001-isl-interpreter/` (stories and tasks)

Starting a coding agent: paste the prompt in `AGENT_PROMPT.md`.

## Release levels
| Level | Capability |
|---|---|
| L1 | One sign at a time, spoken aloud |
| L2 | Several signs, fingerspelling, numbers |
| L3 | Grammatical English for in-domain phrases |
| L4 | Open-domain translation (research only) |

## Requirements
Node 24 LTS (22.12+ works), pnpm 12, Python 3.12, uv, Git. An NVIDIA GPU helps training but is not needed to run the app.

## Setup
```bash
corepack enable            # or: npm i -g pnpm@12
python scripts/check_env.py
pnpm install
uv venv --python 3.12
uv pip install -e ".[dev]"       # add ,train for model work
pytest
```
`.env` holds local settings and is ignored by Git. `.env.example` is the committed template.

For GPU training, install the PyTorch build that matches your driver (see the official PyTorch install selector) before `-e ".[train]"`.

## Layout
```text
apps/web            Next.js static app           (empty until T-001)
apps/desktop        Tauri 2 shell                (T-016)
packages/*          TypeScript modules, one job each
ml/                 data, training, evaluation, export
data/  models/      local only, ignored by Git
docs/               architecture, design, privacy, progress
.planr/specs/       spec, user stories, tasks
tests/  scripts/    repo checks and tools
```

## Data
Do not download or commit any dataset before its row in `ml/manifests/rights-register.csv` is filled. The full INCLUDE archive is about 57 GB; start with the categories INCLUDE-50 needs.

## Privacy
Camera frames stay on the device. No raw video or audio is stored by default. See `docs/privacy.md`.

## Important
This is an assistive aid, not a certified interpreter. Do not rely on it for medical, legal or emergency communication.
