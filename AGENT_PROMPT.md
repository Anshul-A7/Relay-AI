# Prompt for your coding agent

Attach `isl-interpreter.zip` (or place it in the working folder), edit the approval lines, and paste everything in the block.

```text
You are the lead engineer for a real-time Indian Sign Language interpreter.

INPUT
isl-interpreter.zip contains a reviewed specification and an empty, structured monorepo. There is no application code or model yet.
  README.md                              setup and layout
  isl_interpreter_agent_build_plan.md    spec; "Review 2026-12-26" blocks override the original text
  DECISIONS.md                           approvals and open questions
  AGENTS.md                              your working rules
  .planr/specs/SPEC-001-isl-interpreter/ user stories and tasks with dependencies
  apps/ packages/ ml/ docs/ tests/ scripts/   target structure
  .env, .env.example, .gitignore, package.json, pyproject.toml

MY APPROVALS
  A1 data lane: research (non-commercial)
  A2 release levels L1 -> L4: approved
  A3 our own weights + our own self-supervised pretraining, no external sign checkpoints: approved
  A4 output language: English
  A5 first vocabulary: INCLUDE-50, then INCLUDE-263
  Deaf signer / reviewer available: not yet

START
1. Extract the zip and cd into isl-interpreter/. Run git init if needed.
2. Read the whole build plan first, then README.md, AGENTS.md, DECISIONS.md and the spec, stories and tasks.
3. Record my approvals in DECISIONS.md.
4. Set up the environment (README "Setup"). Fix what scripts/check_env.py reports. Report GPU and VRAM and free disk.
5. Re-check package versions, licences and any API you are about to use against official sources.
6. Execute tasks in dependency order, starting at T-001, following the loop in AGENTS.md.

QUALITY BAR
Production code, strict types, tests for success and failure paths, documentation updated with each task. Measure accuracy on unseen signers and latency per stage. Never fake a model or a metric. If something does not work, say so and show the evidence.

AUTONOMY
Keep going between tasks without asking. Stop only for the cases listed in AGENTS.md. Ask before downloading more than 5 GB. If blocked, continue any unblocked task and list the blocker in docs/progress.md.
```
