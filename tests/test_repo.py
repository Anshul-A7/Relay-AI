"""Checks that the scaffold and plan stay consistent."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / ".planr/specs/SPEC-001-isl-interpreter"


def field(text: str, name: str) -> str:
    match = re.search(rf"^{name}: (.*)$", text, re.MULTILINE)
    assert match, name
    return match.group(1)


def tasks() -> dict[str, str]:
    return {field(t, "id"): t for t in (p.read_text("utf-8") for p in SPEC.glob("tasks/*.md"))}


def test_required_files_exist() -> None:
    for name in ("README.md", "AGENTS.md", "DECISIONS.md", "AGENT_PROMPT.md", ".env.example",
                 ".gitignore", "isl_interpreter_agent_build_plan.md"):
        assert (ROOT / name).is_file(), name


def test_env_template_has_no_secret() -> None:
    assert "HF_TOKEN=\n" in (ROOT / ".env.example").read_text("utf-8")


def test_every_acceptance_criterion_has_a_task() -> None:
    all_tasks = tasks().values()
    for story in SPEC.glob("stories/*.md"):
        text = story.read_text("utf-8")
        sid = field(text, "id")
        covered = {r for t in all_tasks if field(t, "storyId") == sid
                   for r in json.loads(field(t, "acceptanceRefs"))}
        assert set(re.findall(r"^  - id: (AC-\d+)$", text, re.MULTILINE)) == covered, sid


def test_task_dependencies_exist_and_are_acyclic() -> None:
    graph = {tid: json.loads(field(t, "dependsOn")) for tid, t in tasks().items()}
    done: set[str] = set()
    while len(done) < len(graph):
        ready = {t for t, deps in graph.items() if t not in done and set(deps) <= done}
        assert ready, f"cycle or unknown dependency: {sorted(set(graph) - done)}"
        done |= ready
