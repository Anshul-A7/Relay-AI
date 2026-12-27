"""Repository consistency checks."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_required_files_exist() -> None:
    for name in ("README.md", "START.bat", "TRAIN.bat", "DECISIONS.md", ".env.example", "docs/progress.md",
                 "isl_interpreter_agent_build_plan.md", "frontend/package.json"):
        assert (ROOT / name).is_file(), name


def test_env_template_has_no_secret() -> None:
    text = (ROOT / ".env.example").read_text("utf-8")
    assert "HF_TOKEN=\n" in text and "ISL_ACCESS_TOKEN=\n" in text


def test_bat_files_use_crlf() -> None:
    for bat in ROOT.glob("*.bat"):
        data = bat.read_bytes()
        assert data.count(b"\n") == data.count(b"\r\n"), bat.name


def test_register_rows_and_schema() -> None:
    with (ROOT / "ml/manifests/rights-register.csv").open() as fh:
        assert {r["dataset"] for r in csv.DictReader(fh)} >= {"include", "isign", "own-recordings"}
    json.loads((ROOT / "models/manifest.schema.json").read_text())


def test_frontend_never_loads_model_weights() -> None:
    for path in (ROOT / "frontend/src").rglob("*.ts*"):
        source = path.read_text("utf-8")
        assert "onnxruntime" not in source and ".safetensors" not in source, path
