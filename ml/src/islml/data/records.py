"""Manifest records (JSONL), rights register and leakage-safe splits."""
from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REGISTER = ROOT / "ml/manifests/rights-register.csv"
SPLITS = ("train", "val", "test")


@dataclass
class Record:
    id: str
    video: str
    dataset: str
    lane: str
    source_id: str
    split: str = ""
    signer_id: str | None = None
    label: str | None = None        # isolated sign
    gloss: list[str] | None = None  # continuous gloss sequence, only if annotated
    text: str | None = None         # English translation
    owner: str | None = None        # account that recorded it, when accounts are on


def require_rights(dataset: str, lane: str, register: Path = REGISTER) -> None:
    with register.open(encoding="utf-8") as fh:
        rows = {r["dataset"]: r for r in csv.DictReader(fh)}
    row = rows.get(dataset)
    if not row or row["status"] != "approved":
        raise PermissionError(f"{dataset!r} has no approved row in {register}")
    if lane == "commercial" and row["lane"] != "commercial" and not row["commercial_use"].startswith("yes"):
        raise PermissionError(f"{dataset!r} is not permitted in the commercial lane")


def hash_split(group: str, val: float = 0.1, test: float = 0.1) -> str:
    x = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if x < test else "val" if x < test + val else "train"


def assign_splits(records: list[Record]) -> None:
    """Group by signer when known, else by source video, so a group never crosses splits."""
    for r in records:
        r.split = hash_split(r.signer_id or r.source_id)


def split_report(records: list[Record]) -> dict[str, object]:
    def overlap(attr: str) -> int:
        seen = {s: {getattr(r, attr) for r in records if r.split == s and getattr(r, attr)} for s in SPLITS}
        return len((seen["train"] & seen["val"]) | (seen["train"] & seen["test"]))

    signers_known = bool(records) and all(r.signer_id for r in records)
    return {
        "counts": {s: sum(r.split == s for r in records) for s in SPLITS},
        "source_overlap": overlap("source_id"),
        "signer_overlap": overlap("signer_id") if signers_known else None,
        "signer_independent": signers_known and overlap("signer_id") == 0,
    }


def write(path: Path, records: Iterable[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(r), ensure_ascii=False) + "\n" for r in records), "utf-8")


def read(path: Path) -> list[Record]:
    records = [Record(**json.loads(line)) for line in path.read_text("utf-8").splitlines() if line.strip()]
    for r in records:
        if r.dataset == "own-recordings" and not r.label and r.gloss and len(r.gloss) == 1:
            r.label = r.gloss[0]  # a single recorded sign is an isolated-sign example
        video = Path(r.video.replace("\\", "/"))
        if not video.is_absolute():
            r.video = str((path.parent / video).resolve())
    return records
