"""Download and index datasets. Run through `python -m islml`."""
from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

from .records import ROOT, Record, assign_splits, require_rights, write

ZENODO_API = "https://zenodo.org/api/records/4010759"
LIMIT_BYTES = 5 * 10**9


def clean_label(folder: str) -> str:
    """'48. Hello' -> 'hello'"""
    return re.sub(r"^\d+\.\s*", "", folder).strip().lower()


def _official_split(variant: str) -> dict[str, str]:
    table: dict[str, str] = {}
    for split in ("train", "val", "test"):
        for line in (ROOT / f"ml/splits/include/{variant}_{split}.txt").read_text("utf-8").splitlines():
            if line.strip():
                table[line.strip().lower()] = split
    return table


def index_include(root: Path, variant: str = "include50", lane: str = "research") -> list[Record]:
    """root contains Category/NN. Sign/MVI_xxxx.MOV. Only clips listed in the official split are used."""
    require_rights("include", lane)
    splits = _official_split(variant)
    records = []
    for video in sorted(root.rglob("*")):
        if video.suffix.lower() not in (".mov", ".mp4"):
            continue
        parts = video.relative_to(root).parts
        if len(parts) < 3:
            continue
        key = "/".join(parts).lower()
        split = splits.get(key) or splits.get(f"{parts[0]}/{parts[1]}/{parts[-1]}".lower())
        if split:
            records.append(Record(id=f"include-{parts[0]}-{video.stem}", video=str(video.resolve()),
                                  dataset="include", lane=lane, source_id=key, split=split,
                                  label=clean_label(parts[1])))
    return records


def _download(url: str, dest: Path, md5: str) -> None:
    def digest() -> str:
        h = hashlib.md5()  # noqa: S324 - integrity value published by Zenodo
        with dest.open("rb") as fh:
            while chunk := fh.read(1 << 22):
                h.update(chunk)
        return h.hexdigest()

    if dest.is_file() and digest() == md5:
        return
    print(f"downloading {dest.name}")
    with urllib.request.urlopen(url, timeout=120) as src, dest.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(src, out, 1 << 22)
    if digest() != md5:
        dest.unlink()
        raise OSError(f"checksum mismatch for {dest.name}")


def fetch_include(out: Path, categories: list[str], variant: str, assume_yes: bool) -> Path:
    """Download the chosen category zips from Zenodo, verify, extract and write manifest.jsonl."""
    require_rights("include", "research")
    with urllib.request.urlopen(ZENODO_API, timeout=60) as resp:  # noqa: S310
        files = json.load(resp)["files"]
    wanted = {c.lower() for c in categories}
    chosen = [f for f in files if f["key"].lower().endswith(".zip")
              and ("all" in wanted or f["key"].split("_")[0].lower() in wanted)]
    if not chosen:
        raise SystemExit(f"no archives match {categories}. Available: {sorted({f['key'] for f in files})}")
    total = sum(f["size"] for f in chosen)
    print(f"{len(chosen)} archives, {total / 1e9:.1f} GB (needs about {2 * total / 1e9:.0f} GB free)")
    if total > LIMIT_BYTES and not assume_yes:
        raise SystemExit("more than 5 GB: re-run with --yes to confirm")
    (out / "zips").mkdir(parents=True, exist_ok=True)
    videos = out / "videos"
    for f in chosen:
        dest = out / "zips" / f["key"]
        _download(f["links"]["self"], dest, f["checksum"].split(":")[1])
        with zipfile.ZipFile(dest) as z:
            z.extractall(videos)  # zipfile sanitises absolute and parent paths
    records = index_include(videos, variant)
    write(out / "manifest.jsonl", records)
    print(f"{len(records)} clips -> {out / 'manifest.jsonl'}")
    return out / "manifest.jsonl"


class SplitFile(io.RawIOBase):
    """Read `part_aa`, `part_ab`, ... as one seekable file, avoiding a second copy on disk."""

    def __init__(self, parts: list[Path]) -> None:
        self.parts = parts
        self.sizes = [p.stat().st_size for p in parts]
        self.pos = 0
        self.handles = [p.open("rb") for p in parts]

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + (0, self.pos, sum(self.sizes))[whence]
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, buf) -> int:  # type: ignore[no-untyped-def]
        start = 0
        for handle, size in zip(self.handles, self.sizes, strict=True):
            if self.pos < start + size:
                handle.seek(self.pos - start)
                data = handle.read(min(len(buf), start + size - self.pos))
                buf[: len(data)] = data
                self.pos += len(data)
                return len(data)
            start += size
        return 0

    def close(self) -> None:
        for handle in self.handles:
            handle.close()
        super().close()


def index_isign(csv_path: Path, parts: list[Path], out: Path, limit: int) -> list[Record]:
    """Extract up to `limit` sentence videos (0 = all) that appear in the translation CSV."""
    import csv

    require_rights("isign", "research")
    with csv_path.open(encoding="utf-8-sig") as fh:
        texts = {r["uid"]: r["text"].strip() for r in csv.DictReader(fh) if r.get("text", "").strip()}
    records: list[Record] = []
    videos = out / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BufferedReader(SplitFile(parts))) as z:
        for info in z.infolist():
            uid = Path(info.filename).stem
            if info.is_dir() or uid not in texts:
                continue
            dest = videos / Path(info.filename).name
            if not dest.exists():
                with z.open(info) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            records.append(Record(id=f"isign-{uid}", video=str(dest.resolve()), dataset="isign",
                                  lane="research", source_id=uid.rsplit("-", 1)[0], text=texts[uid]))
            if limit and len(records) >= limit:
                break
    assign_splits(records)
    return records


def fetch_isign(out: Path, limit: int, token: str | None, assume_yes: bool) -> Path:
    from huggingface_hub import snapshot_download

    require_rights("isign", "research")
    if not assume_yes:
        raise SystemExit("iSign video parts are far larger than 5 GB. Accept the terms at "
                         "https://huggingface.co/datasets/Exploration-Lab/iSign, set HF_TOKEN, re-run with --yes")
    local = Path(snapshot_download("Exploration-Lab/iSign", repo_type="dataset", token=token,
                                   local_dir=out / "hf",
                                   allow_patterns=["iSign_v1.1.csv", "iSign-videos_v1.1_part_*"]))
    records = index_isign(local / "iSign_v1.1.csv", sorted(local.glob("iSign-videos_v1.1_part_*")), out, limit)
    write(out / "manifest.jsonl", records)
    print(f"{len(records)} sentence clips -> {out / 'manifest.jsonl'}")
    return out / "manifest.jsonl"
