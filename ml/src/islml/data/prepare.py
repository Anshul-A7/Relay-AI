"""Download and index datasets. Run through `python -m islml`."""
from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from .records import ROOT, Record, assign_splits, read, require_rights, write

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
            records.append(Record(id=_video_id(parts[0], parts[1], video.stem), video=str(video.resolve()),
                                  dataset="include", lane=lane, source_id=key, split=split,
                                  label=clean_label(parts[1])))
    return records


def _md5(path: Path) -> str:
    h = hashlib.md5()  # noqa: S324 - integrity value published by Zenodo
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, md5: str, attempts: int = 20) -> None:
    """Resumes a partial file with an HTTP Range request; retries through network drops."""
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, attempts + 1):
        if dest.is_file():
            part = dest
        have = part.stat().st_size if part.is_file() else 0
        if have and _md5(part) == md5:
            part.replace(dest)
            return
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as src:  # noqa: S310
                with part.open("ab" if have and src.status == 206 else "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
        except urllib.error.HTTPError as exc:
            if exc.code == 416:  # server says the range is past the end: the file is corrupt
                part.unlink(missing_ok=True)
        except (OSError, http.client.HTTPException) as exc:
            wait = min(60, 5 * attempt)
            print(f"  connection problem ({exc}); retry {attempt}/{attempts} in {wait}s", flush=True)
            time.sleep(wait)
            continue
        if part.is_file() and _md5(part) == md5:
            part.replace(dest)
            return
        if part.is_file() and part.stat().st_size and attempt % 3 == 0:
            part.unlink()  # repeated mismatch: start this file again
    raise OSError(f"could not download {dest.name}; run the same command again to continue")


def _video_id(category: str, sign: str, stem: str) -> str:
    return f"include-{category}-{clean_label(sign)}-{stem}".replace(" ", "_").lower()


def fetch_include(out: Path, categories: list[str], variant: str, assume_yes: bool, cache: Path,
                  perception: Path, keep: set[str] | None = None, workers: int = 4) -> Path:
    """Archive by archive: download, verify, unpack, extract landmarks, delete. Safe to re-run."""
    from .cache import cache_path, extract

    require_rights("include", "research")
    api = os.environ.get("ISL_ZENODO_API", ZENODO_API)
    for attempt in range(1, 6):
        try:
            with urllib.request.urlopen(api, timeout=60) as resp:  # noqa: S310
                files = json.load(resp)["files"]
            break
        except OSError as exc:
            if attempt == 5:
                raise SystemExit(f"cannot reach Zenodo: {exc}") from exc
            time.sleep(10 * attempt)
    wanted = {c.lower() for c in categories}
    chosen = sorted((f for f in files if f["key"].lower().endswith(".zip")
                     and ("all" in wanted or f["key"].split("_")[0].lower() in wanted)), key=lambda f: f["key"])
    if not chosen:
        raise SystemExit(f"no archives match {categories}. Available: {sorted({f['key'] for f in files})}")
    total = sum(f["size"] for f in chosen)
    print(f"{len(chosen)} archives, {total / 1e9:.1f} GB to download in total, one at a time")
    if total > LIMIT_BYTES and not assume_yes:
        raise SystemExit("more than 5 GB: re-run with --yes to confirm")
    if shutil.disk_usage(out.anchor or ".").free < 3 * max(f["size"] for f in chosen):
        raise SystemExit("not enough free disk for the largest archive")
    out.mkdir(parents=True, exist_ok=True)
    manifest, done_file = out / "manifest.jsonl", out / "done.json"
    done = set(json.loads(done_file.read_text())) if done_file.is_file() else set()
    records = {r.id: r for r in read(manifest)} if manifest.is_file() else {}
    official = _official_split(variant)
    for number, f in enumerate(chosen, 1):
        if f["key"] in done:
            continue
        print(f"[{number}/{len(chosen)}] {f['key']} ({f['size'] / 1e9:.2f} GB)", flush=True)
        archive, scratch = out / f["key"], out / "scratch"
        _download(f["links"]["self"], archive, f["checksum"].split(":")[1])
        shutil.rmtree(scratch, ignore_errors=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(scratch)  # zipfile sanitises absolute and parent paths
        batch: list[Record] = []
        for video in sorted(scratch.rglob("*")):
            parts = video.relative_to(scratch).parts
            if video.suffix.lower() not in (".mov", ".mp4") or len(parts) < 3:
                continue
            key = f"{parts[-3]}/{parts[-2]}/{parts[-1]}".lower()
            split = official.get(key)
            if split:
                batch.append(Record(id=_video_id(parts[-3], parts[-2], video.stem), video=str(video), dataset="include",
                                    lane="research", source_id=key, split=split, label=clean_label(parts[-2])))
        failed = set(extract(batch, cache, perception, 8, 8, save_video=False, workers=workers))
        for r in batch:
            if r.id in failed or not cache_path(cache, r, 8, 8).exists():
                continue
            if keep and r.label in keep:  # keep reference videos so you can learn the demo signs
                target = out / "videos" / r.label.replace("/", "-") / Path(r.video).name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(r.video, target)
                r.video = f"videos/{target.parent.name}/{target.name}"
            else:
                r.video = f"not-kept/{Path(r.video).name}"
            records[r.id] = r
        write(manifest, records.values())
        done.add(f["key"])
        done_file.write_text(json.dumps(sorted(done)))
        shutil.rmtree(scratch, ignore_errors=True)
        archive.unlink()
    print(f"{len(records)} clips ready -> {manifest}")
    return manifest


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
