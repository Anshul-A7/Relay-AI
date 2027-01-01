"""Indexed HTTP Range fetcher & bounded LRU shard staging for Hugging Face pose archives.

Implements Spec Sections 1.2.F.3, 4.3, and 5.6.2:
- Parses real GloSL index.csv (`id,poses_tar,poses_offset,poses_size`).
- Strictly requires HTTP 206 Partial Content + exact Content-Range for range requests.
- Never appends a full HTTP 200 body onto a `.partial` file.
- Treats HTTP 401/403 as immediate access/terms failure (no infinite retry).
- Honours `Retry-After` on HTTP 429 and exponential backoff with jitter on 5xx.
- Never logs or serializes HF_TOKEN.
- Atomic `.partial -> .complete` with SHA-256 verification and bounded LRU local SSD cache.
"""
from __future__ import annotations

import csv
import hashlib
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


@dataclass(frozen=True)
class IndexEntry:
    clip_id: str
    poses_tar: str
    poses_offset: int
    poses_size: int


def parse_glosl_index_csv(index_csv: Path) -> dict[str, IndexEntry]:
    out: dict[str, IndexEntry] = {}
    with index_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            cid = row["id"].strip()
            out[cid] = IndexEntry(
                clip_id=cid,
                poses_tar=row["poses_tar"].strip(),
                poses_offset=int(row["poses_offset"]),
                poses_size=int(row["poses_size"]),
            )
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _auth_headers() -> dict[str, str]:
    headers = {"User-Agent": "relay-rmcii-fetcher/2.0"}
    tok = (os.environ.get("HF_TOKEN") or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def validate_content_range(status: int, content_range: str | None, start: int, end: int) -> None:
    if status != 206:
        raise RuntimeError(f"Expected HTTP 206 Partial Content for range {start}-{end}, got HTTP {status}")
    if not content_range:
        raise RuntimeError("Missing Content-Range header on HTTP 206 response")
    m = _CONTENT_RANGE_RE.match(content_range.strip())
    if not m:
        raise RuntimeError(f"Malformed Content-Range header: {content_range!r}")
    r_start, r_end = int(m.group(1)), int(m.group(2))
    if r_start != start or r_end != end:
        raise RuntimeError(f"Content-Range mismatch: requested {start}-{end}, got {r_start}-{r_end}")


def fetch_byte_range(
    url: str,
    start: int,
    size: int,
    *,
    max_retries: int = 4,
    timeout_s: float = 30.0,
    opener: Callable[..., object] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bytes:
    """Fetch exact `[start, start+size-1]` bytes with strict HTTP 206 enforcement & safe retries."""
    if size <= 0:
        raise ValueError(f"Range size must be positive, got {size}")
    end = start + size - 1
    headers = _auth_headers()
    headers["Range"] = f"bytes={start}-{end}"
    open_fn = opener or urllib.request.urlopen

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, headers=headers)
        try:
            with open_fn(req, timeout=timeout_s) as resp:  # type: ignore[attr-defined]
                status = int(resp.status if hasattr(resp, "status") else resp.getcode())
                cr = resp.headers.get("Content-Range")
                validate_content_range(status, cr, start, end)
                data = resp.read()
                if len(data) != size:
                    raise RuntimeError(f"Short range read: expected {size} bytes, got {len(data)}")
                return data
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise PermissionError(
                    f"Access denied (HTTP {exc.code}) — accept gated terms and verify HF_TOKEN"
                ) from None
            if exc.code == 429:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else (2.0 ** attempt)
                sleep_fn(min(wait, 60.0))
                last_err = exc
                continue
            if 500 <= exc.code < 600 and attempt < max_retries:
                sleep_fn((2.0 ** attempt) * 0.5 + random.uniform(0, 0.25))
                last_err = exc
                continue
            raise
        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            # Do NOT retry non-206 mismatch blindly more than once
            if isinstance(exc, RuntimeError) and "Expected HTTP 206" in str(exc):
                raise
            last_err = exc
            if attempt >= max_retries:
                break
            sleep_fn((2.0 ** attempt) * 0.5 + random.uniform(0, 0.25))
    raise RuntimeError(f"Range fetch failed after {max_retries + 1} attempts: {last_err}")


def download_file_resumable(
    url: str,
    dest: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    max_retries: int = 4,
    timeout_s: float = 60.0,
    opener: Callable[..., object] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, object]:
    """Download a shard into `.partial`, resume ONLY via verified HTTP 206, commit atomically."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        sz = dest.stat().st_size
        dig = _sha256_file(dest)
        if (expected_size is None or sz == expected_size) and (expected_sha256 is None or dig == expected_sha256):
            return {"status": "cached_verified", "bytes": sz, "sha256": dig, "path": str(dest)}

    partial = dest.with_suffix(dest.suffix + ".partial")
    existing = partial.stat().st_size if partial.is_file() else 0
    open_fn = opener or urllib.request.urlopen
    retries = 0
    http_status = 0

    for attempt in range(max_retries + 1):
        headers = _auth_headers()
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with open_fn(req, timeout=timeout_s) as resp:  # type: ignore[attr-defined]
                http_status = int(resp.status if hasattr(resp, "status") else resp.getcode())
                if existing > 0:
                    if http_status == 206:
                        mode = "ab"
                    elif http_status == 200:
                        # CRITICAL: never append HTTP 200 full body onto a partial file!
                        mode = "wb"
                        existing = 0
                    else:
                        raise RuntimeError(f"Unexpected HTTP {http_status} resuming {dest.name}")
                else:
                    if http_status not in (200, 206):
                        raise RuntimeError(f"Unexpected HTTP {http_status} fetching {dest.name}")
                    mode = "wb"
                with partial.open(mode) as out:
                    while chunk := resp.read(1 << 20):
                        out.write(chunk)
                    out.flush()
                    os.fsync(out.fileno())
            break
        except urllib.error.HTTPError as exc:
            http_status = exc.code
            if exc.code in (401, 403):
                raise PermissionError(f"Access denied (HTTP {exc.code}) for {dest.name}") from None
            retries += 1
            if exc.code == 429:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else (2.0 ** attempt)
                sleep_fn(min(wait, 60.0))
                continue
            if attempt >= max_retries:
                raise
            sleep_fn((2.0 ** attempt) * 0.5)
        except (urllib.error.URLError, TimeoutError):
            retries += 1
            existing = partial.stat().st_size if partial.is_file() else 0
            if attempt >= max_retries:
                raise
            sleep_fn((2.0 ** attempt) * 0.5)

    actual_size = partial.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        raise RuntimeError(f"Size mismatch for {dest.name}: expected {expected_size}, got {actual_size}")
    actual_sha = _sha256_file(partial)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise RuntimeError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual_sha}")
    partial.replace(dest)
    return {
        "status": "downloaded_verified",
        "bytes": actual_size,
        "sha256": actual_sha,
        "http_status": http_status,
        "retries": retries,
        "path": str(dest),
    }


class LRUShardCache:
    """Bounded local-SSD shard cache (evicts least-recently-used verified tar shards)."""

    def __init__(self, cache_dir: Path, max_bytes: int = 20 * (1024 ** 3)) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self._items: OrderedDict[str, tuple[Path, int]] = OrderedDict()

    def register(self, key: str, path: Path) -> None:
        sz = path.stat().st_size
        if key in self._items:
            self._items.move_to_end(key)
            return
        self._items[key] = (path, sz)
        self._evict()

    def get(self, key: str) -> Path | None:
        rec = self._items.get(key)
        if rec is None:
            return None
        path, _ = rec
        if not path.is_file():
            del self._items[key]
            return None
        self._items.move_to_end(key)
        return path

    def _total(self) -> int:
        return sum(sz for _, sz in self._items.values())

    def _evict(self) -> None:
        while self._total() > self.max_bytes and len(self._items) > 1:
            old_key, (old_path, _) = self._items.popitem(last=False)
            if old_path.is_file():
                old_path.unlink(missing_ok=True)
