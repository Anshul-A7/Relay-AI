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
    """Resume a whole-object download only when the server confirms the exact byte offset.

    A 206 response is never appended based on status alone: Content-Range start/end and
    response length must agree. A server that ignores Range and returns 200 restarts the
    partial file from byte zero. The final file is exposed only after size/hash validation.
    """
    if expected_size is not None and expected_size < 0:
        raise ValueError("expected_size must be non-negative")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        sz = dest.stat().st_size
        dig = _sha256_file(dest)
        if (expected_size is None or sz == expected_size) and (expected_sha256 is None or dig == expected_sha256):
            return {"status": "cached_verified", "bytes": sz, "sha256": dig, "path": str(dest)}

    partial = dest.with_suffix(dest.suffix + ".partial")
    existing = partial.stat().st_size if partial.is_file() else 0
    if expected_size is not None and existing > expected_size:
        partial.unlink(missing_ok=True)
        existing = 0

    if expected_size is not None and existing == expected_size:
        actual_sha = _sha256_file(partial)
        if expected_sha256 is not None and actual_sha != expected_sha256:
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for complete partial {dest.name}")
        os.replace(partial, dest)
        return {"status": "resumed_verified", "bytes": existing, "sha256": actual_sha, "path": str(dest)}

    open_fn = opener or urllib.request.urlopen
    retries = 0
    http_status = 0
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        headers = _auth_headers()
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with open_fn(req, timeout=timeout_s) as resp:  # type: ignore[attr-defined]
                http_status = int(resp.status if hasattr(resp, "status") else resp.getcode())
                content_range = resp.headers.get("Content-Range")

                if http_status == 206:
                    if not content_range:
                        raise RuntimeError("Missing Content-Range on HTTP 206 shard response")
                    match = _CONTENT_RANGE_RE.match(content_range.strip())
                    if not match:
                        raise RuntimeError(f"Malformed Content-Range: {content_range!r}")
                    range_start, range_end, total_text = match.groups()
                    range_start, range_end = int(range_start), int(range_end)
                    if range_start != existing or range_end < range_start:
                        raise RuntimeError(
                            f"Resume offset mismatch: local={existing}, server={range_start}-{range_end}"
                        )
                    if total_text != "*":
                        total = int(total_text)
                        if total <= range_end:
                            raise RuntimeError(f"Invalid Content-Range total={total} for end={range_end}")
                        if expected_size is not None and total != expected_size:
                            raise RuntimeError(
                                f"Remote object size changed: expected={expected_size}, Content-Range total={total}"
                            )
                    response_expected = range_end - range_start + 1
                    mode = "ab" if existing > 0 else "wb"
                elif http_status == 200:
                    # Server ignored Range or returned a full object: restart, never append.
                    existing = 0
                    response_expected = expected_size
                    mode = "wb"
                else:
                    raise RuntimeError(f"Unexpected HTTP {http_status} downloading {dest.name}")

                written = 0
                with partial.open(mode) as out:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
                        written += len(chunk)
                    out.flush()
                    os.fsync(out.fileno())

                if http_status == 206 and written != response_expected:
                    raise RuntimeError(
                        f"HTTP 206 body length mismatch for {dest.name}: expected={response_expected}, got={written}"
                    )
                if expected_size is not None and partial.stat().st_size > expected_size:
                    raise RuntimeError(
                        f"Shard exceeds expected size: {partial.stat().st_size} > {expected_size}"
                    )
            break
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code in (401, 403):
                raise PermissionError(f"Access denied (HTTP {exc.code}) for {dest.name}") from None
            if exc.code == 429:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else (2.0 ** attempt)
                sleep_fn(min(wait, 60.0))
            elif 500 <= exc.code < 600 and attempt < max_retries:
                sleep_fn((2.0 ** attempt) * 0.5 + random.uniform(0, 0.25))
            else:
                raise
            retries += 1
            existing = partial.stat().st_size if partial.is_file() else 0
        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            last_error = exc
            if isinstance(exc, RuntimeError) and (
                "Content-Range" in str(exc) or "offset mismatch" in str(exc) or "Remote object size changed" in str(exc)
            ):
                raise
            if attempt >= max_retries:
                break
            sleep_fn((2.0 ** attempt) * 0.5 + random.uniform(0, 0.25))
            existing = partial.stat().st_size if partial.is_file() else 0

    else:
        raise RuntimeError(f"Download failed after {max_retries + 1} attempts: {last_error}")

    if last_error is not None and not partial.exists():
        raise RuntimeError(f"Download failed: {last_error}")
    actual_size = partial.stat().st_size if partial.is_file() else 0
    if expected_size is not None and actual_size != expected_size:
        raise RuntimeError(f"Size mismatch for {dest.name}: expected {expected_size}, got {actual_size}")
    actual_sha = _sha256_file(partial)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual_sha}")
    os.replace(partial, dest)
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
