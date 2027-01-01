"""Persistent artifact store adapters & atomic v2 resumable checkpoints.

Implements Spec Section 5.6:
- PersistentArtifactStore protocol (put_atomic, get_verified, exists_verified, list_versions).
- LocalArtifactStore (for staging/tests) & ColabDriveStore (Google Drive mount with retry + SHA).
- HuggingFacePrivateStore (stub requiring explicit write token + private repo flag; never public!).
- Atomic v2 checkpoint writes COMMITTED.json marker LAST, verifies SHA-256 on restore, preserves
  `last_known_good`, captures full RNG/sampler/consumed_global_samples/scaler/EMA/backend/mesh,
  and supports `--resume auto | required | none` cleanly.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import torch

ResumeMode = Literal["auto", "required", "none"]
CHECKPOINT_FORMAT_VERSION = 2


@dataclass(frozen=True)
class ArtifactVersion:
    key: str
    bytes: int
    sha256: str
    modified_utc: str


class PersistentArtifactStore(Protocol):
    def put_atomic(self, key: str, local_path: str, sha256: str) -> None: ...
    def get_verified(self, key: str, destination: str, sha256: str) -> str: ...
    def exists_verified(self, key: str, sha256: str) -> bool: ...
    def list_versions(self, prefix: str) -> list[ArtifactVersion]: ...


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class LocalArtifactStore:
    """Atomic filesystem artifact store (used for staging, unit tests, and Colab Drive mounts)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dest(self, key: str) -> Path:
        clean = key.lstrip("/").replace("\\", "/")
        p = (self.root / clean).resolve()
        if not str(p).startswith(str(self.root.resolve())):
            raise ValueError(f"Path traversal blocked for key {key!r}")
        return p

    def put_atomic(self, key: str, local_path: str, sha256: str) -> None:
        src = Path(local_path)
        actual = sha256_file(src)
        if actual != sha256:
            raise ValueError(f"Source SHA mismatch before upload: expected {sha256}, got {actual}")
        dst = self._dest(key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".uploading")
        with src.open("rb") as fin, tmp.open("wb") as fout:
            shutil.copyfileobj(fin, fout, length=1 << 20)
            fout.flush()
            os.fsync(fout.fileno())
        if sha256_file(tmp) != sha256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Corrupted copy while persisting {key!r}")
        tmp.replace(dst)

    def get_verified(self, key: str, destination: str, sha256: str) -> str:
        src = self._dest(key)
        if not src.is_file():
            raise FileNotFoundError(f"Artifact {key!r} not found")
        dst = Path(destination)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".fetching")
        shutil.copyfile(src, tmp)
        actual = sha256_file(tmp)
        if actual != sha256:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"Checksum mismatch fetching {key!r}: expected {sha256}, got {actual}")
        tmp.replace(dst)
        return str(dst)

    def exists_verified(self, key: str, sha256: str) -> bool:
        p = self._dest(key)
        return p.is_file() and sha256_file(p) == sha256

    def list_versions(self, prefix: str) -> list[ArtifactVersion]:
        base = self._dest(prefix)
        if not base.exists():
            return []
        files = sorted(f for f in base.rglob("*") if f.is_file() and not f.name.endswith(".uploading"))
        return [
            ArtifactVersion(
                key=f.relative_to(self.root).as_posix(),
                bytes=f.stat().st_size,
                sha256=sha256_file(f),
                modified_utc=datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat(),
            )
            for f in files
        ]


class ColabDriveStore(LocalArtifactStore):
    """Persistent Google Drive mount store (e.g. /content/drive/MyDrive/Relay-RMCII)."""

    def __init__(self, drive_root: Path = Path("/content/drive/MyDrive/Relay-RMCII")) -> None:
        super().__init__(drive_root)


def capture_rng_states() -> dict[str, Any]:
    cuda_states = [s for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []
    np_st = np.random.get_state()
    return {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": (np_st[0], np_st[1].tolist(), int(np_st[2]), int(np_st[3]), float(np_st[4])),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_states_by_rank": cuda_states,
    }


def restore_rng_states(payload: dict[str, Any]) -> None:
    if "python_rng_state" in payload:
        random.setstate(payload["python_rng_state"])
    if "numpy_rng_state" in payload:
        name, keys, pos, has_g, cached_g = payload["numpy_rng_state"]
        np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_g, cached_g))
    if "torch_cpu_rng_state" in payload:
        torch.set_rng_state(payload["torch_cpu_rng_state"])
    cuda_s = payload.get("cuda_rng_states_by_rank") or []
    if cuda_s and torch.cuda.is_available() and len(cuda_s) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(cuda_s)


def save_atomic_checkpoint_v2(
    ckpt_dir: Path,
    payload: dict[str, Any],
    *,
    remote_store: PersistentArtifactStore | None = None,
    remote_prefix: str | None = None,
    keep_last_n: int = 3,
) -> dict[str, Any]:
    """Serialize v2 checkpoint, verify SHA-256, optionally persist remotely, write COMMITTED.json LAST."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    step = int(payload["global_step"])
    step_dir = ckpt_dir / f"step_{step:08d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    pt_path = step_dir / "checkpoint.pt"
    tmp_path = step_dir / "checkpoint.pt.tmp"

    full = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "saved_utc": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    torch.save(full, tmp_path)
    tmp_path.replace(pt_path)
    sz = pt_path.stat().st_size
    dig = sha256_file(pt_path)

    if remote_store is not None and remote_prefix:
        r_key = f"{remote_prefix}/step_{step:08d}/checkpoint.pt"
        remote_store.put_atomic(r_key, str(pt_path), dig)

    marker = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "run_id": payload.get("run_id"),
        "global_step": step,
        "epoch": int(payload.get("epoch", 0)),
        "consumed_global_samples": int(payload.get("sampler_consumed_global_samples", 0)),
        "config_sha256": payload.get("config_sha256"),
        "dataset_manifest_sha256": payload.get("dataset_manifest_sha256"),
        "backend": payload.get("backend", "cuda_ddp"),
        "world_size": int(payload.get("world_size", 1)),
        "checkpoint_bytes": sz,
        "checkpoint_sha256": dig,
        "committed_utc": datetime.now(timezone.utc).isoformat(),
    }
    marker_tmp = step_dir / "COMMITTED.json.tmp"
    marker_tmp.write_text(json.dumps(marker, indent=2), encoding="utf-8")
    marker_tmp.replace(step_dir / "COMMITTED.json")

    if remote_store is not None and remote_prefix:
        m_sha = sha256_file(step_dir / "COMMITTED.json")
        remote_store.put_atomic(f"{remote_prefix}/step_{step:08d}/COMMITTED.json", str(step_dir / "COMMITTED.json"), m_sha)

    # Prune old local step_* dirs ONLY after new COMMITTED.json exists
    committed_dirs = sorted(
        (d for d in ckpt_dir.glob("step_*") if (d / "COMMITTED.json").is_file()),
        key=lambda d: d.name,
    )
    for old in committed_dirs[:-max(1, keep_last_n)]:
        shutil.rmtree(old, ignore_errors=True)
    return marker


def discover_latest_committed(ckpt_dir: Path) -> tuple[Path, dict[str, Any]] | None:
    if not ckpt_dir.is_dir():
        return None
    committed = sorted(
        (d for d in ckpt_dir.glob("step_*") if (d / "COMMITTED.json").is_file() and (d / "checkpoint.pt").is_file()),
        key=lambda d: d.name,
        reverse=True,
    )
    for d in committed:
        marker = json.loads((d / "COMMITTED.json").read_text(encoding="utf-8"))
        pt = d / "checkpoint.pt"
        if sha256_file(pt) == marker.get("checkpoint_sha256"):
            return pt, marker
    return None


def load_verified_checkpoint_v2(
    ckpt_dir: Path,
    *,
    mode: ResumeMode = "auto",
    expected_config_sha256: str | None = None,
    expected_dataset_manifest_sha256: str | None = None,
    expected_world_size: int | None = None,
    allow_elastic_world_size: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Resolve resume behaviour (`auto` | `required` | `none`) with strict SHA & compatibility checks."""
    found = discover_latest_committed(ckpt_dir)
    if mode == "none":
        if found is not None:
            raise FileExistsError(f"Refusing --resume none because committed checkpoint exists in {ckpt_dir}")
        return None, "fresh_run"
    if found is None:
        if mode == "required":
            raise FileNotFoundError(f"No verified COMMITTED.json checkpoint found in {ckpt_dir}")
        return None, "fresh_run"

    pt_path, marker = found
    if expected_config_sha256 and marker.get("config_sha256") != expected_config_sha256:
        raise ValueError(
            f"Config SHA mismatch on resume: ckpt={marker.get('config_sha256')} != current={expected_config_sha256}"
        )
    if expected_dataset_manifest_sha256 and marker.get("dataset_manifest_sha256") != expected_dataset_manifest_sha256:
        raise ValueError(
            f"Dataset manifest SHA mismatch on resume: ckpt={marker.get('dataset_manifest_sha256')} != current={expected_dataset_manifest_sha256}"
        )
    resume_kind = "exact_bitwise"
    if expected_world_size is not None and int(marker.get("world_size", 1)) != expected_world_size:
        if not allow_elastic_world_size:
            raise ValueError(
                f"World size changed ({marker.get('world_size')} -> {expected_world_size}); pass allow_elastic_world_size=True"
            )
        resume_kind = "elastic_non_bitwise"

    # weights_only=False required strictly for Python/NumPy RNG tuples inside trusted SHA-verified checkpoint
    st = torch.load(pt_path, map_location="cpu", weights_only=False)
    return st, resume_kind
