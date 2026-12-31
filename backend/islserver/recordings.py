"""Consented recording tool: stores clips plus a training manifest under data/recordings."""
from __future__ import annotations

import time
import uuid
from pathlib import Path

from islml.data import records as R


class RecordingStore:
    def __init__(self, data_root: Path) -> None:
        self.dir = data_root / "recordings"
        self.manifest = self.dir / "manifest.jsonl"

    def _raw(self) -> list[R.Record]:
        if not self.manifest.is_file():
            return []
        records = R.read(self.manifest)
        for r in records:
            r.video = Path(r.video).name
        return records

    def list(self, owner: str | None = None) -> list[dict[str, object]]:
        return [{"id": r.id, "text": r.text, "signer": r.signer_id, "gloss": r.gloss}
                for r in self._raw() if owner is None or r.owner == owner]

    def add(self, video: bytes, text: str, signer: str, gloss: list[str], owner: str | None = None) -> str:
        if not video.startswith(b"\x1aE\xdf\xa3") and video[4:8] != b"ftyp":
            raise ValueError("not a WebM or MP4 video")
        self.dir.mkdir(parents=True, exist_ok=True)
        rid = uuid.uuid4().hex[:12]
        name = f"{rid}.webm" if video[:1] == b"\x1a" else f"{rid}.mp4"
        (self.dir / name).write_bytes(video)
        record = R.Record(id=rid, video=name, dataset="own-recordings", lane="research",
                          source_id=f"{signer}-{time.strftime('%Y%m%d')}", signer_id=signer,
                          text=text or None, gloss=gloss or None, owner=owner)
        # Own clips teach the model your signing: mostly training, a few held out for validation.
        record.split = "val" if R.hash_split(rid, val=0.15, test=0.0) == "val" else "train"
        records = [*self._raw(), record]
        R.write(self.manifest, records)
        return rid

    def delete(self, rid: str, owner: str | None = None) -> bool:
        records = self._raw()
        match = next((r for r in records if r.id == rid and (owner is None or r.owner == owner)), None)
        if not match:
            return False
        (self.dir / Path(match.video).name).unlink(missing_ok=True)
        R.write(self.manifest, [r for r in records if r.id != rid])
        return True
