"""Torch dataset: cached features, meaning-preserving augmentation, batching."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..features import MAX_FRAMES
from ..model import BOS, EOS, PAD
from ..text import TextTokenizer
from .cache import cache_path
from .records import Record

VIDEO_KEYS = ("body", "left_hand", "right_hand", "face")


def augment(sample: dict[str, np.ndarray], rng: random.Random) -> dict[str, np.ndarray]:
    """Speed, brightness/contrast and stream dropout only. Never flip or rotate: handedness is meaning."""
    n = len(sample["mask"])
    m = max(4, min(MAX_FRAMES, round(n / rng.uniform(0.85, 1.15))))
    idx = np.linspace(0, n - 1, m).round().astype(int)
    out = {k: v[idx] for k, v in sample.items()}
    gain, bias = rng.uniform(0.8, 1.2), rng.uniform(-20, 20)
    for k in VIDEO_KEYS:
        out[k] = np.clip(out[k].astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    if rng.random() < 0.1:  # simulate a lost cue
        stream = rng.randrange(1, 5)
        out["mask"] = out["mask"].copy()
        out["mask"][:, stream] = False
    return out


class SignDataset(Dataset):
    def __init__(self, records: list[Record], cache: Path, body: int, part: int, glosses: list[str],
                 tokenizer: TextTokenizer | None, train: bool, stitch: float = 0.0) -> None:
        self.cache, self.body, self.part, self.train = cache, body, part, train
        self.gloss_id = {g: i for i, g in enumerate(glosses)}
        self.tokenizer, self.stitch = tokenizer, stitch
        self.records = [r for r in records if cache_path(cache, r, body, part).exists()]
        self.isolated = [r for r in self.records if r.label]

    def __len__(self) -> int:
        return len(self.records)

    def _load(self, record: Record, rng: random.Random) -> dict[str, np.ndarray]:
        with np.load(cache_path(self.cache, record, self.body, self.part)) as z:
            data = {k: z[k] for k in z.files}
        return augment(data, rng) if self.train else data

    def __getitem__(self, i: int) -> dict[str, object]:
        record = self.records[i]
        # torch's RNG is seeded per worker and per epoch, so augmentation changes every time
        rng = random.Random(int(torch.randint(2**31, (1,))))
        data = self._load(record, rng)
        signs = [record.label] if record.label else (record.gloss or [])
        cls = self.gloss_id.get(record.label or "", -1)
        # Synthetic "stitched" sequences from isolated clips: auxiliary CTC practice only, train split only.
        if self.train and record.label and rng.random() < self.stitch:
            for other in rng.sample(self.isolated, k=min(rng.randint(1, 3), len(self.isolated))):
                extra = self._load(other, rng)
                if len(data["mask"]) + len(extra["mask"]) > MAX_FRAMES:
                    break
                data = {k: np.concatenate([data[k], extra[k]]) for k in data}
                signs.append(other.label)  # type: ignore[arg-type]
                cls = -1
        text = None
        if self.tokenizer and record.text:
            text = [BOS, *self.tokenizer.encode(record.text), EOS]
        return {**data, "ctc": [self.gloss_id[s] + 1 for s in signs if s in self.gloss_id], "cls": cls,
                "text": text, "record_id": record.id}


def collate(items: list[dict], max_text: int = 64) -> dict[str, object]:
    lengths = torch.tensor([len(x["mask"]) for x in items])
    t = int(lengths.max())
    batch: dict[str, object] = {"lengths": lengths}
    for k in (*VIDEO_KEYS, "keypoints", "mask"):
        first = items[0][k]
        out = torch.zeros((len(items), t, *first.shape[1:]), dtype=torch.from_numpy(first[:1]).dtype)
        for i, x in enumerate(items):
            out[i, : len(x[k])] = torch.from_numpy(x[k])
        batch[k] = out
    batch["cls"] = torch.tensor([x["cls"] for x in items])
    batch["ctc"] = [x["ctc"] for x in items]
    texts = [x["text"][:max_text] if x["text"] else [] for x in items]
    width = max((len(s) for s in texts), default=0)
    batch["text"] = (torch.tensor([s + [PAD] * (width - len(s)) for s in texts]) if width else None)
    batch["record_id"] = [x["record_id"] for x in items]
    return batch
