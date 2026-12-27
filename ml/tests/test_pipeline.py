"""Code-path test on SYNTHETIC coloured-noise clips. It proves the plumbing, not sign recognition."""
import cv2
import numpy as np

from islml import features as F
from islml.data import records as R
from islml.data.cache import extract, read_video
from islml.package import package
from islml.runtime import Interpreter
from islml.train import train


class FakePerception:
    def __init__(self, _path) -> None:
        self.n = 0

    def detect(self, _rgb, _ms) -> F.Landmarks:
        self.n += 1
        pts = np.ones((21, 4), np.float32) * 0.4
        pts[:, :2] += np.random.default_rng(self.n).random((21, 2)) * 0.1
        return F.Landmarks(left_hand=pts)

    def close(self) -> None:
        pass


def test_extract_train_resume_package_and_load(tmp_path) -> None:
    records = []
    for i in range(6):
        path = tmp_path / f"v{i}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (96, 72))
        for n in range(16):
            writer.write(np.full((72, 96, 3), (i * 40 + n) % 255, np.uint8))
        writer.release()
        records.append(R.Record(f"syn{i}", str(path), "own-recordings", "research", source_id=str(i),
                                split=["train", "train", "train", "train", "val", "test"][i],
                                label="one" if i % 2 else "two", text="synthetic one" if i % 2 else "synthetic two"))
    manifest = tmp_path / "manifest.jsonl"
    R.write(manifest, records)
    assert len(read_video(records[0].video)[0]) == 16
    assert extract(records, tmp_path / "cache", tmp_path, 64, 48, make=FakePerception) == []
    args = dict(config="tiny", batch_size=2, accumulate=1, workers=0, device="cpu", vocab_size=300, stitch=0.5)
    train([manifest], tmp_path / "cache", tmp_path / "run", epochs=1, pretrain_epochs=1, **args)
    best = train([manifest], tmp_path / "cache", tmp_path / "run", epochs=2, pretrain_epochs=1, **args)
    meta = package(best, [manifest], tmp_path / "cache", tmp_path / "model", "synthetic-test", "0")
    assert meta["capabilities"] == ["gloss", "translation"]
    assert meta["evaluation"]["signer_independent"] is False

    interpreter = Interpreter(tmp_path / "model", "cpu")
    frames = [F.build_features(np.zeros((72, 96, 3), np.uint8), F.Landmarks(), 64, 48) for _ in range(12)]
    result = interpreter.interpret(F.stack(frames))
    assert result.kind in ("translation", "none") and 0 <= result.confidence <= 1

    weights = tmp_path / "model/model.safetensors"
    weights.write_bytes(weights.read_bytes() + b"x")
    try:
        Interpreter(tmp_path / "model", "cpu")
        raise AssertionError("tampered weights were accepted")
    except ValueError as exc:
        assert "hash" in str(exc)
