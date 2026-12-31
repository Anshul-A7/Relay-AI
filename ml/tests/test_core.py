import random

import numpy as np
import pytest
import torch

from islml import features as F
from islml import metrics
from islml.data import records as R
from islml.data.dataset import augment
from islml.data.prepare import SplitFile, clean_label, index_include
from islml.model import PRESETS, SignModel, ctc_greedy, preset


def hand(x: float, y: float) -> np.ndarray:
    pts = np.ones((21, 4), np.float32)
    pts[:, 0] = x + np.linspace(0, 0.05, 21)
    pts[:, 1] = y + np.linspace(0, 0.05, 21)
    return pts


def test_features_mark_missing_cues_instead_of_inventing_them() -> None:
    frame = np.full((480, 640, 3), 200, np.uint8)
    f = F.build_features(frame, F.Landmarks(left_hand=hand(0.4, 0.4)), 64, 48)
    assert f.mask.tolist() == [True, True, False, False, False]
    assert f.left_hand.any() and not f.right_hand.any() and not f.face.any()
    assert f.keypoints.shape == (F.NUM_POINTS, 4)


def test_crop_outside_frame_is_padded() -> None:
    out = F.crop(np.full((10, 10, 3), 255, np.uint8), (-0.5, -0.5, 0.5, 0.5), 20)
    assert out[0, 0].sum() == 0 and out[-1, -1].sum() == 765


def test_resample_is_rate_independent() -> None:
    assert len(F.resample_indices([i * 1000 / 30 for i in range(60)])) == 30
    assert F.resample_indices([]) == []
    assert len(F.resample_indices([i * 100 for i in range(1000)])) == F.MAX_FRAMES


def test_ctc_greedy_collapses_and_handles_silence() -> None:
    logits = torch.full((5, 3), -9.0)
    for t, c in enumerate([1, 1, 0, 1, 2]):
        logits[t, c] = 9
    assert ctc_greedy(logits)[0] == [0, 0, 1]
    silent = torch.tensor([[9.0, 0.0]] * 3)
    assert ctc_greedy(silent) == ([], 0.0)


def test_metrics() -> None:
    assert metrics.error_rate([[1, 2, 3]], [[1, 3]]) == pytest.approx(1 / 3)
    assert metrics.bleu(["a b c d e"], ["a b c d e"]) == pytest.approx(100)
    assert metrics.bleu(["a b c d"], ["x y"]) == 0
    assert metrics.threshold_for_false_acceptance([0.9, 0.2], [True, False]) == 0.9
    assert metrics.threshold_for_false_acceptance([], []) == 1.0


def test_splits_keep_groups_together() -> None:
    records = [R.Record(f"{g}-{i}", "v", "isign", "research", source_id=str(g)) for g in range(200) for i in range(3)]
    R.assign_splits(records)
    report = R.split_report(records)
    assert report["source_overlap"] == 0 and report["signer_independent"] is False


def test_rights_register() -> None:
    R.require_rights("include", "research")
    with pytest.raises(PermissionError):
        R.require_rights("unknown-set", "research")
    with pytest.raises(PermissionError):
        R.require_rights("isign", "commercial")


def test_index_include_uses_official_split(tmp_path) -> None:
    clip = tmp_path / "Greetings/48. Hello/MVI_0089.MOV"
    clip.parent.mkdir(parents=True)
    clip.touch()
    (clip.parent / "MVI_9999999.MOV").touch()
    records = index_include(tmp_path)
    assert [(r.label, r.split in R.SPLITS) for r in records] == [("hello", True)]
    assert clean_label("94. good") == "good"


def test_split_parts_read_as_one_file(tmp_path) -> None:
    (tmp_path / "a").write_bytes(b"hello ")
    (tmp_path / "b").write_bytes(b"world")
    f = SplitFile([tmp_path / "a", tmp_path / "b"])
    f.seek(3)
    assert f.read() == b"lo world"


def test_model_shapes_and_pad_invariance() -> None:
    torch.manual_seed(0)
    cfg = preset("tiny", num_glosses=3, vocab_size=20)
    model = SignModel(cfg).eval()
    t, s, p = 8, cfg.body_size, cfg.part_size
    batch = {"body": torch.zeros(2, t, s, s, 3, dtype=torch.uint8),
             "keypoints": torch.zeros(2, t, F.NUM_POINTS, 4), "mask": torch.ones(2, t, 5, dtype=torch.bool),
             "lengths": torch.tensor([8, 5])}
    for k in ("left_hand", "right_hand", "face"):
        batch[k] = torch.zeros(2, t, p, p, 3, dtype=torch.uint8)
    with torch.no_grad():
        memory, pad = model.encode(batch)
        assert memory.shape == (2, 4, cfg.dim) and pad[1].tolist() == [False, False, False, True]
        ids, conf = model.beam_search(memory[:1], pad[:1], beam=2)
    assert len(ids) < cfg.max_text_len and 0 <= conf <= 1
    assert set(PRESETS) == {"tiny", "lite", "base", "large"}


def test_lite_model_needs_only_landmarks() -> None:
    model = SignModel(preset("lite", num_glosses=4, vocab_size=0)).eval()
    batch = {"keypoints": torch.zeros(1, 12, F.NUM_POINTS, 4), "mask": torch.ones(1, 12, 5, dtype=torch.bool),
             "lengths": torch.tensor([12])}
    with torch.no_grad():
        memory, pad = model.encode(batch)
        assert model.classify(memory, pad).shape == (1, 4)
    assert not hasattr(model, "body")


def test_augmentation_never_invents_points() -> None:
    sample = {"keypoints": np.zeros((30, F.NUM_POINTS, 4), np.float16), "mask": np.ones((30, 5), bool)}
    sample["keypoints"][:, :15] = 1
    out = augment(sample, random.Random(3))
    assert not out["keypoints"][:, 15:].any() and len(out["mask"]) == len(out["keypoints"])
