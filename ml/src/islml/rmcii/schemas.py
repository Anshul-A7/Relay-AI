"""Versioned schemas, quality tiers, rights register, and region-crop helper for RMCII."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Final, Literal

import cv2
import numpy as np

# Three DISTINCT pose schemas — NEVER reshape, zero-pad, or silently interchange them.
SCHEMA_HOLISTIC_553: Final[str] = "mediapipe-holistic-553x4-v1"  # 33 pose + 478 face + 21 LH + 21 RH = 553 x 4
SCHEMA_GLOSL_543: Final[str] = "glosl-holistic-543x4-v1"         # 33 pose + 468 face + 21 LH + 21 RH = 543 x 4 (xyz+conf)
SCHEMA_LEGACY_INC81: Final[str] = "isl-mc-v1"                    # 15 pose + 21 LH + 21 RH + 24 face = 81 x 4

HOLISTIC_553_GROUPS: Final[tuple[tuple[str, int], ...]] = (
    ("pose", 33),
    ("face", 478),
    ("left_hand", 21),
    ("right_hand", 21),
)
GLOSL_543_GROUPS: Final[tuple[tuple[str, int], ...]] = (
    ("pose", 33),
    ("face", 468),
    ("left_hand", 21),
    ("right_hand", 21),
)
LEGACY_INC81_GROUPS: Final[tuple[tuple[str, int], ...]] = (
    ("pose", 15),
    ("left_hand", 21),
    ("right_hand", 21),
    ("face", 24),
)

REGION_NAMES: Final[tuple[str, ...]] = ("upper_body", "face", "left_hand", "right_hand")

QualityTier = Literal["gold_reviewed", "adjudicated", "silver_source", "weak_auto", "unusable"]
RightsLane = Literal["research_noncommercial", "research", "commercial_clean"]

QUALITY_WEIGHTS: Final[dict[str, float]] = {
    "gold_reviewed": 1.0,
    "adjudicated": 1.0,
    "silver_source": 0.75,
    "weak_auto": 0.35,
    "unusable": 0.0,
}


@dataclass(frozen=True)
class RightsEntry:
    dataset: str
    revision: str
    owner: str
    license: str
    source_url: str
    lane: RightsLane
    annotation_rights: str
    video_rights: str
    commercial_ok: bool
    redistribute_weights_ok: str
    attribution_required: bool
    access_status: str
    notes: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


RIGHTS_REGISTER: Final[dict[str, RightsEntry]] = {
    "include": RightsEntry(
        dataset="include",
        revision="zenodo-4010759",
        owner="AI4Bharat / IIT Madras",
        license="CC-BY-4.0",
        source_url="https://zenodo.org/records/4010759",
        lane="research",
        annotation_rights="CC-BY-4.0 (attribution)",
        video_rights="CC-BY-4.0 (recorded for dataset)",
        commercial_ok=True,
        redistribute_weights_ok="yes with attribution",
        attribution_required=True,
        access_status="acquired_local (3652 cached 81-pt + 520 raw MOV)",
        notes="No signer IDs published; isolated labels only (262 extracted).",
    ),
    "glosl-isl": RightsEntry(
        dataset="glosl-isl",
        revision="4e73941545f5214a53d224626f277d30db663648",
        owner="Exploration Lab (IIT Kanpur) / GloSL curators",
        license="CC-BY-NC-4.0",
        source_url="https://huggingface.co/datasets/pedroodb/glosl-isl",
        lane="research_noncommercial",
        annotation_rights="CC-BY-NC-4.0",
        video_rights="NOT INCLUDED (pose files only per Ashutosh Modi 8 Oct 2026 note)",
        commercial_ok=False,
        redistribute_weights_ok="non-commercial research only",
        attribution_required=True,
        access_status="public_pose_shards (233 shards = 232.38 GB; sample shards downloaded)",
        notes="126,846 rows, 0 gloss rows, 0 signer IDs, video_ref-disjoint glosl-splits-v1.",
    ),
    "isign": RightsEntry(
        dataset="isign",
        revision="e4ee6c5f0d9d",
        owner="Exploration Lab (IIT Kanpur)",
        license="CC-BY-NC-SA-4.0",
        source_url="https://huggingface.co/datasets/Exploration-Lab/iSign",
        lane="research_noncommercial",
        annotation_rights="CC-BY-NC-SA-4.0 (gated=auto)",
        video_rights="third-party broadcast / gated",
        commercial_ok=False,
        redistribute_weights_ok="non-commercial share-alike",
        attribution_required=True,
        access_status="blocked_gated_hf_token (requires accepted terms + HF_TOKEN)",
        notes="593 pairs human-validated per iSign project page.",
    ),
    "isltranslate": RightsEntry(
        dataset="isltranslate",
        revision="github-main",
        owner="Exploration Lab (IIT Kanpur)",
        license="CC-BY-NC-SA-4.0",
        source_url="https://github.com/Exploration-Lab/ISLTranslate",
        lane="research_noncommercial",
        annotation_rights="CC-BY-NC-SA-4.0",
        video_rights="third-party / non-commercial",
        commercial_ok=False,
        redistribute_weights_ok="non-commercial share-alike",
        attribution_required=True,
        access_status="partially_via_glosl_isl (GitHub API rate-limited during probe)",
        notes="291 pairs human-validated; overlaps with iSign.",
    ),
    "isl-spot": RightsEntry(
        dataset="isl-spot",
        revision="everysigncounts-2026-12",
        owner="Every Sign Counts authors (annotations) / original broadcasters (videos)",
        license="CC-BY-4.0 (annotations only)",
        source_url="https://vrroom.github.io/everysigncounts/",
        lane="research_noncommercial",
        annotation_rights="CC-BY-4.0",
        video_rights="NOT LICENSED BY CC-BY-4.0 (owned by original rights holders)",
        commercial_ok=False,
        redistribute_weights_ok="annotations only; video pixels require separate permission",
        attribution_required=True,
        access_status="blocked_video_rights",
        notes="33.5K exemplars / 2.57h dense spotting annotations; raw videos not licensed here.",
    ),
    "fdmse-isl": RightsEntry(
        dataset="fdmse-isl",
        revision="portal-pending",
        owner="RKMVERI / FDMSE",
        license="Academic / non-commercial (reviewed access)",
        source_url="https://cs.rkmvu.ac.in/~isl/dataset.html",
        lane="research_noncommercial",
        annotation_rights="reviewed academic agreement required",
        video_rights="reviewed academic agreement required",
        commercial_ok=False,
        redistribute_weights_ok="pending agreement",
        attribution_required=True,
        access_status="blocked_portal_approval",
        notes="40,033 videos, 2,002 signs, 20 Deaf native signers (isolated multi-view).",
    ),
}


def require_lane_compatible(datasets: list[str], target_lane: RightsLane) -> None:
    """Enforce hard lane isolation: non-commercial data can never enter commercial_clean."""
    for ds in datasets:
        entry = RIGHTS_REGISTER.get(ds)
        if entry is None:
            raise PermissionError(f"Dataset {ds!r} is not registered in RIGHTS_REGISTER")
        if target_lane == "commercial_clean" and not entry.commercial_ok:
            raise PermissionError(
                f"Dataset {ds!r} ({entry.license}, lane={entry.lane}) is forbidden in commercial_clean"
            )


def extract_region_crops_553(
    frame_rgb: np.ndarray,
    pose_553x4: np.ndarray,
    crop_size: int = 224,
    confidence_threshold: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Ported & adapted from ChatGPT Source ml/src/islml/data/regions.py.

    Extracts [4, S, S, 3] RGB crops (upper_body, face, left_hand, right_hand) and [4] mask
    from an uncropped RGB frame using canonical mediapipe-holistic-553x4-v1 landmarks.
    Missing regions stay zeroed with mask=False (never fabricated).
    """
    if pose_553x4.shape != (553, 4):
        raise ValueError(f"Expected (553, 4) canonical holistic landmarks, got {pose_553x4.shape}")
    h, w = frame_rgb.shape[:2]
    offsets = {"pose": (0, 33), "face": (33, 511), "left_hand": (511, 532), "right_hand": (532, 553)}
    specs = (
        ("pose", (11, 12, 13, 14, 15, 16, 23, 24), 1.55, 4),
        ("face", None, 1.35, 12),
        ("left_hand", None, 2.0, 5),
        ("right_hand", None, 2.0, 5),
    )
    crops = np.zeros((4, crop_size, crop_size, 3), dtype=np.uint8)
    mask = np.zeros((4,), dtype=bool)
    for idx, (grp, sel, margin, min_pts) in enumerate(specs):
        lo, hi = offsets[grp]
        pts = pose_553x4[lo:hi]
        if sel is not None:
            pts = pts[list(sel)]
        ok = (pts[:, 3] >= confidence_threshold) & np.isfinite(pts[:, :2]).all(axis=1)
        if int(ok.sum()) < min_pts:
            continue
        xy = pts[ok, :2]
        px, py = xy[:, 0] * w, xy[:, 1] * h
        cx, cy = float((px.min() + px.max()) * 0.5), float((py.min() + py.max()) * 0.5)
        side = max(float(px.max() - px.min()), float(py.max() - py.min()), 0.04 * h) * margin
        half = side * 0.5
        x0, y0, x1, y1 = round(cx - half), round(cy - half), round(cx + half), round(cy + half)
        if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
            continue
        canvas = np.zeros((max(1, y1 - y0), max(1, x1 - x0), 3), dtype=np.uint8)
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if sx1 > sx0 and sy1 > sy0:
            canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame_rgb[sy0:sy1, sx0:sx1]
        crops[idx] = cv2.resize(canvas, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
        mask[idx] = True
    return crops, mask
