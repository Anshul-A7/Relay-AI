"""Versioned schemas, extended rights register, and schema-aware region cropper for RMCII.

Strictly separates:
- mediapipe-holistic-553x4-v1: 33 pose + 478 face (incl. refined iris) + 21 LH + 21 RH = 553 x 4
- glosl-holistic-543x4-v1:     33 pose + 468 face (no refined iris)   + 21 LH + 21 RH = 543 x 4
- isl-mc-v1:                   15 pose + 21 LH + 21 RH + 24 face                      = 81 x 4

Never pads 543->553, crops 553->543 silently, or relabels 81-point legacy arrays as holistic.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Final, Literal

import cv2
import numpy as np

SCHEMA_HOLISTIC_553: Final[str] = "mediapipe-holistic-553x4-v1"
SCHEMA_GLOSL_543: Final[str] = "glosl-holistic-543x4-v1"
SCHEMA_LEGACY_INC81: Final[str] = "isl-mc-v1"

CROPPER_VERSION: Final[str] = "rmcii-region-cropper-v2"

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

SCHEMA_OFFSETS: Final[dict[str, dict[str, tuple[int, int]]]] = {
    SCHEMA_HOLISTIC_553: {
        "pose": (0, 33),
        "face": (33, 511),
        "left_hand": (511, 532),
        "right_hand": (532, 553),
    },
    SCHEMA_GLOSL_543: {
        "pose": (0, 33),
        "face": (33, 501),
        "left_hand": (501, 522),
        "right_hand": (522, 543),
    },
    SCHEMA_LEGACY_INC81: {
        "pose": (0, 15),
        "left_hand": (15, 36),
        "right_hand": (36, 57),
        "face": (57, 81),
    },
}

SCHEMA_POINT_COUNTS: Final[dict[str, int]] = {
    SCHEMA_HOLISTIC_553: 553,
    SCHEMA_GLOSL_543: 543,
    SCHEMA_LEGACY_INC81: 81,
}

REGION_NAMES: Final[tuple[str, ...]] = ("upper_body", "face", "left_hand", "right_hand")

QualityTier = Literal["gold_reviewed", "adjudicated", "silver_source", "weak_auto", "unusable"]
RightsLane = Literal["research_noncommercial", "research", "commercial_clean"]

QUALITY_WEIGHTS: Final[dict[str, float]] = {
    "gold_reviewed": 1.0,
    "adjudicated": 1.0,
    "silver_source": 0.75,
    "weak_auto": 0.20,
    "unusable": 0.0,
}

# Verified semantic subset indices within MediaPipe FaceMesh (0..467 shared across 468 & 478)
FACE_REGION_INDICES: Final[dict[str, tuple[int, ...]]] = {
    "left_brow": (70, 63, 105, 66, 107, 46, 53, 52, 65, 55),
    "right_brow": (300, 293, 334, 296, 336, 276, 283, 282, 295, 285),
    "left_eye": (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
    "right_eye": (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398),
    "nose": (1, 2, 4, 5, 6, 19, 45, 48, 64, 94, 98, 115, 168, 195, 197, 220, 275, 278, 294, 327, 344, 440),
    "mouth": (
        61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
        185, 40, 39, 37, 0, 267, 269, 270, 409,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
        191, 80, 81, 82, 13, 312, 311, 310, 415,
    ),
    "jaw_cheek": (
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    ),
}
FACE_IRIS_EXTRA_553: Final[tuple[int, ...]] = tuple(range(468, 478))  # refined iris only in 553 schema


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
    # Extended provenance fields (Spec Section 1.2.A)
    access_date: str = "2027-01-01"
    terms_accepted: bool = False
    allowed_derived_artifacts: str = "non-commercial research models and evaluation reports"
    attribution_text: str = ""
    evidence_url: str = ""
    checksum: str = ""
    data_card_version: str = "v1"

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
        terms_accepted=True,
        allowed_derived_artifacts="trained weights, landmark caches, evaluation metrics with attribution",
        attribution_text="Sridhar et al., INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition, ACM MM 2020 (CC-BY-4.0).",
        evidence_url="https://zenodo.org/records/4010759",
        checksum="manifest.jsonl:d569910d4ffdea39399a95187761ed6cd7ab4e8e60e357d7e0f15fd4814d38a7",
        data_card_version="include-v1",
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
        access_status="public_pose_shards (233 shards = 232.38 GB; HTTP 206 verified; 2 shards staged locally)",
        notes="126,846 rows, 0 gloss rows, 0 signer IDs, video_ref-disjoint glosl-splits-v1.",
        terms_accepted=True,
        allowed_derived_artifacts="non-commercial research pose-to-text checkpoints and evaluation reports",
        attribution_text="GloSL-ISL (pedroodb/glosl-isl); cite iSign (ACL 2024), ISLTranslate (ACL 2023), CISLR (EMNLP 2022), PoseStitch-SLT (EMNLP 2025), WSLP 2025.",
        evidence_url="https://huggingface.co/datasets/pedroodb/glosl-isl/blob/4e73941545f5214a53d224626f277d30db663648/card.json",
        checksum="annotations.csv:7effbdbd937b9bd3c073ca370a536736be22c6245e818cd7bdc131ddc87b4fee",
        data_card_version="glosl-card-v1",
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
        terms_accepted=False,
        allowed_derived_artifacts="non-commercial share-alike research models only after terms acceptance",
        attribution_text="Joshi et al., iSign: A Benchmark for Indian Sign Language Processing, ACL 2024 (CC-BY-NC-SA-4.0).",
        evidence_url="https://huggingface.co/datasets/Exploration-Lab/iSign",
        checksum="",
        data_card_version="isign-hf-v1",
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
        notes="291 pairs human-validated; overlaps with iSign/GloSL and must be deduplicated.",
        terms_accepted=False,
        allowed_derived_artifacts="unique deduplicated non-commercial research examples only",
        attribution_text="Joshi et al., ISLTranslate, Findings of ACL 2023 (CC-BY-NC-SA-4.0).",
        evidence_url="https://github.com/Exploration-Lab/ISLTranslate",
        checksum="",
        data_card_version="isltranslate-v1",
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
        notes="33.5K exemplars / 2.57h dense spotting annotations; raw videos FORBIDDEN without broadcaster permission.",
        terms_accepted=False,
        allowed_derived_artifacts="annotation-only spotting metadata; NO raw video pixels",
        attribution_text="Every Sign Counts / ISL-Spot & ISL-5K (Dec 2026); annotations CC-BY-4.0 only.",
        evidence_url="https://vrroom.github.io/everysigncounts/",
        checksum="",
        data_card_version="everysigncounts-2026-12",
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
        notes="40,033 videos, 2,002 signs, 20 Deaf native signers (official signer-independent splits).",
        terms_accepted=False,
        allowed_derived_artifacts="pending signed academic agreement",
        attribution_text="FDMSE-ISL, RKMVERI (reviewed academic license).",
        evidence_url="https://cs.rkmvu.ac.in/~isl/dataset.html",
        checksum="",
        data_card_version="fdmse-pending",
    ),
    "dinov3-vitb16": RightsEntry(
        dataset="dinov3-vitb16",
        revision="5931719e67bb",
        owner="Meta AI",
        license="DINOv3 Custom License (gated=manual)",
        source_url="https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m",
        lane="research_noncommercial",
        annotation_rights="N/A (pretrained visual weights)",
        video_rights="N/A (pretrained visual weights)",
        commercial_ok=False,
        redistribute_weights_ok="subject to accepted DINOv3 license",
        attribution_required=True,
        access_status="blocked_manual_license_gate (use dinov2-base fallback until accepted)",
        notes="Primary visual backbone candidate; gated=manual verified on HF API.",
        terms_accepted=False,
        allowed_derived_artifacts="adapters/checkpoints compliant with DINOv3 license",
        attribution_text="Meta AI DINOv3 ViT-B/16 (LVD-1689M).",
        evidence_url="https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m",
        checksum="5931719e67bb",
        data_card_version="dinov3-hf-v1",
    ),
    "dinov2-base": RightsEntry(
        dataset="dinov2-base",
        revision="f9e44c814b77",
        owner="Meta AI",
        license="Apache-2.0",
        source_url="https://huggingface.co/facebook/dinov2-base",
        lane="commercial_clean",
        annotation_rights="N/A (pretrained visual weights)",
        video_rights="N/A (pretrained visual weights)",
        commercial_ok=True,
        redistribute_weights_ok="yes (Apache-2.0)",
        attribution_required=True,
        access_status="public_acquired_local (223/223 weights cached)",
        notes="Benchmark and fallback visual backbone.",
        terms_accepted=True,
        allowed_derived_artifacts="research and commercial-clean backbones under Apache-2.0",
        attribution_text="Meta AI DINOv2 Base (Apache-2.0).",
        evidence_url="https://huggingface.co/facebook/dinov2-base",
        checksum="f9e44c814b77",
        data_card_version="dinov2-hf-v1",
    ),
}


def require_lane_compatible(datasets: list[str], target_lane: RightsLane) -> None:
    """Enforce hard lane isolation: non-commercial data/weights can never enter commercial_clean."""
    for ds in datasets:
        entry = RIGHTS_REGISTER.get(ds)
        if entry is None:
            raise PermissionError(f"Dataset/model {ds!r} is not registered in RIGHTS_REGISTER")
        if target_lane == "commercial_clean" and not entry.commercial_ok:
            raise PermissionError(
                f"{ds!r} ({entry.license}, lane={entry.lane}) is forbidden in commercial_clean"
            )


def require_video_rights(dataset: str) -> None:
    """Block raw pixel decoding for annotation-only sources such as ISL-Spot."""
    entry = RIGHTS_REGISTER.get(dataset)
    if entry is None:
        raise PermissionError(f"Dataset {dataset!r} is not registered in RIGHTS_REGISTER")
    if "NOT LICENSED" in entry.video_rights or "NOT INCLUDED" in entry.video_rights:
        raise PermissionError(
            f"Raw video pixel access forbidden for {dataset!r}: {entry.video_rights}"
        )


def require_schema_shape(landmarks: np.ndarray, schema: str) -> None:
    if schema not in SCHEMA_POINT_COUNTS:
        raise ValueError(f"Unknown pose schema {schema!r}; expected one of {list(SCHEMA_POINT_COUNTS)}")
    expected_v = SCHEMA_POINT_COUNTS[schema]
    if landmarks.shape[-2:] != (expected_v, 4):
        raise ValueError(
            f"Schema mismatch for {schema!r}: expected (..., {expected_v}, 4), got {landmarks.shape}. "
            "Never pad or crop between schemas silently."
        )


def _letterbox_square(patch_rgb: np.ndarray, crop_size: int) -> np.ndarray:
    """Resize preserving aspect ratio with zero letterboxing to [crop_size, crop_size, 3]."""
    ph, pw = patch_rgb.shape[:2]
    if ph <= 0 or pw <= 0:
        return np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
    scale = min(crop_size / float(pw), crop_size / float(ph))
    nw, nh = max(1, round(pw * scale)), max(1, round(ph * scale))
    resized = cv2.resize(patch_rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    out = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
    ox = (crop_size - nw) // 2
    oy = (crop_size - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = resized
    return out


def extract_region_crops_with_bounds(
    frame_rgb: np.ndarray,
    landmarks: np.ndarray,
    schema: str,
    frame_dimensions: tuple[int, int] | None = None,
    crop_size: int = 224,
    confidence_threshold: float = 0.25,
    letterbox_offset_xy: tuple[float, float] = (0.0, 0.0),
    letterbox_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Schema-aware aspect-preserving cropper returning (crops, mask, norm_bounds).

    Returns:
      crops:       [4, crop_size, crop_size, 3] uint8 (upper_body, face, left_hand, right_hand)
      mask:        [4] bool (False => zeroed crop, never fabricated)
      norm_bounds: [4, 4] float32 normalized (x0, y0, x1, y1) in [0, 1] original frame space
    """
    if schema not in (SCHEMA_HOLISTIC_553, SCHEMA_GLOSL_543):
        raise ValueError(
            f"Region crops require a holistic schema ({SCHEMA_HOLISTIC_553!r} or {SCHEMA_GLOSL_543!r}), got {schema!r}"
        )
    if not isinstance(landmarks, np.ndarray) or landmarks.ndim != 2:
        raise ValueError(f"Cropper expects one frame of landmarks [V,4], got {getattr(landmarks, 'shape', None)}")
    require_schema_shape(landmarks, schema)
    if not isinstance(frame_rgb, np.ndarray) or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(f"frame_rgb must be an HxWx3 RGB array, got {getattr(frame_rgb, 'shape', None)}")
    if crop_size < 16:
        raise ValueError(f"crop_size must be >=16, got {crop_size}")
    if not 0.0 <= float(confidence_threshold) <= 1.0:
        raise ValueError("confidence_threshold must be in [0,1]")
    if not np.isfinite(np.asarray(letterbox_offset_xy, dtype=np.float64)).all():
        raise ValueError("letterbox_offset_xy must contain finite values")
    if not np.isfinite(float(letterbox_scale)) or float(letterbox_scale) <= 0:
        raise ValueError("letterbox_scale must be finite and >0")
    img_h, img_w = frame_rgb.shape[:2]
    if img_h <= 0 or img_w <= 0:
        raise ValueError(f"Invalid frame_rgb dimensions: {(img_h, img_w)}")
    src_w, src_h = (frame_dimensions if frame_dimensions is not None else (img_w, img_h))
    try:
        src_w, src_h = float(src_w), float(src_h)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid frame dimensions: {(src_w, src_h)}") from exc
    if not np.isfinite([src_w, src_h]).all() or src_w <= 0 or src_h <= 0:
        raise ValueError(f"Invalid frame dimensions: {(src_w, src_h)}")

    offsets = SCHEMA_OFFSETS[schema]
    specs = (
        ("pose", (11, 12, 13, 14, 15, 16, 23, 24), 1.55, 4),
        ("face", None, 1.35, 12),
        ("left_hand", None, 2.0, 5),
        ("right_hand", None, 2.0, 5),
    )
    crops = np.zeros((4, crop_size, crop_size, 3), dtype=np.uint8)
    mask = np.zeros((4,), dtype=bool)
    norm_bounds = np.zeros((4, 4), dtype=np.float32)

    off_x, off_y = letterbox_offset_xy
    sx = img_w / float(src_w)
    sy = img_h / float(src_h)
    safe_lb = max(float(letterbox_scale), 1e-6)

    for idx, (grp, sel, margin, min_pts) in enumerate(specs):
        lo, hi = offsets[grp]
        pts = landmarks[lo:hi]
        if sel is not None:
            pts = pts[list(sel)]
        ok = (pts[:, 3] >= confidence_threshold) & np.isfinite(pts[:, :2]).all(axis=1)
        if int(ok.sum()) < min_pts:
            continue
        xy = pts[ok, :2].astype(np.float32)
        # Undo optional upstream letterbox into source-pixel coordinates, then map to frame_rgb pixels
        if np.abs(xy).max() <= 2.5:
            px_src = (xy[:, 0] - off_x) / safe_lb * src_w
            py_src = (xy[:, 1] - off_y) / safe_lb * src_h
        else:
            px_src = (xy[:, 0] - off_x) / safe_lb
            py_src = (xy[:, 1] - off_y) / safe_lb
        px = px_src * sx
        py = py_src * sy

        x_min, x_max = float(px.min()), float(px.max())
        y_min, y_max = float(py.min()), float(py.max())
        cx, cy = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
        side = max(x_max - x_min, y_max - y_min, 0.04 * img_h) * margin
        half = 0.5 * side
        x0, y0, x1, y1 = round(cx - half), round(cy - half), round(cx + half), round(cy + half)
        if x1 <= 0 or y1 <= 0 or x0 >= img_w or y0 >= img_h:
            continue

        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(img_w, x1), min(img_h, y1)
        if cx1 - cx0 < 2 or cy1 - cy0 < 2:
            continue
        # Clip cleanly without stretching aspect ratio; letterbox into square target
        raw_patch = frame_rgb[cy0:cy1, cx0:cx1]
        crops[idx] = _letterbox_square(raw_patch, crop_size)
        mask[idx] = True
        norm_bounds[idx] = np.array(
            [cx0 / float(img_w), cy0 / float(img_h), cx1 / float(img_w), cy1 / float(img_h)],
            dtype=np.float32,
        )
    return crops, mask, norm_bounds


def extract_region_crops(
    frame_rgb: np.ndarray,
    landmarks: np.ndarray,
    schema: str,
    frame_dimensions: tuple[int, int] | None = None,
    crop_size: int = 224,
    confidence_threshold: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Public schema-aware API matching Spec Section 1.2.A."""
    crops, mask, _ = extract_region_crops_with_bounds(
        frame_rgb=frame_rgb,
        landmarks=landmarks,
        schema=schema,
        frame_dimensions=frame_dimensions,
        crop_size=crop_size,
        confidence_threshold=confidence_threshold,
    )
    return crops, mask


def extract_region_crops_553(
    frame_rgb: np.ndarray,
    pose_553x4: np.ndarray,
    crop_size: int = 224,
    confidence_threshold: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible wrapper explicitly targeting mediapipe-holistic-553x4-v1."""
    return extract_region_crops(
        frame_rgb=frame_rgb,
        landmarks=pose_553x4,
        schema=SCHEMA_HOLISTIC_553,
        crop_size=crop_size,
        confidence_threshold=confidence_threshold,
    )
