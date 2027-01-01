"""Wire protocol v1. Mirrored by frontend/src/lib/protocol.ts; contracts/fixtures.json checks both."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

PROTOCOL = 1
HEADER = struct.Struct("<BBHId")  # version, kind (1 = JPEG), reserved, sequence, capture time ms


@dataclass(frozen=True)
class Frame:
    seq: int
    capture_ms: float
    jpeg: bytes


def parse_frame(data: bytes) -> Frame:
    if len(data) <= HEADER.size:
        raise ValueError("frame too short")
    version, kind, _, seq, capture_ms = HEADER.unpack_from(data)
    if version != PROTOCOL or kind != 1:
        raise ValueError("unsupported frame version or kind")
    if not (0 <= capture_ms < 1e13):
        raise ValueError("bad capture time")
    return Frame(seq, capture_ms, data[HEADER.size:])


class Control(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["start", "pause", "resume", "done", "stop", "ping"]
    protocol: int | None = None
    token: str | None = None  # server access code
    jwt: str | None = None  # Supabase access token
    t: float | None = None


class TranscriptEvent(BaseModel):
    type: Literal["transcript"] = "transcript"
    segmentId: int
    final: bool
    kind: Literal["translation", "phrasebook", "signs", "none"]
    status: Literal["ok", "uncertain", "unavailable"]
    text: str
    signs: list[str]
    confidence: float
    latencyMs: float
