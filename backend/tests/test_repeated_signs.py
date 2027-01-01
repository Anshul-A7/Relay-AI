"""Tests for repeated-sign preservation & transport event deduplication (B1 A4)."""
from __future__ import annotations

from islserver.composer import SentenceBuilder


def test_repeated_distinct_signs_are_preserved() -> None:
    sb = SentenceBuilder({})
    assert sb.add("good", 0.9, segment_id="seg-001") is True
    assert sb.add("good", 0.9, segment_id="seg-002") is True
    assert sb.words == ["good", "good"]


def test_duplicate_transport_segment_id_is_deduplicated() -> None:
    sb = SentenceBuilder({})
    assert sb.add("hello", 0.95, segment_id="seg-100") is True
    assert sb.add("hello", 0.95, segment_id="seg-100") is False
    assert sb.words == ["hello"]


def test_close_resets_seen_segments_for_next_sentence() -> None:
    sb = SentenceBuilder({})
    assert sb.add("hello", 0.9, segment_id="seg-1") is True
    _, _, words, _, _ = sb.close()
    assert words == ["hello"]
    assert sb.add("hello", 0.9, segment_id="seg-1") is True
    assert sb.words == ["hello"]
