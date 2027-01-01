"""Sign-by-sign mode. Perception and model are explicit FAKES that drive the flow."""
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from islml import features as F
from islml.runtime import Interpretation
from islserver.app import create_app
from islserver.composer import SentenceBuilder, compose, load_phrases
from islserver.config import ROOT, Settings

from .test_server import frame, pose

PHRASES = load_phrases(ROOT / "config/sentences.json")


def test_compose_uses_phrase_book_then_rules() -> None:
    assert compose(["hello", "how are you"], PHRASES) == ("Hello, how are you?", True)
    assert compose(["good morning", "teacher"], PHRASES) == ("Good morning, teacher.", True)
    assert compose(["doctor", "today"], PHRASES) == ("Doctor today.", False)
    assert compose(["thank you", "i", "happy"], PHRASES) == ("Thank you. I am happy.", True)


def test_builder_preserves_repeats_and_dedups_transport_id() -> None:
    b = SentenceBuilder(PHRASES, idle_ms=2000)
    assert b.add("hello", 0.9, segment_id="s1") is True
    assert b.add("hello", 0.9, segment_id="s1") is False  # duplicate transport event
    assert b.add("hello", 0.8, segment_id="s2") is True   # distinct repeated sign preserved
    assert b.words == ["hello", "hello"] and not b.due(1000, 0) and b.due(2500, 0)
    assert b.close()[1] == "Hello. Hello."
    assert b.number == 2 and not b.words


class TwoSigns:
    """Hands move for 1 s, rest 1.2 s, move again for 1 s, then rest."""

    def detect(self, _rgb, ms: int) -> F.Landmarks:
        if not (ms < 1000 or 2200 <= ms < 3200):
            return F.Landmarks(pose=pose())
        x = 0.4 + 0.15 * ((ms // 100) % 2)
        return F.Landmarks(pose=pose(), right_hand=np.tile(np.array([x, 0.45, 0, 1], np.float32), (21, 1)))

    def close(self) -> None:
        pass


class WordModel:
    cfg = SimpleNamespace(body_size=8, part_size=8)
    manifest = {"name": "fake", "labels": [], "mode": "isolated"}
    device = "cpu"

    def __init__(self) -> None:
        self.words = iter(["hello", "how are you"])

    def interpret(self, _data) -> Interpretation:
        word = next(self.words)
        return Interpretation(word, [word], 0.9, True, "signs", 1.0)


def test_two_signs_become_one_sentence(tmp_path) -> None:
    settings = Settings(data_root=tmp_path, web_dir=tmp_path / "none", model_dir=tmp_path / "none")
    client = TestClient(create_app(settings, TwoSigns, WordModel()))
    with client.websocket_connect("/ws/interpret") as ws:
        ws.send_json({"type": "start", "protocol": 1})
        ws.receive_json()
        seen: list[dict] = []
        for i in range(70):
            ws.send_bytes(frame(i, i * 100.0))
            while True:
                m = ws.receive_json()
                seen.append(m)
                if m["type"] in ("frame", "ack"):
                    break
        while not any(m.get("final") for m in seen):
            seen.append(ws.receive_json())
        ws.send_json({"type": "stop"})
    words = [m["text"] for m in seen if m["type"] == "transcript" and not m["final"]]
    final = [m for m in seen if m["type"] == "transcript" and m["final"]]
    assert words == ["hello", "hello how are you"]
    assert [m["text"] for m in final] == ["Hello, how are you?"]
    assert final[0]["kind"] == "phrasebook"
    assert not any(m["type"] == "segment" for m in seen)
