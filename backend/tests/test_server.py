"""Server tests. Perception and model here are explicit FAKES used to drive the state machine."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from islml import features as F
from islml.runtime import Interpretation
from islserver.app import create_app
from islserver.config import ROOT, Settings
from islserver.protocol import HEADER, parse_frame
from islserver.segmenter import Segmenter, framing_hint

JPEG = cv2.imencode(".jpg", np.full((240, 320, 3), 128, np.uint8))[1].tobytes()


def pose() -> np.ndarray:
    p = np.ones((33, 4), np.float32) * 0.5
    p[11, :2], p[12, :2] = (0.65, 0.5), (0.35, 0.5)
    return p


class FakePerception:
    def detect(self, _rgb, ms: int) -> F.Landmarks:
        if ms >= 2000:  # hands leave after two seconds
            return F.Landmarks(pose=pose())
        x = 0.4 + 0.15 * ((ms // 100) % 2)
        return F.Landmarks(pose=pose(), right_hand=np.tile(np.array([x, 0.45, 0, 1], np.float32), (21, 1)))

    def close(self) -> None:
        pass


class FakeModel:
    cfg = SimpleNamespace(body_size=64, part_size=48)
    manifest = {"name": "fake", "labels": []}
    device = "cpu"

    def interpret(self, data) -> Interpretation:
        assert data["body"].shape[1:] == (64, 64, 3)
        return Interpretation("fake result", ["fake"], 0.9, True, "signs", 1.0)


def frame(seq: int, ms: float) -> bytes:
    return HEADER.pack(1, 1, 0, seq, ms) + JPEG


def client(tmp_path: Path, model=None, **kw) -> TestClient:
    settings = Settings(data_root=tmp_path, web_dir=tmp_path / "none", model_dir=tmp_path / "none", **kw)
    return TestClient(create_app(settings, FakePerception, model))


def run_phrase(ws) -> list[dict]:
    seen: list[dict] = []
    for i in range(35):
        ws.send_bytes(frame(i, i * 100.0))
        while True:
            m = ws.receive_json()
            seen.append(m)
            if m["type"] in ("frame", "ack"):
                break
    while not any(m["type"] == "transcript" and m["final"] for m in seen):
        seen.append(ws.receive_json())
    return seen


@pytest.mark.parametrize("model,status", [(None, "unavailable"), (FakeModel(), "ok")])
def test_stream_segments_and_reports_honestly(tmp_path, model, status) -> None:
    with client(tmp_path, model).websocket_connect("/ws/interpret") as ws:
        ws.send_json({"type": "start", "protocol": 1})
        assert ws.receive_json()["model"] is (model is not None)
        seen = run_phrase(ws)
        ws.send_json({"type": "stop"})
    states = [m["state"] for m in seen if m["type"] == "segment"]
    assert states == ["started", "ended"]
    final = [m for m in seen if m["type"] == "transcript" and m["final"]][0]
    assert final["status"] == status and (model is not None or final["text"] == "")


@pytest.mark.parametrize("hello,code", [({"type": "start", "protocol": 9}, "protocol"),
                                         ({"type": "start", "protocol": 1, "token": "no"}, "auth")])
def test_rejects_bad_handshake(tmp_path, hello, code) -> None:
    with client(tmp_path, access_token="s3cret").websocket_connect("/ws/interpret") as ws:
        ws.send_json(hello)
        assert ws.receive_json()["code"] == code


def test_rejects_foreign_origin(tmp_path) -> None:
    with client(tmp_path).websocket_connect("/ws/interpret", headers={"origin": "https://evil.example"}) as ws:
        assert ws.receive_json()["code"] == "origin"


def test_recording_requires_consent_and_round_trips(tmp_path) -> None:
    c = client(tmp_path, enable_recording=True)
    video = b"\x1aE\xdf\xa3fake-webm"
    assert c.post("/api/recordings?text=hi&signer=s1", content=video).status_code == 400
    assert c.post("/api/recordings?consent=true&text=hi&signer=s1", content=b"not video").status_code == 400
    rid = c.post("/api/recordings?consent=true&text=hi&signer=s1", content=video).json()["id"]
    assert c.get("/api/recordings").json()[0]["id"] == rid
    assert c.delete(f"/api/recordings/{rid}").json() == {"deleted": True}
    assert c.delete(f"/api/recordings/{rid}").status_code == 404
    assert client(tmp_path).get("/api/recordings").status_code == 403


def test_model_endpoint_without_model(tmp_path) -> None:
    body = client(tmp_path).get("/api/model").json()
    assert body["installed"] is False and body["reason"]


def test_contract_fixture() -> None:
    fx = json.loads((ROOT / "contracts/fixtures.json").read_text())["frame"]
    parsed = parse_frame(bytes(fx["bytes"]))
    assert (parsed.seq, parsed.capture_ms, list(parsed.jpeg)) == (fx["seq"], fx["captureMs"], fx["payload"])
    with pytest.raises(ValueError):
        parse_frame(b"\x02" + bytes(fx["bytes"])[1:])


def test_segmenter_ignores_resting_hands_and_hints() -> None:
    seg = Segmenter()
    rest = np.zeros((F.NUM_POINTS, 4), np.float32)
    rest[len(F.POSE_IDX):len(F.POSE_IDX) + 21, 1] = 3.0
    assert all(seg.update(i * 100, rest) is None for i in range(20))
    assert framing_hint(F.Landmarks(), 120) == "no_person"
    assert framing_hint(F.Landmarks(pose=pose()), 10) == "too_dark"
    assert framing_hint(F.Landmarks(pose=pose()), 120) == "ok"
