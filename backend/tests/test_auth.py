"""Auth enforcement. The Supabase lookup is replaced by a FAKE that knows two tokens."""
import pytest
from fastapi.testclient import TestClient

from islserver import app as app_module
from islserver.auth import SupabaseAuth
from islserver.config import Settings

from .test_server import FakePerception

VIDEO = b"\x1aE\xdf\xa3fake-webm"


@pytest.fixture
def client(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setattr(SupabaseAuth, "user_id", lambda self, t: {"ana": "u1", "bo": "u2"}.get(t or ""))
    settings = Settings(data_root=tmp_path, web_dir=tmp_path / "none", model_dir=tmp_path / "none",
                        enable_recording=True, supabase_url="http://supabase.invalid", supabase_key="pk")
    return TestClient(app_module.create_app(settings, FakePerception))


def test_config_exposes_only_public_values(client) -> None:
    assert client.get("/api/config").json() == {"auth": True, "supabaseUrl": "http://supabase.invalid", "supabaseKey": "pk"}


@pytest.mark.parametrize("jwt,kind", [(None, "error"), ("forged", "error"), ("ana", "ready")])
def test_camera_session_needs_a_valid_token(client, jwt, kind) -> None:
    with client.websocket_connect("/ws/interpret") as ws:
        ws.send_json({"type": "start", "protocol": 1, "jwt": jwt})
        assert ws.receive_json()["type"] == kind


def test_each_user_sees_only_their_clips(client) -> None:
    as_ = lambda who: {"authorization": f"Bearer {who}"}  # noqa: E731
    url = "/api/recordings?consent=true&text=hi&signer=s1"
    assert client.post(url, content=VIDEO).status_code == 401
    rid = client.post(url, content=VIDEO, headers=as_("ana")).json()["id"]
    assert client.get("/api/recordings", headers=as_("bo")).json() == []
    assert client.delete(f"/api/recordings/{rid}", headers=as_("bo")).status_code == 404
    assert client.delete(f"/api/recordings/{rid}", headers=as_("ana")).status_code == 200


def test_half_configured_accounts_fail_loudly(tmp_path) -> None:
    with pytest.raises(ValueError):
        app_module.create_app(Settings(data_root=tmp_path, supabase_url="http://x"), FakePerception)


def test_unreachable_supabase_rejects() -> None:
    assert SupabaseAuth("http://127.0.0.1:9", "k").user_id("token") is None
