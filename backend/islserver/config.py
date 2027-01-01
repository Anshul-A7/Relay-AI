from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: Path = ROOT / ".env") -> None:
    if path.is_file():
        for line in path.read_text("utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.lstrip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"'))


def _path(name: str, default: str) -> Path:
    p = Path(os.environ.get(name) or default)
    return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8000
    model_dir: Path = ROOT / "models/current"
    perception_model: Path = ROOT / "models/perception/holistic_landmarker.task"
    data_root: Path = ROOT / "data"
    web_dir: Path = ROOT / "frontend/out"
    phrases: Path = ROOT / "config/sentences.json"
    device: str = "auto"
    allowed_origins: tuple[str, ...] = field(default_factory=tuple)
    access_token: str = ""
    max_sessions: int = 4
    max_frame_bytes: int = 512_000
    max_upload_bytes: int = 50_000_000
    idle_timeout_s: float = 60.0
    enable_recording: bool = False
    segmenter: str = "v1"  # "v1" (rollback) | "v2" (hysteresis + hold preservation + trimming)
    supabase_url: str = ""
    supabase_key: str = ""  # publishable (or legacy anon) key: public by design

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        env = os.environ.get
        return cls(
            host=env("ISL_HOST") or "127.0.0.1",
            port=int(env("PORT") or env("ISL_PORT") or 8000),
            model_dir=_path("ISL_MODEL_DIR", "models/current"),
            data_root=_path("ISL_DATA_ROOT", "data"),
            device=env("ISL_DEVICE") or "auto",
            allowed_origins=tuple(o.strip().rstrip("/") for o in (env("ISL_ALLOWED_ORIGINS") or "").split(",") if o.strip()),
            access_token=env("ISL_ACCESS_TOKEN") or "",
            max_sessions=int(env("ISL_MAX_SESSIONS") or 4),
            enable_recording=env("ISL_ENABLE_RECORDING") == "1",
            segmenter=(env("ISL_SEGMENTER") or "v1").lower(),
            supabase_url=(env("SUPABASE_URL") or "").rstrip("/"),
            supabase_key=env("SUPABASE_PUBLISHABLE_KEY") or env("SUPABASE_ANON_KEY") or "",
        )
