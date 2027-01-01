"""FastAPI application: health/model API, streaming WebSocket, recordings, static website."""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from islml.features import FEATURE_SCHEMA
from islml.perception import HolisticPerception
from islml.runtime import Interpreter

from .auth import SupabaseAuth
from .composer import SentenceBuilder, load_phrases
from .config import Settings
from .protocol import PROTOCOL, Control, Frame, TranscriptEvent, parse_frame
from .recordings import RecordingStore
from .session import Job, Perception, SignerSession

log = logging.getLogger("islserver")


class ModelSelect(BaseModel):
    id: str


def _model_slots(settings: Settings) -> list[dict[str, Any]]:
    models_root = settings.model_dir.parent
    return [
        {
            "id": "experimental",
            "displayName": "Relay Sign-1",
            "tag": "Experimental",
            "description": "Focused 30-sign everyday demo model for fast, high-precision live testing.",
            "dir": models_root / "current",
            "selectable": True,
        },
        {
            "id": "lite",
            "displayName": "Relay Sign-1",
            "tag": "Lite",
            "description": "Full 262-sign INCLUDE vocabulary landmark model trained from random weights.",
            "dir": models_root / "full",
            "selectable": True,
        },
        {
            "id": "v2_geom",
            "displayName": "Relay Sign-1",
            "tag": "v2 Geometry",
            "description": "Upgraded 30-sign isl-mc-v2 geometry model (bone vectors, joint angles, T=0.869, thr=0.786, ECE 0.044).",
            "dir": models_root / "experiments/isolated_v2/v2_geom_s0",
            "selectable": True,
        },
        {
            "id": "v1_bal",
            "displayName": "Relay Sign-1",
            "tag": "v1 Balanced",
            "description": "Class-balanced 30-sign isl-mc-v1 candidate (seed 2, Macro-F1 94.1%, Balanced Acc 94.9%).",
            "dir": models_root / "experiments/isolated_v2/v1_bal_s2",
            "selectable": True,
        },
        {
            "id": "rmcii_v2",
            "displayName": "Relay RMCII v2",
            "tag": "Sentence Pilot",
            "description": "Continuous 543-pt pose -> FLAN-T5-small pilot (0.52% GloSL, BLEU 0.27, non-commercial). Not live webcam-compatible yet.",
            "dir": models_root / "experiments/relay_final/rmcii_glosl_flant5_small_v2",
            "selectable": False,
        },
        {
            "id": "rmcii_multimodal",
            "displayName": "Relay RMCII Multimodal",
            "tag": "RGB + Pose + T5",
            "description": "End-to-end DINOv2 + landmark-grounded holistic pose + Temporal Conformer + FLAN-T5-base continuous translator (iSign, non-commercial).",
            "dir": Path(os.environ["ISL_RMCII_MODEL_DIR"]) if os.environ.get("ISL_RMCII_MODEL_DIR") else (models_root / "experiments/rmcii_multimodal/active"),
            "selectable": True,
            "kind": "rmcii_multimodal",
        },
    ]


def _download_atomic(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=180) as resp, tmp.open("wb") as out:
        while chunk := resp.read(1 << 16):
            out.write(chunk)
    tmp.replace(dest)


def _bootstrap_release_models(settings: Settings) -> None:
    """Download packaged ONNX models from ISL_MODEL_RELEASE_BASE if not bundled locally."""
    base = (os.environ.get("ISL_MODEL_RELEASE_BASE") or "").strip().rstrip("/")
    if not base:
        return
    models_root = settings.model_dir.parent
    specs = [
        (models_root / "current", "experimental"),
        (models_root / "full", "lite"),
    ]
    for folder, prefix in specs:
        mfile = folder / "manifest.json"
        ofile = folder / "model.onnx"
        if mfile.is_file() and ofile.is_file():
            continue
        try:
            log.info("Downloading %s model assets from release...", prefix)
            _download_atomic(f"{base}/{prefix}.manifest.json", mfile)
            _download_atomic(f"{base}/{prefix}.onnx", ofile)
        except Exception as exc:
            log.warning("Could not fetch optional %s release model: %s", prefix, exc)


def _load_model_dir(model_dir: Path, device: str) -> tuple[Any, str]:
    if not (model_dir / "manifest.json").is_file():
        return None, "No trained sign model is installed."
    try:
        return Interpreter(model_dir, device), ""
    except Exception as exc:  # the server must still start and explain why
        log.exception("model failed to load from %s", model_dir)
        return None, f"Model rejected: {exc}"


def _load_model(settings: Settings) -> tuple[Any, str]:
    return _load_model_dir(settings.model_dir, settings.device)


def create_app(settings: Settings | None = None, perception_factory: Callable[[], Perception] | None = None,
               interpreter: Any = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="Relay", docs_url="/api/docs", openapi_url="/api/openapi.json")
    if settings.allowed_origins:  # website hosted separately from this service
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.allowed_origins),
                           allow_methods=["GET", "POST", "DELETE"],
                           allow_headers=["content-type", "x-access-token", "authorization"])
    factory = perception_factory or (lambda: HolisticPerception(settings.perception_model))
    perception_ready = perception_factory is not None or settings.perception_model.is_file()
    _bootstrap_release_models(settings)
    slots = _model_slots(settings)
    active_model_id = next(
        (s["id"] for s in slots if s["dir"].resolve() == settings.model_dir.resolve()),
        "experimental",
    )
    model, model_problem = (interpreter, "") if interpreter else _load_model(settings)
    model_lock = asyncio.Lock()
    store = RecordingStore(settings.data_root)
    phrases = load_phrases(settings.phrases)
    active: set[str] = set()
    accounts = (SupabaseAuth(settings.supabase_url, settings.supabase_key)
                if settings.supabase_url and settings.supabase_key else None)
    if bool(settings.supabase_url) != bool(settings.supabase_key):
        raise ValueError("set both SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY, or neither")

    def authorised(token: str | None) -> bool:
        return not settings.access_token or hmac.compare_digest(token or "", settings.access_token)

    def origin_ok(origin: str | None, host: str | None) -> bool:
        if not origin:
            return True  # non-browser client
        return origin.rstrip("/") in settings.allowed_origins or urlsplit(origin).netloc == host

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "perception": perception_ready, "model": model is not None,
                "sessions": len(active), "protocol": PROTOCOL, "recording": settings.enable_recording,
                "tokenRequired": bool(settings.access_token)}

    @app.get("/api/config")
    def public_config() -> dict[str, Any]:
        """Read by the website at run time, so one build works with any Supabase project."""
        return {"auth": accounts is not None, "supabaseUrl": settings.supabase_url if accounts else "",
                "supabaseKey": settings.supabase_key if accounts else ""}

    def _active_slot() -> dict[str, Any]:
        return next((s for s in slots if s["id"] == active_model_id), slots[0])

    @app.get("/api/model")
    def model_info() -> dict[str, Any]:
        slot = _active_slot()
        if model is None:
            return {"installed": False, "id": slot["id"], "displayName": slot["displayName"],
                    "tag": slot["tag"], "reason": model_problem, "featureSchema": FEATURE_SCHEMA}
        keys = ("name", "version", "lane", "featureSchema", "capabilities", "threshold", "languages",
                "metrics", "evaluation")
        return {"installed": True, "id": slot["id"], "displayName": slot["displayName"], "tag": slot["tag"],
                **{k: model.manifest.get(k) for k in keys},
                "labels": model.manifest.get("labels", []), "device": str(model.device)}

    @app.get("/api/models")
    def list_models() -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for s in slots:
            mfile = s["dir"] / "manifest.json"
            if s.get("kind") == "rmcii_multimodal":
                ready = mfile.is_file() and (s["dir"] / "model.pt").is_file() and (s["dir"] / "config.json").is_file()
                if ready:
                    try:
                        data = json.loads(mfile.read_text("utf-8"))
                        items.append({
                            "id": s["id"],
                            "displayName": s["displayName"],
                            "tag": s["tag"],
                            "description": s["description"],
                            "installed": True,
                            "active": False,
                            "name": data.get("name"),
                            "version": data.get("version", "rmcii-mm-v1"),
                            "labelCount": data.get("word_vocab_size", 0),
                            "metrics": {"dev": data.get("metrics_dev", {})},
                            "capabilities": {"videoUploadTranslation": True, "continuousTranslation": True},
                        })
                        continue
                    except Exception:
                        log.exception("failed to read rmcii multimodal manifest in %s", s["dir"])
                items.append({
                    "id": s["id"],
                    "displayName": s["displayName"],
                    "tag": s["tag"],
                    "description": s["description"],
                    "installed": False,
                    "active": False,
                })
                continue
            if mfile.is_file():
                try:
                    data = json.loads(mfile.read_text("utf-8"))
                    metrics = data.get("metrics")
                    if metrics is None:
                        ev_file = s["dir"] / "eval_report.json"
                        if ev_file.is_file():
                            ev = json.loads(ev_file.read_text("utf-8"))
                            if isinstance(ev.get("test"), dict) and "top1" in ev["test"]:
                                metrics = {
                                    "test": {
                                        "isolated_top1": ev["test"]["top1"],
                                        "isolated_top5": ev["test"].get("top5", 0.0),
                                        "macro_accuracy": ev["test"].get("balanced_accuracy", 0.0),
                                    }
                                }
                    selectable = bool(s.get("selectable", True))
                    items.append({
                        "id": s["id"],
                        "displayName": s["displayName"],
                        "tag": s["tag"],
                        "description": s["description"],
                        "installed": selectable,
                        "active": selectable and s["id"] == active_model_id and model is not None,
                        "name": data.get("name"),
                        "version": data.get("version", "exp"),
                        "parameters": data.get("parameters") or data.get("parameters_total"),
                        "labelCount": len(data.get("labels", [])),
                        "metrics": metrics,
                        "evaluation": data.get("evaluation"),
                    })
                    continue
                except Exception:
                    log.exception("failed to read manifest in %s", s["dir"])
            items.append({
                "id": s["id"],
                "displayName": s["displayName"],
                "tag": s["tag"],
                "description": s["description"],
                "installed": False,
                "active": False,
            })
        return {"activeId": active_model_id, "models": items}

    @app.post("/api/model/select")
    async def select_model(body: ModelSelect, request: Request) -> dict[str, Any]:
        nonlocal model, model_problem, active_model_id
        if not authorised(request.headers.get("x-access-token")):
            raise HTTPException(401, "Wrong access code")
        if not origin_ok(request.headers.get("origin"), request.headers.get("host")):
            raise HTTPException(403, "Origin not allowed")
        slot = next((s for s in slots if s["id"] == body.id), None)
        if slot is None:
            raise HTTPException(404, "Unknown model id")
        if not slot.get("selectable", True):
            raise HTTPException(400, f"{slot['displayName']} ({slot['tag']}) is an offline research candidate and not live webcam-compatible yet")
        if not (slot["dir"] / "manifest.json").is_file():
            raise HTTPException(404, f"{slot['displayName']} ({slot['tag']}) is not installed")
        async with model_lock:
            new_model, problem = await asyncio.to_thread(_load_model_dir, slot["dir"], settings.device)
            if new_model is None:
                raise HTTPException(500, problem or "Failed to load selected model")
            model = new_model
            model_problem = ""
            active_model_id = slot["id"]
        return model_info()

    def require_recording(request: Request) -> str | None:
        """Returns the signed-in user id (None when accounts are off)."""
        if not settings.enable_recording:
            raise HTTPException(403, "Recording is disabled on this server")
        if not authorised(request.headers.get("x-access-token")):
            raise HTTPException(401, "Wrong access code")
        if not origin_ok(request.headers.get("origin"), request.headers.get("host")):
            raise HTTPException(403, "Origin not allowed")
        if accounts is None:
            return None
        user = accounts.user_id(request.headers.get("authorization", "").removeprefix("Bearer "))
        if user is None:
            raise HTTPException(401, "Sign in again")
        return user

    @app.get("/api/recordings")
    def list_recordings(request: Request) -> list[dict[str, object]]:
        return store.list(require_recording(request))

    @app.post("/api/recordings", status_code=201)
    async def add_recording(request: Request, consent: bool = False, text: str = "", signer: str = "",
                            gloss: str = "") -> dict[str, str]:
        owner = await asyncio.to_thread(require_recording, request)
        if not consent:
            raise HTTPException(400, "Consent is required")
        if not text.strip() or not signer.strip() or max(len(text), len(gloss)) > 500 or len(signer) > 40:
            raise HTTPException(400, "English meaning and signer code are required")
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > settings.max_upload_bytes:
                raise HTTPException(413, "Recording too large")
        try:
            rid = await asyncio.to_thread(store.add, bytes(body), text.strip(), signer.strip(),
                                          [g.strip() for g in gloss.lower().split(",") if g.strip()], owner)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"id": rid}

    @app.delete("/api/recordings/{rid}")
    def delete_recording(rid: str, request: Request) -> dict[str, bool]:
        if not store.delete(rid, require_recording(request)):
            raise HTTPException(404, "No such recording")
        return {"deleted": True}

    video_exts = {".mp4", ".mov", ".webm"}
    rmcii_rt: Any = None
    rmcii_lock = asyncio.Lock()

    @app.post("/api/translate/video")
    async def translate_uploaded_video(request: Request, min_confidence: float = 0.25) -> dict[str, Any]:
        """Translate an uploaded continuous ISL video using the trained RMCII multimodal candidate."""
        nonlocal rmcii_rt
        if not authorised(request.headers.get("x-access-token")):
            raise HTTPException(401, "Wrong access code")
        if not origin_ok(request.headers.get("origin"), request.headers.get("host")):
            raise HTTPException(403, "Origin not allowed")
        mm_slot = next((s for s in slots if s["id"] == "rmcii_multimodal"), None)
        if mm_slot is None or not (mm_slot["dir"] / "model.pt").is_file():
            raise HTTPException(
                503,
                "Trained RMCII multimodal weights are not installed locally yet. "
                "Export the Colab/Kaggle candidate bundle to models/experiments/rmcii_multimodal/active "
                "or set ISL_RMCII_MODEL_DIR.",
            )
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > settings.max_upload_bytes:
                raise HTTPException(413, "Video upload too large")
        if not body:
            raise HTTPException(400, "Empty video upload")
        ctype = (request.headers.get("content-type") or "").lower()
        suffix = ".webm" if "webm" in ctype else (".mov" if "quicktime" in ctype else ".mp4")
        async with rmcii_lock:
            if rmcii_rt is None:
                from .rmcii_runtime import RMCIIMultimodalRuntime
                rmcii_rt = await asyncio.to_thread(RMCIIMultimodalRuntime, mm_slot["dir"], settings.device)
        try:
            perc = await asyncio.to_thread(factory) if perception_ready else None
            return await asyncio.to_thread(
                rmcii_rt.translate_video_bytes, bytes(body), suffix, perc, min_confidence=min_confidence
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    demo_signs_path = settings.phrases.parent / "demo_signs.txt"

    def _optional_user(request: Request) -> str | None:
        if accounts is None:
            return None
        token = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        return accounts.user_id(token) if token else None

    @app.get("/api/signs")
    def list_signs(request: Request) -> dict[str, Any]:
        """Real sign vocabulary, sentence rules, and any locally available reference/recorded clips."""
        owner = _optional_user(request)
        demo_signs = [
            line.strip().lower()
            for line in (demo_signs_path.read_text("utf-8").splitlines() if demo_signs_path.is_file() else [])
            if line.strip() and not line.strip().startswith("#")
        ]
        clips: dict[str, list[dict[str, str]]] = {}
        inc_videos = settings.data_root / "include" / "videos"
        if inc_videos.is_dir():
            for sign_dir in sorted(inc_videos.iterdir()):
                if not sign_dir.is_dir():
                    continue
                label = sign_dir.name.replace("-", " ").strip().lower()
                for f in sorted(sign_dir.iterdir()):
                    if f.is_file() and f.suffix.lower() in video_exts:
                        rel = f"{sign_dir.name}/{f.name}"
                        entry = {"source": "include", "url": f"/api/signs/video/include/{rel}", "label": label}
                        clips.setdefault(label, []).append(entry)
                        break
        # Own Teach Relay clips (scoped to owner when accounts are enabled)
        for rec in store._raw():
            if accounts is not None and (owner is None or rec.owner != owner):
                continue
            fname = Path(rec.video).name
            fpath = settings.data_root / "recordings" / fname
            if not fpath.is_file() or fpath.suffix.lower() not in video_exts:
                continue
            labels = list(rec.gloss or []) or ([rec.text.strip().lower()] if rec.text else [])
            for raw_lbl in labels:
                lbl = " ".join(raw_lbl.lower().split())
                if lbl:
                    entry = {"source": "recording", "url": f"/api/signs/video/recording/{fname}", "label": lbl}
                    clips.setdefault(lbl, []).insert(0, entry)
        return {"demoSigns": demo_signs, "phrases": phrases, "clips": clips}

    @app.get("/api/signs/video/{source}/{rel_path:path}")
    def serve_sign_video(source: str, rel_path: str, request: Request) -> FileResponse:
        if source not in ("include", "recording"):
            raise HTTPException(404, "Unknown video source")
        base = (settings.data_root / ("include/videos" if source == "include" else "recordings")).resolve()
        target = (base / rel_path).resolve()
        if base not in target.parents or not target.is_file() or target.suffix.lower() not in video_exts:
            raise HTTPException(404, "Video not found")
        if source == "recording" and accounts is not None:
            owner = _optional_user(request)
            match = next((r for r in store._raw() if Path(r.video).name == target.name), None)
            if not match or owner is None or match.owner != owner:
                raise HTTPException(401, "Sign in to view this recording")
        return FileResponse(target)

    async def fail(ws: WebSocket, code: str, message: str) -> None:
        await ws.send_json({"type": "error", "code": code, "message": message, "recoverable": False})
        await ws.close(1008)

    @app.websocket("/ws/interpret")
    async def interpret(ws: WebSocket) -> None:
        await ws.accept()
        if not origin_ok(ws.headers.get("origin"), ws.headers.get("host")):
            return await fail(ws, "origin", "This website is not allowed to use this server")
        try:
            hello = Control.model_validate_json(await asyncio.wait_for(ws.receive_text(), 10))
        except (TimeoutError, ValidationError, KeyError, WebSocketDisconnect):
            return await ws.close(1008)
        if hello.type != "start" or hello.protocol != PROTOCOL:
            return await fail(ws, "protocol", "Refresh the page: protocol version mismatch")
        if not authorised(hello.token):
            return await fail(ws, "auth", "Wrong access code. Check Settings.")
        if accounts and await asyncio.to_thread(accounts.user_id, hello.jwt) is None:
            return await fail(ws, "signin", "Please sign in again, then start.")
        if not perception_ready:
            return await fail(ws, "perception_missing", "Vision model missing. Run START.bat again.")
        if len(active) >= settings.max_sessions:
            return await fail(ws, "busy", "The server is full. Try again shortly.")
        sid = uuid.uuid4().hex[:8]
        active.add(sid)
        try:
            await run_session(ws, sid)
        finally:
            active.discard(sid)

    async def run_session(ws: WebSocket, sid: str) -> None:
        perception = await asyncio.to_thread(factory)
        sizes = (model.cfg.body_size, model.cfg.part_size) if model else (160, 112)
        session = SignerSession(perception, sizes, segmenter_mode=settings.segmenter)
        # A sign-by-sign model: each pause ends a sign; a longer rest (or Done) ends the sentence.
        builder = (SentenceBuilder(phrases)
                   if model is not None and model.manifest.get("mode") == "isolated" else None)
        if builder:
            session.partials = False
            if settings.segmenter != "v2":
                # Preserve legacy V1 parameters when rolling back via ISL_SEGMENTER=v1
                session.segmenter.pause_ms, session.segmenter.max_ms = 600, 5000
        last_sign_end = 0.0
        send_lock = asyncio.Lock()
        jobs: set[asyncio.Task[None]] = set()
        finalised: set[int] = set()
        wake = asyncio.Event()
        state: dict[str, Any] = {"frame": None, "controls": [], "closed": False, "dropped": 0, "acked": -1}

        async def send(message: dict[str, Any]) -> None:
            async with send_lock:
                await ws.send_json(message)

        async def finish_sentence() -> None:
            if builder and builder.words:
                number, text, words, confidence, complete = builder.close()
                # Honest contract: phrase-book composition is NOT learned neural translation.
                await send(TranscriptEvent(
                    segmentId=number, final=True, kind="phrasebook" if complete else "signs", status="ok",
                    text=text, signs=words, confidence=confidence, latencyMs=0).model_dump())

        async def infer(job: Job) -> None:
            try:
                if model is None:
                    if job.final:
                        await send(TranscriptEvent(
                            segmentId=job.segment_id, final=True, kind="none", status="unavailable",
                            text="", signs=[], confidence=0, latencyMs=0).model_dump())
                    return
                async with model_lock:
                    if not job.final and job.segment_id in finalised:
                        return
                    try:
                        if isinstance(model, Interpreter):
                            result = await asyncio.to_thread(model.interpret, job.data, truncated=job.truncated)
                        else:
                            result = await asyncio.to_thread(model.interpret, job.data)
                    except Exception:
                        log.exception("session %s inference failed", sid)
                        await send({"type": "error", "code": "inference", "recoverable": True,
                                    "message": "The server could not interpret that phrase"})
                        return
                if not job.final and job.segment_id in finalised:
                    return
                if builder:
                    if result.accepted:
                        added = builder.add(result.text, result.confidence, segment_id=job.segment_id)
                        if added:
                            await send(TranscriptEvent(
                                segmentId=builder.number, final=False, kind="signs", status="ok",
                                text=" ".join(builder.words), signs=builder.words, confidence=result.confidence,
                                latencyMs=result.latency_ms).model_dump())
                    else:
                        reason_note = f" [{result.rejection_reason}]" if result.rejection_reason else ""
                        await send({"type": "error", "code": "retry", "recoverable": True,
                                    "message": f"Not sure about that sign{reason_note} (maybe “{result.text}”). Try it again."})
                    return
                await send(TranscriptEvent(
                    segmentId=job.segment_id, final=job.final, kind=result.kind,
                    status="ok" if result.accepted else "uncertain",
                    text=result.text, signs=result.signs, confidence=result.confidence,
                    latencyMs=result.latency_ms).model_dump())
            except (WebSocketDisconnect, RuntimeError) as exc:
                log.warning("session %s result not delivered: %s", sid, exc)

        def schedule(job: Job | None) -> None:
            if job is None or (not job.final and jobs):
                return
            if job.final:
                finalised.add(job.segment_id)
            task = asyncio.create_task(infer(job))
            jobs.add(task)
            task.add_done_callback(jobs.discard)

        async def receive() -> None:
            try:
                while True:
                    msg = await asyncio.wait_for(ws.receive(), settings.idle_timeout_s)
                    if msg["type"] == "websocket.disconnect":
                        break
                    if (data := msg.get("bytes")) is not None:
                        if len(data) > settings.max_frame_bytes:
                            break
                        frame = parse_frame(data)
                        if state["frame"] is not None:  # latest frame wins: never queue
                            state["dropped"] += 1
                        state["frame"] = frame
                    else:
                        state["controls"].append(Control.model_validate(json.loads(msg["text"])))
                    wake.set()
            except (TimeoutError, ValueError, ValidationError, WebSocketDisconnect):
                pass
            state["closed"] = True
            wake.set()

        reader = asyncio.create_task(receive())
        paused = False
        try:
            await send({"type": "ready", "sessionId": sid, "protocol": PROTOCOL, "model": model is not None,
                        "maxInFlight": 3})
            while True:
                await wake.wait()
                wake.clear()
                controls, state["controls"] = state["controls"], []
                stop = False
                for c in controls:
                    if c.type == "pause":
                        paused = True
                        session.discard()
                    elif c.type == "resume":
                        paused = False
                    elif c.type == "done":
                        messages, job = session.finish()
                        for m in messages:
                            if not builder:
                                await send(m)
                        schedule(job)
                        if builder:
                            await asyncio.gather(*jobs, return_exceptions=True)
                            await finish_sentence()
                    elif c.type == "stop":
                        stop = True
                    elif c.type == "ping":
                        await send({"type": "pong", "t": c.t})
                if stop or state["closed"]:
                    break
                frame: Frame | None = state["frame"]
                state["frame"] = None
                if frame is None:
                    continue
                messages, job = ([], None) if paused else await asyncio.to_thread(session.process, frame)
                if not messages:
                    await send({"type": "ack", "seq": frame.seq})
                for m in messages:
                    if m["type"] == "frame":
                        m["dropped"] = state["dropped"]
                    if not (builder and m["type"] == "segment"):  # sentences, not single signs, are entries
                        await send(m)
                schedule(job)
                if job is not None and job.final:
                    last_sign_end = frame.capture_ms
                if builder and not session.segmenter.signing and not jobs \
                        and builder.due(frame.capture_ms, last_sign_end):
                    await finish_sentence()
        except (WebSocketDisconnect, RuntimeError):
            log.info("session %s closed by client", sid)
        finally:
            reader.cancel()
            for task in jobs:
                task.cancel()
            await asyncio.to_thread(perception.close)
            try:
                await ws.close()
            except (RuntimeError, WebSocketDisconnect):
                pass  # the browser already went away

    web: Path = settings.web_dir
    if web.is_dir():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app
