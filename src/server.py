"""Hardened FastAPI backend for Helpify — Multilingual Emergency Voice Alert System."""
from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import tempfile
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import unquote, urlparse

import joblib
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from audio_utils import (
    SAMPLE_RATE,
    SUPPORTED_AUDIO,
    analyze_voice_activity,
    extract_active_speech,
    prepare_waveform,
    read_raw_waveform,
    read_wav_bytes,
    validate_audio_magic,
)
from train import get_label_metadata, is_background_label
from wavlm_engine import load_wavlm_engine

logger = logging.getLogger("helpify")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models" / "sos_wavlm"
WEB_DIR = PROJECT_ROOT / "web"
LOGS_FILE = PROJECT_ROOT / "logs" / "sos_detections.json"

PROJECT_TITLE = "Helpify — Multilingual Emergency Voice Alert System"
ALLOWED_CLASSES = frozenset({
    "English_SOS",
    "Hindi_SOS",
    "Kannada_SOS",
    "Marathi_SOS",
    "Normal_Background",
})
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]", "testclient", "testserver"}
IS_HF_SPACE = bool(os.environ.get("SPACE_HOST", "").strip())
for _env_key in ("SPACE_HOST", "RENDER_EXTERNAL_HOSTNAME", "RAILWAY_PUBLIC_DOMAIN", "KOYEB_PUBLIC_DOMAIN"):
    _val = (os.environ.get(_env_key) or "").strip().lower()
    if _val:
        ALLOWED_HOSTS.add(_val.split(":", 1)[0])
for _extra in (os.environ.get("HELPIFY_ALLOWED_HOSTS") or "").split(","):
    _host = _extra.strip().lower().split(":", 1)[0]
    if _host:
        ALLOWED_HOSTS.add(_host)
SAFE_DEMO_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.wav$")
SAFE_TEXT_STRIP_RE = re.compile(r"[\x00-\x1f\x7f<>\"'&;\\/`]")

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB max for uploaded audio files
MAX_LIVE_BYTES = 1 * 1024 * 1024    # 1 MB max for 2-second live mic window
CSRF_COOKIE_NAME = "helpify_csrf"
CSRF_HEADER_NAME = "X-CSRF-Token"
CSRF_SECRET = secrets.token_bytes(32)


def _generate_csrf_token() -> str:
    nonce = secrets.token_urlsafe(24)
    sig = hmac.new(CSRF_SECRET, nonce.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{nonce}.{sig}"


def _verify_csrf_token(token: str | None) -> bool:
    if not token or "." not in token or len(token) > 160:
        return False
    nonce, _, sig = token.partition(".")
    if not nonce or not sig:
        return False
    expected = hmac.new(CSRF_SECRET, nonce.encode("ascii"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected)


def _set_csrf_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=token,
        httponly=False,  # Readable by same-origin JS for double-submit header
        samesite="none" if IS_HF_SPACE else "strict",
        secure=IS_HF_SPACE,
        path="/",
    )


def _sanitize_display_text(value: str | None, max_len: int = 80, fallback: str = "") -> str:
    if not value:
        return fallback
    cleaned = SAFE_TEXT_STRIP_RE.sub("", str(value)).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:max_len] if cleaned else fallback


def _sanitize_filename(filename: str | None) -> str:
    base = Path(str(filename or "clip.wav").replace("\\", "/")).name
    cleaned = re.sub(r"[^A-Za-z0-9_.\- ()]", "_", base).strip(" .")
    if not cleaned:
        return "clip.wav"
    return cleaned[:80]


def _validate_unit_float(value: float, name: str, lo: float, hi: float) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < lo or value > hi:
        raise HTTPException(status_code=400, detail=f"Invalid {name} parameter.")
    return float(value)


def _is_render_internal_health_host(raw_path: str, hostname: str) -> bool:
    if raw_path != "/healthz" or not os.environ.get("RENDER"):
        return False
    try:
        ip = ipaddress.ip_address(hostname)
        return ip.is_private or ip.is_loopback
    except ValueError:
        return False


def _extract_hostname(host_header: str) -> str:
    host = host_header.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        return host[1:end] if end != -1 else host
    return host.split(":", 1)[0]


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent), delete=False, suffix=".tmp") as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


async def _read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail="Uploaded audio exceeds allowed size limit.")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio payload is empty.")
    return data


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by (client_ip, bucket)."""

    def __init__(self, max_clients: int = 4096):
        self.lock = threading.Lock()
        self.buckets: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self.max_clients = max_clients

    def allow(self, client_ip: str, bucket: str, limit: int, window_sec: float = 60.0) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - window_sec
        with self.lock:
            if len(self.buckets) > self.max_clients:
                # Prune stale keys to prevent memory exhaustion under flood
                stale = [k for k, dq in self.buckets.items() if not dq or dq[-1] < cutoff]
                for k in stale:
                    del self.buckets[k]
                if len(self.buckets) > self.max_clients:
                    return False, int(window_sec)

            dq = self.buckets[(client_ip, bucket)]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(math.ceil(dq[0] + window_sec - now)))
                return False, retry_after
            dq.append(now)
            return True, 0


class HelpifyState:
    def __init__(self):
        self.lock = threading.RLock()
        self.engine = None
        self.bundle: dict | None = None
        self.last_logged_sos_time = 0.0
        self.last_logged_sos_label = ""
        LOGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        if not LOGS_FILE.exists():
            _atomic_write_json(LOGS_FILE, [])

    def initialize(self):
        with self.lock:
            if self.engine is None:
                self.engine = load_wavlm_engine()
            self.reload_classifier()
            gc.collect()

    def reload_classifier(self):
        with self.lock:
            clf_path = MODEL_DIR / "audio_classifier.joblib"
            if clf_path.exists():
                self.bundle = joblib.load(clf_path)

    def read_logs(self) -> list[dict]:
        with self.lock:
            try:
                raw = json.loads(LOGS_FILE.read_text(encoding="utf-8"))
                if not isinstance(raw, list):
                    return []
                sanitized: list[dict] = []
                for item in raw[:200]:
                    if not isinstance(item, dict):
                        continue
                    conf = item.get("confidence", 0.0)
                    dur = item.get("duration_sec", 0.0)
                    sanitized.append({
                        "id": _sanitize_display_text(str(item.get("id", "")), 16, "00000000"),
                        "timestamp": _sanitize_display_text(str(item.get("timestamp", "")), 32, ""),
                        "label": _sanitize_display_text(str(item.get("label", "")), 32, ""),
                        "language": _sanitize_display_text(str(item.get("language", "")), 32, ""),
                        "native_name": _sanitize_display_text(str(item.get("native_name", "")), 32, ""),
                        "confidence": round(float(conf), 4) if isinstance(conf, (int, float)) and math.isfinite(conf) else 0.0,
                        "source": _sanitize_display_text(str(item.get("source", "")), 40, "Audio"),
                        "filename": _sanitize_filename(str(item.get("filename", "clip.wav"))),
                        "duration_sec": round(float(dur), 2) if isinstance(dur, (int, float)) and math.isfinite(dur) else 0.0,
                    })
                return sanitized
            except Exception:
                return []

    def append_log(self, entry: dict, dedup_seconds: float = 0.0) -> bool:
        with self.lock:
            now = time.time()
            if (
                dedup_seconds > 0
                and entry.get("label") == self.last_logged_sos_label
                and (now - self.last_logged_sos_time) < dedup_seconds
            ):
                return False
            self.last_logged_sos_time = now
            self.last_logged_sos_label = str(entry.get("label", ""))
            logs = self.read_logs()
            logs.insert(0, entry)
            logs = logs[:200]
            _atomic_write_json(LOGS_FILE, logs)
            return True

    def clear_logs(self):
        with self.lock:
            _atomic_write_json(LOGS_FILE, [])
            self.last_logged_sos_time = 0.0
            self.last_logged_sos_label = ""


state = HelpifyState()
rate_limiter = SlidingWindowRateLimiter()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.initialize()
    yield


app = FastAPI(
    title=PROJECT_TITLE,
    version="2.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def _unhandled_exception_handler(_request: Request, exc: Exception):
    logger.error("Unhandled error: %s", type(exc).__name__)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


@app.middleware("http")
async def security_guard_middleware(request: Request, call_next):
    # 1. Block path traversal patterns or hidden dotfiles in URL path (raw or URL-decoded)
    raw_path = request.url.path
    decoded_path = unquote(raw_path)
    raw_bytes_path = request.scope.get("raw_path", b"").decode("latin-1", errors="ignore")
    for candidate in (raw_path, decoded_path, raw_bytes_path):
        if ".." in candidate or "/." in candidate or "\\" in candidate or "%2e" in candidate.lower() or "%5c" in candidate.lower():
            return JSONResponse(status_code=404, content={"detail": "Not found."})

    # 2. Trusted Host check (prevents DNS rebinding attacks)
    host_header = request.headers.get("host", "")
    hostname = _extract_hostname(host_header)
    if hostname not in ALLOWED_HOSTS and not _is_render_internal_health_host(raw_path, hostname):
        return JSONResponse(status_code=400, content={"detail": "Invalid Host header."})

    # 3. Rate limiting on API routes
    client_ip = request.client.host if request.client and request.client.host else "local"
    if raw_path.startswith("/api/"):
        if raw_path == "/api/predict":
            allowed, retry = rate_limiter.allow(client_ip, "predict", limit=30, window_sec=60.0)
        elif raw_path == "/api/predict-live":
            allowed, retry = rate_limiter.allow(client_ip, "predict_live", limit=120, window_sec=60.0)
        elif raw_path == "/api/logs" and request.method == "DELETE":
            allowed, retry = rate_limiter.allow(client_ip, "delete_logs", limit=10, window_sec=60.0)
        else:
            allowed, retry = rate_limiter.allow(client_ip, "api_general", limit=180, window_sec=60.0)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many requests. Please slow down."},
                headers={"Retry-After": str(retry)},
            )

    # 4. CSRF, Origin, Referer & Fetch-Metadata checks for all state-changing HTTP methods
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if fetch_site and fetch_site not in {"same-origin", "same-site", "none"}:
            return JSONResponse(status_code=403, content={"detail": "Cross-site request blocked."})

        origin = request.headers.get("origin")
        if origin is not None:
            if origin.strip().lower() == "null":
                return JSONResponse(status_code=403, content={"detail": "Null origin blocked."})
            parsed_origin = urlparse(origin)
            origin_host = (parsed_origin.hostname or "").lower()
            if origin_host not in ALLOWED_HOSTS or parsed_origin.scheme not in {"http", "https"}:
                return JSONResponse(status_code=403, content={"detail": "Cross-origin request blocked."})
        else:
            referer = request.headers.get("referer")
            if referer:
                parsed_ref = urlparse(referer)
                ref_host = (parsed_ref.hostname or "").lower()
                if ref_host not in ALLOWED_HOSTS or parsed_ref.scheme not in {"http", "https"}:
                    return JSONResponse(status_code=403, content={"detail": "Invalid referer origin."})

        cookie_token = request.cookies.get(CSRF_COOKIE_NAME)
        header_token = request.headers.get(CSRF_HEADER_NAME)
        if (
            not cookie_token
            or not header_token
            or not hmac.compare_digest(cookie_token, header_token)
            or not _verify_csrf_token(header_token)
        ):
            return JSONResponse(status_code=403, content={"detail": "Missing or invalid CSRF token."})

    response = await call_next(request)

    # 5. Strict HTTP Security Headers on every response
    frame_policy = (
        "frame-ancestors 'self' https://huggingface.co https://*.huggingface.co"
        if IS_HF_SPACE
        else "frame-ancestors 'none'"
    )
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self'; "
        "img-src 'self' data:; "
        "media-src 'self' blob:; "
        "connect-src 'self'; "
        "font-src 'self'; "
        "object-src 'none'; "
        "base-uri 'self'; "
        f"{frame_policy}; "
        "form-action 'self'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    if not IS_HF_SPACE:
        response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "0"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = (
        "microphone=(self), camera=(), geolocation=(), payment=(), usb=(), magnetometer=(), gyroscope=()"
    )
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["X-Permitted-Cross-Domain-Policies"] = "none"
    if raw_path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"

    return response


def _waveform_envelope(audio: np.ndarray, bins: int = 72) -> list[float]:
    if audio.size == 0:
        return [0.0] * bins
    chunks = np.array_split(np.abs(audio), bins)
    vals = [float(np.max(c)) if c.size else 0.0 for c in chunks]
    peak = max(vals) if vals else 0.0
    if peak > 1e-6:
        vals = [round(v / peak, 4) for v in vals]
    return vals


def _classify_waveform(
    raw_audio: np.ndarray,
    threshold: float = 0.45,
    min_margin: float = 0.08,
    silence_gate: float = 0.0,
    use_vad: bool = False,
    max_bg_prob: float = 1.0,
) -> dict:
    if state.bundle is None or state.engine is None:
        state.initialize()
    if state.bundle is None:
        raise HTTPException(status_code=503, detail="Classifier model is not available.")

    t0 = time.perf_counter()
    vad = analyze_voice_activity(raw_audio, SAMPLE_RATE)
    rms = vad["rms"]
    duration_sec = round(float(raw_audio.size) / SAMPLE_RATE, 2)
    labels: list[str] = list(state.bundle["labels"])
    bg_label = next((lbl for lbl in labels if is_background_label(lbl)), "Normal_Background")

    if (silence_gate > 0.0 and rms < silence_gate) or (use_vad and not vad["has_speech"]):
        probs_map = {lbl: (1.0 if lbl == bg_label else 0.0) for lbl in labels}
        meta = get_label_metadata(bg_label)
        return {
            "sos_detected": False,
            "silent": True,
            "label": bg_label,
            "language": meta["language"],
            "native_name": meta["native_name"],
            "code": meta["code"],
            "confidence": 1.0,
            "margin": 1.0,
            "rms": round(rms, 5),
            "duration_sec": duration_sec,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "probabilities": probs_map,
            "envelope": _waveform_envelope(raw_audio),
        }

    active_audio = extract_active_speech(raw_audio, SAMPLE_RATE) if use_vad else raw_audio
    prepared = prepare_waveform(active_audio, SAMPLE_RATE)
    with state.lock:
        engine = state.engine
        bundle = state.bundle
    embedding = engine.encode_waveforms([prepared])[0]
    scaler = bundle["scaler"]
    classifier = bundle["classifier"]
    raw_scores = classifier.predict_proba(scaler.transform([embedding]))[0]

    best_idx = int(np.argmax(raw_scores))
    best_label = labels[best_idx]
    best_score = float(raw_scores[best_idx])
    runner_up = float(np.partition(raw_scores, -2)[-2]) if len(raw_scores) > 1 else 0.0
    class_margin = best_score - runner_up
    bg_score = float(raw_scores[labels.index(bg_label)]) if bg_label in labels else 0.0

    sos_total_prob = float(
        sum(float(s) for lbl, s in zip(labels, raw_scores) if not is_background_label(lbl))
    )
    sos_vs_bg_margin = sos_total_prob - bg_score
    margin = sos_vs_bg_margin if use_vad else max(class_margin, sos_vs_bg_margin)

    meta = get_label_metadata(best_label)
    is_sos_class = not is_background_label(best_label)
    sos_detected = bool(
        is_sos_class
        and sos_total_prob >= threshold
        and best_score >= 0.35
        and sos_vs_bg_margin >= min_margin
        and bg_score <= max_bg_prob
    )

    probs_map = {lbl: round(float(s), 4) for lbl, s in zip(labels, raw_scores)}
    return {
        "sos_detected": sos_detected,
        "silent": False,
        "label": best_label,
        "language": meta["language"],
        "native_name": meta["native_name"],
        "code": meta["code"],
        "badge_color": meta["badge_color"],
        "confidence": round(best_score, 4),
        "sos_total_probability": round(sos_total_prob, 4),
        "margin": round(margin, 4),
        "rms": round(rms, 5),
        "duration_sec": duration_sec,
        "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "probabilities": probs_map,
        "envelope": _waveform_envelope(raw_audio),
    }


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "model_loaded": state.bundle is not None,
        "engine_ready": state.engine is not None,
    }


@app.get("/api/csrf-token")
def api_csrf_token(request: Request):
    existing = request.cookies.get(CSRF_COOKIE_NAME)
    token = existing if _verify_csrf_token(existing) else _generate_csrf_token()
    resp = JSONResponse({"csrf_token": token})
    _set_csrf_cookie(resp, token)
    return resp


@app.get("/api/status")
def api_status():
    if state.engine is None or state.bundle is None:
        try:
            state.initialize()
        except Exception:
            pass
    labels = list(state.bundle["labels"]) if state.bundle else [
        "English_SOS", "Hindi_SOS", "Kannada_SOS", "Marathi_SOS", "Normal_Background"
    ]
    return {
        "project": PROJECT_TITLE,
        "model_loaded": state.bundle is not None,
        "engine_ready": state.engine is not None and state.bundle is not None,
        "classes": labels,
        "class_metadata": {lbl: get_label_metadata(lbl) for lbl in labels},
    }


@app.post("/api/predict")
async def api_predict(
    file: UploadFile = File(...),
    threshold: float = Form(0.45),
    source: str = Form("Uploaded Audio"),
):
    safe_threshold = _validate_unit_float(threshold, "threshold", 0.10, 0.99)
    safe_source = _sanitize_display_text(source, max_len=40, fallback="Uploaded Audio")
    safe_filename = _sanitize_filename(file.filename)
    suffix = Path(safe_filename).suffix.lower()
    if suffix not in SUPPORTED_AUDIO:
        raise HTTPException(status_code=400, detail="Unsupported audio file format.")

    content = await _read_upload_limited(file, MAX_UPLOAD_BYTES)

    try:
        validated_suffix = validate_audio_magic(content, suffix)
        if validated_suffix == ".wav":
            audio = await asyncio.to_thread(read_wav_bytes, content, SAMPLE_RATE, ".wav")
        else:
            def _decode_non_wav():
                with tempfile.NamedTemporaryFile(suffix=validated_suffix, delete=False) as tmp:
                    tmp.write(content)
                    tmp_path = Path(tmp.name)
                try:
                    return read_raw_waveform(tmp_path, sample_rate=SAMPLE_RATE)
                finally:
                    tmp_path.unlink(missing_ok=True)
            audio = await asyncio.to_thread(_decode_non_wav)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Unable to decode uploaded audio file.") from exc

    result = await asyncio.to_thread(
        _classify_waveform,
        audio,
        safe_threshold,
        0.05,
        0.0,
    )
    result["filename"] = safe_filename
    result["source"] = safe_source

    if result["sos_detected"]:
        entry = {
            "id": uuid.uuid4().hex[:8],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "label": result["label"],
            "language": result["language"],
            "native_name": result["native_name"],
            "confidence": result["confidence"],
            "source": safe_source,
            "filename": safe_filename,
            "duration_sec": result["duration_sec"],
        }
        state.append_log(entry, dedup_seconds=0.0)
        result["logged_incident"] = entry

    return result


@app.post("/api/predict-live")
async def api_predict_live(
    file: UploadFile = File(...),
    threshold: float = Form(0.55),
    min_margin: float = Form(0.12),
    confirm_log: bool = Form(False),
):
    safe_threshold = _validate_unit_float(threshold, "threshold", 0.10, 0.99)
    safe_margin = _validate_unit_float(min_margin, "min_margin", 0.0, 0.50)

    content = await _read_upload_limited(file, MAX_LIVE_BYTES)
    try:
        audio = await asyncio.to_thread(read_wav_bytes, content, SAMPLE_RATE, ".wav")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid live audio stream.") from exc

    result = await asyncio.to_thread(
        _classify_waveform,
        audio,
        safe_threshold,
        safe_margin,
        0.003,
        True,
        0.45,
    )
    result["source"] = "Live Microphone"

    if result["sos_detected"] and confirm_log:
        entry = {
            "id": uuid.uuid4().hex[:8],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "label": result["label"],
            "language": result["language"],
            "native_name": result["native_name"],
            "confidence": result["confidence"],
            "source": "Live Microphone",
            "filename": "mic_stream_2s.wav",
            "duration_sec": result["duration_sec"],
        }
        if state.append_log(entry, dedup_seconds=4.5):
            result["logged_incident"] = entry

    return result


@app.get("/api/demo-samples")
def api_demo_samples():
    """Return representative sample audio files from each allowed class for 1-click testing."""
    demos = []
    if not DATA_DIR.exists():
        return {"samples": demos}
    for cls_dir in sorted(DATA_DIR.iterdir()):
        if not cls_dir.is_dir() or cls_dir.name not in ALLOWED_CLASSES:
            continue
        candidates = (
            sorted(cls_dir.glob("seed_clean_*.wav"))
            or sorted(cls_dir.glob("real_*.wav"))
            or sorted(cls_dir.glob("*.wav"))
        )
        if candidates:
            pick = candidates[0]
            meta = get_label_metadata(cls_dir.name)
            demos.append({
                "class_name": cls_dir.name,
                "language": meta["language"],
                "native_name": meta["native_name"],
                "is_sos": meta["is_sos"],
                "filename": pick.name,
                "url": f"/api/demo-audio/{cls_dir.name}/{pick.name}",
            })
    return {"samples": demos}


@app.get("/api/demo-audio/{class_name}/{filename}")
def api_demo_audio(class_name: str, filename: str):
    if class_name not in ALLOWED_CLASSES or not SAFE_DEMO_FILENAME_RE.fullmatch(filename):
        raise HTTPException(status_code=404, detail="Sample clip not found.")
    data_root = DATA_DIR.resolve()
    target = (data_root / class_name / filename).resolve()
    if not target.is_relative_to(data_root) or target.is_symlink() or not target.is_file():
        raise HTTPException(status_code=404, detail="Sample clip not found.")
    return FileResponse(str(target), media_type="audio/wav")


@app.get("/api/logs")
def api_get_logs():
    return {"logs": state.read_logs()}


@app.delete("/api/logs")
def api_clear_logs():
    state.clear_logs()
    return {"status": "cleared", "logs": []}


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _serve_html_with_csrf(request: Request, file_path: Path) -> Response:
    if not file_path.is_file():
        return JSONResponse({"message": "Helpify API running. Web UI files missing."}, status_code=404)
    resp = FileResponse(str(file_path), media_type="text/html", headers={"Cache-Control": "no-cache"})
    existing = request.cookies.get(CSRF_COOKIE_NAME)
    token = existing if _verify_csrf_token(existing) else _generate_csrf_token()
    _set_csrf_cookie(resp, token)
    return resp


@app.get("/")
def serve_index(request: Request):
    return _serve_html_with_csrf(request, WEB_DIR / "index.html")


@app.get("/about")
def serve_about(request: Request):
    return _serve_html_with_csrf(request, WEB_DIR / "about.html")


@app.get("/favicon.ico")
def serve_favicon():
    return Response(status_code=204)


def main():
    default_host = "0.0.0.0" if (os.environ.get("PORT") or IS_HF_SPACE) else "127.0.0.1"
    default_port = int(os.environ.get("PORT", "7860" if IS_HF_SPACE else "8080"))
    parser = argparse.ArgumentParser(description="Start the Helpify Web Dashboard & API server.")
    parser.add_argument("--host", default=default_host)
    parser.add_argument("--port", type=int, default=default_port)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1", "0.0.0.0", "::"}:
        ALLOWED_HOSTS.add(_extract_hostname(args.host))
    print(f"\n  Helpify Dashboard ready at: http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", server_header=False)


if __name__ == "__main__":
    main()
