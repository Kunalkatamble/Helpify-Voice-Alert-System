"""Adversarial security audit test suite for Helpify."""
from __future__ import annotations

import io
import struct
import sys
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402
import server  # noqa: E402


def _make_valid_wav_bytes(duration_sec: float = 0.5, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_samples = int(duration_sec * sr)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x01\x00" * n_samples)
    return buf.getvalue()


def main():
    with TestClient(server.app) as client:
        # 1. Security Headers & No OpenAPI/Swagger Exposure
        r_home = client.get("/")
        assert r_home.status_code == 200
        hdrs = {k.lower(): v for k, v in r_home.headers.items()}
        assert "content-security-policy" in hdrs
        assert "'unsafe-inline'" not in hdrs["content-security-policy"]
        assert hdrs.get("x-content-type-options") == "nosniff"
        assert hdrs.get("x-frame-options") == "DENY"
        assert hdrs.get("referrer-policy") == "no-referrer"
        assert "access-control-allow-origin" not in hdrs

        for hidden_path in (
            "/docs",
            "/redoc",
            "/openapi.json",
            "/api/retrain",
            "/api/record-sample",
            "/reports/confusion_matrix.png",
        ):
            r = client.get(hidden_path)
            assert r.status_code == 404, f"Exposed route {hidden_path}: {r.status_code}"

        # 2. DNS Rebinding / Untrusted Host Attack
        r_host = client.get("/api/status", headers={"Host": "evil.attacker.com:8080"})
        assert r_host.status_code == 400

        # 3. Path Traversal & Dotfile Attacks
        for bad_url in (
            "/api/demo-audio/../../src/server.py",
            "/api/demo-audio/English_SOS/..%2F..%2Fsrc%2Fserver.py",
            "/api/demo-audio/Fake_Class/clip.wav",
            "/static/../src/server.py",
            "/static/.env",
            "/..%2fsrc/server.py",
        ):
            r = client.get(bad_url)
            assert r.status_code == 404, f"Traversal check failed for {bad_url}: {r.status_code}"

        # 4. CSRF, Foreign Origin, Null Origin & Fetch-Metadata Attacks
        wav = _make_valid_wav_bytes()
        assert client.delete("/api/logs").status_code == 403
        assert client.delete("/api/logs", headers={"X-CSRF-Token": "forged.token"}).status_code == 403

        csrf_token = client.get("/api/csrf-token").json()["csrf_token"]
        assert client.delete(
            "/api/logs",
            headers={"X-CSRF-Token": csrf_token, "Origin": "https://evil.com"},
        ).status_code == 403
        assert client.delete(
            "/api/logs",
            headers={"X-CSRF-Token": csrf_token, "Origin": "null"},
        ).status_code == 403
        assert client.delete(
            "/api/logs",
            headers={"X-CSRF-Token": csrf_token, "Sec-Fetch-Site": "cross-site"},
        ).status_code == 403

        # 5. Fake / Polyglot / Unrecognized Audio File Upload Attacks
        for bad_name, payload in (
            ("untrusted.txt", b"PLAIN_TEXT_NOT_AN_AUDIO_FILE_123456"),
            ("evil.wav", b"HTML_CONTENT_INSTEAD_OF_RIFF_WAVE_HEADER"),
            ("fake.mp3", b"NOT_AN_MP3_FILE_JUST_TEXT_123456"),
            ("tiny.wav", b"RIFF\x00\x00"),
        ):
            r = client.post(
                "/api/predict",
                files={"file": (bad_name, payload, "application/octet-stream")},
                headers={"X-CSRF-Token": csrf_token},
            )
            assert r.status_code == 400, f"Expected 400 for {bad_name}, got {r.status_code}"

        # 6. Crafted WAV Sample-Rate Explosion Attack (SampleRate = 1 Hz -> DoS protection)
        bad_sr_wav = bytearray(_make_valid_wav_bytes(0.1, 16000))
        struct.pack_into("<I", bad_sr_wav, 24, 1)
        r_sr = client.post(
            "/api/predict",
            files={"file": ("dos_sr.wav", bytes(bad_sr_wav), "audio/wav")},
            headers={"X-CSRF-Token": csrf_token},
        )
        assert r_sr.status_code == 400

        # 7. Oversized File Upload DoS Protection (> 5 MB / > 1 MB live)
        big_payload = b"RIFF\x00\x00\x00\x00WAVE" + (b"\x00" * (server.MAX_UPLOAD_BYTES + 1024))
        r_big = client.post(
            "/api/predict",
            files={"file": ("huge.wav", big_payload, "audio/wav")},
            headers={"X-CSRF-Token": csrf_token},
        )
        assert r_big.status_code == 413

        big_live = b"RIFF\x00\x00\x00\x00WAVE" + (b"\x00" * (server.MAX_LIVE_BYTES + 1024))
        r_big_live = client.post(
            "/api/predict-live",
            files={"file": ("live.wav", big_live, "audio/wav")},
            headers={"X-CSRF-Token": csrf_token},
        )
        assert r_big_live.status_code == 413

        # 8. Invalid Threshold Bounds & XSS Filename Sanitization
        r_bad_thresh = client.post(
            "/api/predict",
            files={"file": ("ok.wav", wav, "audio/wav")},
            data={"threshold": "9.9"},
            headers={"X-CSRF-Token": csrf_token},
        )
        assert r_bad_thresh.status_code == 400

        r_xss = client.post(
            "/api/predict",
            files={"file": ("<img src=x onerror=alert(1)>.wav", wav, "audio/wav")},
            data={"threshold": "0.45", "source": "<tag>bad()</tag>"},
            headers={"X-CSRF-Token": csrf_token},
        )
        assert r_xss.status_code == 200
        body = r_xss.json()
        assert "<" not in body["filename"] and ">" not in body["filename"]
        assert "<" not in body["source"] and ">" not in body["source"]

        # 9. Verify frontend JS avoids raw innerHTML & includes CSV formula injection protection
        app_js = (PROJECT_ROOT / "web" / "app.js").read_text(encoding="utf-8")
        assert ".innerHTML" not in app_js
        assert "safeCsvCell" in app_js

        # Ensure zero old branding remains in web/
        for web_file in ("index.html", "about.html", "app.js", "styles.css"):
            txt = (PROJECT_ROOT / "web" / web_file).read_text(encoding="utf-8")
            assert "SentinelSOS" not in txt, f"Found old brand in web/{web_file}"

        # Clean up logs after audit
        assert client.delete("/api/logs", headers={"X-CSRF-Token": csrf_token}).status_code == 200
        print("ALL HELPIFY SECURITY AUDIT CHECKS PASSED!")


if __name__ == "__main__":
    main()
