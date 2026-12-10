"""End-to-end verification suite for Helpify API, WavLM classifier, About page, and incident logger."""
from __future__ import annotations

import io
import sys
import wave
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402
import server  # noqa: E402


def main():
    with TestClient(server.app) as client:
        # 1. Verify Dashboard HTML, About Page & Static Assets
        r_index = client.get("/")
        assert r_index.status_code == 200 and "Help" in r_index.text and "Help<span>ify</span>" in r_index.text
        assert "Kunal Katamble" in r_index.text
        assert "Abhishek Bhat" in r_index.text
        assert "Harsh Deep Saa S" in r_index.text
        assert "Jayashri" in r_index.text
        assert "2026" in r_index.text and "All Rights Reserved" in r_index.text

        r_about = client.get("/about")
        assert r_about.status_code == 200 and "About" in r_about.text and "Help<span>ify</span>" in r_about.text
        assert "Kunal Katamble" in r_about.text and "Abhishek Bhat" in r_about.text and "Harsh Deep Saa S" in r_about.text and "Jayashri" in r_about.text

        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200

        # Obtain valid CSRF token for mutating requests
        csrf_resp = client.get("/api/csrf-token")
        assert csrf_resp.status_code == 200
        csrf_token = csrf_resp.json()["csrf_token"]
        headers = {"X-CSRF-Token": csrf_token}

        # 2. Verify System Status (and ensure internal training/analytics leakage is closed)
        status = client.get("/api/status").json()
        assert status["model_loaded"] is True
        assert status["engine_ready"] is True
        assert "Helpify" in status["project"]
        assert "dataset_counts" not in status
        assert "training_info" not in status
        print(f"Status OK: {status['project']} | Classes: {len(status['classes'])}")

        # Clear logs before test
        del_resp = client.delete("/api/logs", headers=headers)
        assert del_resp.status_code == 200

        # 3. Verify Predictions Across All 5 Classes (English, Hindi, Kannada, Marathi, Normal)
        demos = client.get("/api/demo-samples").json()["samples"]
        assert len(demos) == 5, f"Expected 5 demo classes, got {len(demos)}"

        for demo in demos:
            wav_bytes = client.get(demo["url"]).content
            resp = client.post(
                "/api/predict",
                files={"file": (demo["filename"], wav_bytes, "audio/wav")},
                data={"threshold": "0.45", "source": "Verification Suite"},
                headers=headers,
            )
            assert resp.status_code == 200, resp.text
            pred = resp.json()
            print(
                f"  [{demo['class_name']:18s}] -> Predicted: {pred['label']:18s} | "
                f"SOS={str(pred['sos_detected']):5s} | Lang={pred['language']:23s} | "
                f"Conf={pred['confidence']:.1%} ({pred['inference_ms']} ms)"
            )
            assert pred["label"] == demo["class_name"], f"Expected {demo['class_name']}, got {pred['label']}"
            assert pred["sos_detected"] is demo["is_sos"]

        # 4. Verify SOS Incident Log Captured Exactly the 4 Emergency Languages
        logs = client.get("/api/logs").json()["logs"]
        assert len(logs) == 4, f"Expected 4 SOS log entries, got {len(logs)}"
        logged_langs = {entry["language"] for entry in logs}
        assert logged_langs == {"English", "Kannada", "Hindi", "Marathi"}, logged_langs

        # 5. Verify Live Mic VAD & Silence/Noise Immunity (Saying Nothing Must Never Trigger SOS)
        def _to_wav_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
            buf = io.BytesIO()
            pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            return buf.getvalue()

        rng = np.random.default_rng(123)
        t = np.arange(32000, dtype=np.float32) / 16000
        noise_cases = {
            "silence": np.zeros(32000, dtype=np.float32),
            "room_static": rng.normal(0.0, 0.009, 32000).astype(np.float32),
            "dc_offset_silence": (0.025 + rng.normal(0.0, 0.005, 32000)).astype(np.float32),
            "ac_hum_50hz": (0.02 * np.sin(2 * np.pi * 50 * t) + rng.normal(0.0, 0.004, 32000)).astype(np.float32),
            "steady_fan": rng.normal(0.0, 0.018, 32000).astype(np.float32),
            "single_click": rng.normal(0.0, 0.004, 32000).astype(np.float32),
        }
        noise_cases["single_click"][8000:8080] += 0.25

        for case_name, samples in noise_cases.items():
            r_live = client.post(
                "/api/predict-live",
                files={"file": (f"{case_name}.wav", _to_wav_bytes(samples), "audio/wav")},
                data={"threshold": "0.65", "min_margin": "0.15", "confirm_log": "true"},
                headers=headers,
            )
            assert r_live.status_code == 200, r_live.text
            res_live = r_live.json()
            assert res_live["sos_detected"] is False, f"False SOS on {case_name}: {res_live}"
            assert res_live["silent"] is True, f"Expected silent=True on {case_name}: {res_live}"

        # Also verify ALL 4 SOS languages trigger cleanly via /api/predict-live (clean AND embedded in 2s noisy room buffer)
        for demo in demos:
            if not demo["is_sos"]:
                continue
            sos_bytes = client.get(demo["url"]).content
            r_sos_live = client.post(
                "/api/predict-live",
                files={"file": (demo["filename"], sos_bytes, "audio/wav")},
                data={"threshold": "0.55", "min_margin": "0.12", "confirm_log": "false"},
                headers=headers,
            )
            assert r_sos_live.status_code == 200, r_sos_live.text
            sos_res = r_sos_live.json()
            assert sos_res["sos_detected"] is True and sos_res["label"] == demo["class_name"], (
                f"Live SOS failed for {demo['class_name']}: {sos_res}"
            )

            # Embed speech burst inside 2.0s room noise buffer (simulating real live mic rolling buffer)
            with wave.open(io.BytesIO(sos_bytes), "rb") as wf:
                raw_pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            raw_pcm = raw_pcm / (np.max(np.abs(raw_pcm)) + 1e-6) * 0.12
            noisy_2s = rng.normal(0.0, 0.004, 32000).astype(np.float32)
            seg_len = min(len(raw_pcm), 24000)
            noisy_2s[4000 : 4000 + seg_len] += raw_pcm[:seg_len]
            r_noisy_live = client.post(
                "/api/predict-live",
                files={"file": (f"noisy_{demo['filename']}", _to_wav_bytes(noisy_2s), "audio/wav")},
                data={"threshold": "0.55", "min_margin": "0.12", "confirm_log": "false"},
                headers=headers,
            )
            assert r_noisy_live.status_code == 200, r_noisy_live.text
            noisy_res = r_noisy_live.json()
            assert noisy_res["sos_detected"] is True and noisy_res["label"] == demo["class_name"], (
                f"Noisy 2s live SOS failed for {demo['class_name']}: {noisy_res}"
            )

        # Leave logs clean
        assert client.delete("/api/logs", headers=headers).status_code == 200
        print("\nALL HELPIFY END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    main()
