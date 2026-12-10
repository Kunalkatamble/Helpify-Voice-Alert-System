"""Classify a single audio recording using the saved Helpify WavLM model."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from audio_utils import load_audio
from train import get_label_metadata, is_background_label
from wavlm_engine import load_wavlm_engine


def main():
    parser = argparse.ArgumentParser(description="Predict SOS emergency status and language for an audio clip.")
    parser.add_argument("audio", help="Path to WAV, MP3, FLAC, OGG, M4A, or WebM recording")
    parser.add_argument("--model", default="models/sos_wavlm", help="Model folder created by train.py")
    parser.add_argument("--threshold", type=float, default=0.45, help="Minimum confidence for SOS alert")
    args = parser.parse_args()

    model_path = Path(args.model) / "audio_classifier.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found. Run train.py first.")

    bundle = joblib.load(model_path)
    engine = load_wavlm_engine()
    waveform = load_audio(args.audio)
    embedding = engine.encode_waveforms([waveform])[0]
    scores = bundle["classifier"].predict_proba(bundle["scaler"].transform([embedding]))[0]
    labels = bundle["labels"]

    ranked = sorted(zip(scores, labels), reverse=True)
    top_score, top_label = ranked[0]
    meta = get_label_metadata(top_label)
    sos_detected = (not is_background_label(top_label)) and (top_score >= args.threshold)

    status_banner = (
        f"🚨 SOS EMERGENCY DETECTED — Language: {meta['language']} ({meta['native_name']})"
        if sos_detected
        else "✅ NORMAL / NO SOS EMERGENCY"
    )
    print(status_banner)
    print(f"Top Class: {top_label} ({top_score:.1%})\n")
    for score, label in ranked:
        bar = "█" * round(float(score) * 30)
        print(f"  {label:22s} {score:6.1%}  {bar}")


if __name__ == "__main__":
    main()
