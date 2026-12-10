"""Build the balanced multilingual SOS dataset (English, Kannada, Hindi, Marathi, Normal_Background).

Combines:
1. Existing real voice clips from ../Audio_Classification_System (Help, Kapadi, Amma, and non-SOS speech)
2. Authentic neural spoken SOS & conversational seeds (Hindi, Marathi, Kannada, English)
3. Realistic acoustic augmentations (pitch/formant rescaling, speed perturbation, room reverb, distance & ambient noise)
"""
from __future__ import annotations

import argparse
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

from audio_utils import SAMPLE_RATE, read_raw_waveform, save_wav, trim_silence

TARGET_PER_CLASS = 550


def _pitch_shift_preserve_tempo(audio: np.ndarray, semitones: float) -> np.ndarray:
    """Fast pure-NumPy overlap-add pitch shift preserving approximate speech duration (<3 ms)."""
    if abs(semitones) < 0.25 or audio.size < 2048:
        return audio
    factor = 2.0 ** (semitones / 12.0)
    # 1. Resample to shift pitch (also shifts duration by 1/factor)
    up = 100
    down = max(40, int(round(100 * factor)))
    pitched = resample_poly(audio, up, down).astype(np.float32)
    # 2. Time-stretch back via 40ms Hann-windowed overlap-add
    win_len = 640
    hop_out = win_len // 4
    hop_in = max(16, int(round(hop_out / factor)))
    if pitched.size <= win_len + hop_in:
        return pitched
    hann = np.hanning(win_len).astype(np.float32)
    n_frames = max(1, (pitched.size - win_len) // hop_in)
    out = np.zeros(n_frames * hop_out + win_len, dtype=np.float32)
    norm = np.zeros_like(out)
    for idx in range(n_frames):
        s_in = idx * hop_in
        s_out = idx * hop_out
        frame = pitched[s_in : s_in + win_len] * hann
        out[s_out : s_out + win_len] += frame
        norm[s_out : s_out + win_len] += hann
    mask = norm > 1e-4
    out[mask] /= norm[mask]
    return out[: audio.size].astype(np.float32)


def batch_convert_mp3_dir(mp3_root: Path, wav_root: Path) -> int:
    """Convert all MP3 seed files under mp3_root to 16kHz 16-bit mono WAV using soundfile/audio_utils."""
    mp3_files = sorted(mp3_root.rglob("*.mp3"))
    if not mp3_files:
        return 0

    for mp3 in mp3_files:
        rel = mp3.relative_to(mp3_root).with_suffix(".wav")
        dst = wav_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size < 500:
            waveform = read_raw_waveform(mp3, sample_rate=SAMPLE_RATE)
            save_wav(dst, waveform, sample_rate=SAMPLE_RATE)

    return sum(1 for _ in wav_root.rglob("*.wav"))


def generate_ambient_noise(rng: np.random.Generator, kind: str, duration_sec: float = 1.6) -> np.ndarray:
    """Create realistic room tone, mic hiss, fan/AC hum, breathing, clicks, traffic, or silence."""
    n = int(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE

    if kind == "silence":
        level = float(rng.uniform(0.0002, 0.004))
        return rng.normal(0.0, level, size=n).astype(np.float32)

    if kind == "white_hiss":
        level = float(rng.uniform(0.005, 0.035))
        return rng.normal(0.0, level, size=n).astype(np.float32)

    if kind == "brown_rumble":
        raw = np.cumsum(rng.normal(0.0, 0.002, size=n)).astype(np.float32)
        raw -= float(np.mean(raw))
        raw = raw / (np.max(np.abs(raw)) + 1e-6) * float(rng.uniform(0.012, 0.07))
        return raw

    if kind == "fan_hum":
        base = rng.normal(0.0, float(rng.uniform(0.008, 0.028)), size=n).astype(np.float32)
        f0 = float(rng.uniform(48.0, 62.0))
        hum = (
            float(rng.uniform(0.008, 0.025)) * np.sin(2 * np.pi * f0 * t)
            + float(rng.uniform(0.004, 0.015)) * np.sin(2 * np.pi * 2 * f0 * t)
            + float(rng.uniform(0.002, 0.008)) * np.sin(2 * np.pi * 3 * f0 * t)
        )
        sos = butter(3, float(rng.uniform(550.0, 1400.0)) / (SAMPLE_RATE / 2), btype="low", output="sos")
        mod = 0.75 + 0.25 * np.sin(2 * np.pi * float(rng.uniform(1.0, 6.0)) * t + float(rng.uniform(0, 6.28)))
        return (sosfilt(sos, base) * mod + hum).astype(np.float32)

    if kind == "pink_room":
        white = rng.normal(0.0, 1.0, size=n)
        freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
        scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
        pink = np.fft.irfft(np.fft.rfft(white) * scale, n=n)
        pink = pink / (np.max(np.abs(pink)) + 1e-6) * float(rng.uniform(0.01, 0.07))
        return pink.astype(np.float32)

    if kind == "breath_puff":
        raw = rng.normal(0.0, 1.0, size=n)
        sos = butter(3, [120.0 / (SAMPLE_RATE / 2), 950.0 / (SAMPLE_RATE / 2)], btype="band", output="sos")
        breath = sosfilt(sos, raw)
        freq_mod = float(rng.uniform(0.25, 0.8))
        env = np.power(0.5 + 0.5 * np.sin(2 * np.pi * freq_mod * t + float(rng.uniform(0, 6.28))), 2.0)
        breath = breath * env
        breath = breath / (np.max(np.abs(breath)) + 1e-6) * float(rng.uniform(0.015, 0.08))
        return breath.astype(np.float32)

    if kind == "dc_step_noise":
        half = int(n * rng.uniform(0.3, 0.65))
        tail = rng.normal(0.0, float(rng.uniform(0.005, 0.025)), size=n - half).astype(np.float32)
        if rng.random() < 0.5:
            tail += float(rng.uniform(-0.02, 0.02))
        return np.concatenate([np.zeros(half, dtype=np.float32), tail])

    if kind == "desk_taps":
        clip = rng.normal(0.0, 0.006, size=n).astype(np.float32)
        for _ in range(int(rng.integers(1, 8))):
            pos = int(rng.integers(0, max(1, n - 1200)))
            decay = np.exp(-np.arange(1000, dtype=np.float32) / float(rng.uniform(60.0, 220.0)))
            burst = rng.normal(0.0, float(rng.uniform(0.08, 0.28)), size=1000).astype(np.float32) * decay
            clip[pos : pos + 1000] += burst
        return clip

    # Street / distant murmur
    raw = rng.normal(0.0, 1.0, size=n)
    sos = butter(3, [140.0 / (SAMPLE_RATE / 2), 1800.0 / (SAMPLE_RATE / 2)], btype="band", output="sos")
    murmur = sosfilt(sos, raw)
    env = 0.5 + 0.5 * np.sin(2 * np.pi * float(rng.uniform(0.6, 2.2)) * t + float(rng.uniform(0, 6.28)))
    murmur = murmur * env
    murmur = murmur / (np.max(np.abs(murmur)) + 1e-6) * float(rng.uniform(0.02, 0.09))
    return murmur.astype(np.float32)


def generate_mic_spectrum_noise(src_wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Create non-speech noise matching the exact spectral coloration of a real microphone clip."""
    n = max(int(1.2 * SAMPLE_RATE), min(int(2.2 * SAMPLE_RATE), src_wave.size))
    padded = np.resize(src_wave.astype(np.float32), n)
    padded = padded - float(np.mean(padded))
    spec = np.fft.rfft(padded)
    rand_phase = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=spec.shape))
    rand_phase[0] = 1.0
    out = np.fft.irfft(np.abs(spec) * rand_phase, n=n).astype(np.float32)
    out = out / (np.max(np.abs(out)) + 1e-6) * float(rng.uniform(0.01, 0.08))
    return out


def augment_voice_clip(audio: np.ndarray, rng: np.random.Generator, is_background: bool = False) -> np.ndarray:
    """Apply natural vocal-tract/speed perturbation, room impulse reverb, mic EQ, and ambient noise."""
    y = trim_silence(audio, top_db=34.0)
    if y.size < 1600:
        y = audio.copy()

    # 1. Vocal-tract pitch + speaking rate perturbation
    if rng.random() < 0.45:
        semi = float(rng.uniform(-4.0, 3.5))
        y = _pitch_shift_preserve_tempo(y, semi)
    rate_factor = float(rng.uniform(0.86, 1.16))
    up = 100
    down = max(50, int(round(100 * rate_factor)))
    y = resample_poly(y, up, down).astype(np.float32)

    # 2. Optional room impulse response (reverb)
    if rng.random() < 0.65:
        rt_ms = float(rng.uniform(25.0, 120.0))
        ir_len = int(SAMPLE_RATE * (rt_ms / 1000.0))
        ir = np.zeros(max(64, ir_len), dtype=np.float32)
        ir[0] = 1.0
        n_reflections = int(rng.integers(4, 15))
        for _ in range(n_reflections):
            idx = int(rng.integers(12, ir.size))
            decay = np.exp(-3.0 * idx / ir.size)
            ir[idx] += float(rng.uniform(-0.28, 0.28)) * decay
        y = fftconvolve(y, ir, mode="full")[: y.size + ir.size // 2].astype(np.float32)

    # 3. Optional telephone / laptop / far-field mic bandpass EQ
    if rng.random() < 0.60:
        low_hz = float(rng.uniform(80.0, 320.0))
        high_hz = float(rng.uniform(1400.0, 4200.0)) if (is_background and rng.random() < 0.35) else float(rng.uniform(3200.0, 7200.0))
        sos = butter(2, [low_hz / (SAMPLE_RATE / 2), high_hz / (SAMPLE_RATE / 2)], btype="band", output="sos")
        y = sosfilt(sos, y).astype(np.float32)

    # 4. Pad realistic leading/trailing margin and mix background noise
    lead = int(rng.uniform(0.04, 0.45) * SAMPLE_RATE)
    trail = int(rng.uniform(0.05, 0.45) * SAMPLE_RATE)
    y = np.pad(y, (lead, trail), mode="constant")

    peak = float(np.max(np.abs(y))) + 1e-6
    target_peak = float(rng.uniform(0.14, 0.90)) if is_background else float(rng.uniform(0.28, 0.92))
    y = (y / peak) * target_peak

    if rng.random() < (0.88 if is_background else 0.82):
        noise_kind = rng.choice(["pink_room", "fan_hum", "street", "white_hiss", "breath_puff", "silence"])
        bg = generate_ambient_noise(rng, str(noise_kind), duration_sec=max(0.5, y.size / SAMPLE_RATE + 0.1))[: y.size]
        snr_db = float(rng.uniform(0.0, 25.0)) if is_background else float(rng.uniform(10.0, 28.0))
        sig_rms = float(np.sqrt(np.mean(y * y) + 1e-8))
        bg_rms = float(np.sqrt(np.mean(bg * bg) + 1e-8))
        desired_bg_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        y = y + bg * (desired_bg_rms / bg_rms)

    final_peak = float(np.max(np.abs(y)))
    if final_peak > 0.98:
        y = y / final_peak * 0.95
    return y.astype(np.float32)


def build_dataset(project_root: Path, target_per_class: int = TARGET_PER_CLASS, seed: int = 42):
    rng = np.random.default_rng(seed)

    mp3_seed_dir = project_root / "data_seeds_mp3"
    wav_seed_dir = project_root / "data_seeds_wav"
    data_dir = project_root / "data"

    if mp3_seed_dir.exists():
        n_wav = batch_convert_mp3_dir(mp3_seed_dir, wav_seed_dir)
        print(f"Converted/verified {n_wav} seed WAV files in {wav_seed_dir.name}/.")

    classes = ["English_SOS", "Kannada_SOS", "Hindi_SOS", "Marathi_SOS", "Normal_Background"]
    for cls in classes:
        cls_dir = data_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for old_file in cls_dir.glob("*.wav"):
            if old_file.name.startswith(("seed_clean_", "seed_aug_", "real_aug__", "ambient_")):
                old_file.unlink()

    # 1. Add diverse ambient noise, mic static, breath, hum & real-mic-spectrum noise to Normal_Background
    bg_dir = data_dir / "Normal_Background"
    ambient_kinds = [
        "silence",
        "white_hiss",
        "pink_room",
        "brown_rumble",
        "fan_hum",
        "breath_puff",
        "dc_step_noise",
        "desk_taps",
        "street",
    ]
    for idx in range(126):
        kind = ambient_kinds[idx % len(ambient_kinds)]
        dur = float(rng.uniform(1.0, 2.4))
        clip = generate_ambient_noise(rng, kind, duration_sec=dur)
        save_wav(bg_dir / f"ambient_{kind}_{idx + 1:03d}.wav", clip)

    real_pool = []
    for src_cls in ("English_SOS", "Kannada_SOS", "Normal_Background"):
        real_pool.extend(sorted((data_dir / src_cls).glob("real_*.wav"))[:15])
    for idx in range(min(36, len(real_pool))):
        src_wave = read_raw_waveform(real_pool[idx])
        spec_noise = generate_mic_spectrum_noise(src_wave, rng)
        save_wav(bg_dir / f"ambient_micspec_{idx + 1:03d}.wav", spec_noise)

    # 2. Populate clean + grouped augmented recordings for every class
    for cls in classes:
        cls_dir = data_dir / cls
        is_bg = cls == "Normal_Background"
        cls_target = (target_per_class + 150) if is_bg else target_per_class
        real_wavs = sorted(cls_dir.glob("real_*.wav"))
        existing = len(list(cls_dir.glob("*.wav")))
        needed = max(0, cls_target - existing)
        if needed == 0:
            continue

        seed_cls_dir = wav_seed_dir / cls
        seed_wavs = sorted(seed_cls_dir.glob("*.wav")) if seed_cls_dir.exists() else []
        if not seed_wavs:
            raise RuntimeError(
                f"No seed WAVs found for {cls} in {seed_cls_dir}. Run src/fetch_tts_seeds.py first."
            )

        loaded_seeds = [read_raw_waveform(p) for p in seed_wavs]

        # First save un-augmented clean seeds (up to needed)
        written = 0
        for s_idx, clean_wave in enumerate(loaded_seeds, start=1):
            if written >= needed:
                break
            save_wav(cls_dir / f"seed_clean_{s_idx:03d}.wav", clean_wave)
            written += 1

        # Add grouped augmentations of real_bg_* clips inside Normal_Background
        if is_bg and real_wavs and written < needed:
            bg_aug_budget = min(80, needed - written)
            for r_idx in range(bg_aug_budget):
                src_real = real_wavs[r_idx % len(real_wavs)]
                aug_wave = augment_voice_clip(read_raw_waveform(src_real), rng, is_background=True)
                save_wav(cls_dir / f"real_aug__{src_real.stem}__{r_idx + 1:03d}.wav", aug_wave)
                written += 1

        # Fill remaining with grouped speaker/room/noise augmentations of TTS seeds
        aug_idx = 0
        while written < needed:
            s_idx = (aug_idx % len(loaded_seeds)) + 1
            base_wave = loaded_seeds[s_idx - 1]
            aug_wave = augment_voice_clip(base_wave, rng, is_background=is_bg)
            aug_idx += 1
            written += 1
            save_wav(cls_dir / f"seed_aug_s{s_idx:03d}_{aug_idx:03d}.wav", aug_wave)

    print("\nFinal Helpify Dataset Summary:")
    for cls in classes:
        cnt = len(list((data_dir / cls).glob("*.wav")))
        print(f"  {cls:20s}: {cnt} clips")


def main():
    parser = argparse.ArgumentParser(description="Generate multilingual SOS training dataset.")
    parser.add_argument("--per-class", type=int, default=TARGET_PER_CLASS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    build_dataset(project_root, target_per_class=args.per_class, seed=args.seed)


if __name__ == "__main__":
    main()
