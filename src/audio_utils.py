"""Shared audio loading, resampling, silence trimming, and WAV saving utilities."""
from __future__ import annotations

import io
import math
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def _get_soundfile():
    try:
        import soundfile as sf
        return sf
    except ImportError:
        project_root = Path(__file__).resolve().parent.parent
        vendor_dir = project_root / "src" / "_vendor"
        if (vendor_dir / "soundfile.py").exists():
            if str(vendor_dir) not in sys.path:
                sys.path.append(str(vendor_dir))
            try:
                import soundfile as sf
                return sf
            except Exception:
                pass
    return None

SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 5.0
MIN_AUDIO_SECONDS = 0.25
SUPPORTED_AUDIO = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aiff", ".aif", ".webm"}


def validate_audio_magic(raw_bytes: bytes, claimed_suffix: str) -> str:
    """Validate audio file extension and magic header bytes before decoding."""
    suffix = claimed_suffix.lower().strip()
    if suffix not in SUPPORTED_AUDIO:
        raise ValueError(f"Unsupported audio extension: {suffix}")
    if len(raw_bytes) < 12:
        raise ValueError("Audio payload is too small or corrupted.")

    head = raw_bytes[:16]
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        if suffix != ".wav":
            raise ValueError("File signature does not match .wav extension.")
        return ".wav"
    if head[:4] == b"fLaC":
        if suffix != ".flac":
            raise ValueError("File signature does not match .flac extension.")
        return ".flac"
    if head[:4] == b"OggS":
        if suffix not in {".ogg", ".webm"}:
            raise ValueError("File signature does not match .ogg extension.")
        return ".ogg"
    if head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
        if suffix not in {".aiff", ".aif"}:
            raise ValueError("File signature does not match AIFF extension.")
        return suffix
    if head[:4] == b"\x1a\x45\xdf\xa3":
        if suffix != ".webm":
            raise ValueError("File signature does not match .webm extension.")
        return ".webm"
    if head[4:8] == b"ftyp":
        if suffix != ".m4a":
            raise ValueError("File signature does not match .m4a extension.")
        return ".m4a"
    if head[:3] == b"ID3" or (head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        if suffix != ".mp3":
            raise ValueError("File signature does not match .mp3 extension.")
        return ".mp3"

    raise ValueError("Unrecognized or unsafe audio file signature.")


def _pcm_to_float32(data: np.ndarray) -> np.ndarray:
    """Convert integer or float waveform arrays to mono float32 in [-1.0, 1.0]."""
    if data.ndim > 1:
        data = data.astype(np.float32).mean(axis=1)
    if np.issubdtype(data.dtype, np.floating):
        audio = data.astype(np.float32)
    elif data.dtype == np.int16:
        audio = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        audio = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        audio = (data.astype(np.float32) - 128.0) / 128.0
    else:
        audio = data.astype(np.float32)
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.5:
        audio = audio / peak
    return audio


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Polyphase resample mono float32 waveform to target sample rate."""
    orig_sr = int(orig_sr)
    target_sr = int(target_sr)
    if orig_sr < 4000 or orig_sr > 384000:
        raise ValueError(f"Unsupported sample rate: {orig_sr} Hz")
    if orig_sr == target_sr or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    divisor = math.gcd(orig_sr, target_sr)
    up = target_sr // divisor
    down = orig_sr // divisor
    return resample_poly(audio, up, down).astype(np.float32)


def _decode_with_windows_media(src_path: Path) -> tuple[int, np.ndarray]:
    """Decode MP3/M4A/FLAC/AAC/WebM to WAV via Windows MediaTranscoder without path interpolation."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        dst_path = Path(tmp.name)
    ps_script = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}
function AwaitAction($WinRtAction) {
    $asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction'
    })[0]
    $netTask = $asTask.Invoke($null, @($WinRtAction))
    $netTask.Wait(-1) | Out-Null
}
[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime] | Out-Null
[Windows.Media.MediaProperties.MediaEncodingProfile,Windows.Media,ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Transcoding.MediaTranscoder,Windows.Media.Transcoding,ContentType=WindowsRuntime] | Out-Null

$inFile = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($env:HELPIFY_IN_PATH)) ([Windows.Storage.StorageFile])
$folder = Await ([Windows.Storage.StorageFolder]::GetFolderFromPathAsync($env:HELPIFY_OUT_DIR)) ([Windows.Storage.StorageFolder])
$outFile = Await ($folder.CreateFileAsync($env:HELPIFY_OUT_NAME, [Windows.Storage.CreationCollisionOption]::ReplaceExisting)) ([Windows.Storage.StorageFile])
$encProfile = [Windows.Media.MediaProperties.MediaEncodingProfile]::CreateWav([Windows.Media.MediaProperties.AudioEncodingQuality]::High)
$encProfile.Audio.SampleRate = 16000
$encProfile.Audio.ChannelCount = 1
$encProfile.Audio.BitsPerSample = 16
$transcoder = New-Object Windows.Media.Transcoding.MediaTranscoder
$prep = Await ($transcoder.PrepareFileTranscodeAsync($inFile, $outFile, $encProfile)) ([Windows.Media.Transcoding.PrepareTranscodeResult])
if (-not $prep.CanTranscode) { throw "Cannot transcode audio file: $($prep.FailureReason)" }
AwaitAction ($prep.TranscodeAsync())
"""
    env = os.environ.copy()
    env["HELPIFY_IN_PATH"] = str(src_path.resolve())
    env["HELPIFY_OUT_DIR"] = str(dst_path.parent.resolve())
    env["HELPIFY_OUT_NAME"] = dst_path.name
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
        )
        if res.returncode != 0:
            raise RuntimeError("Audio decoding failed.")
        sr, raw = wavfile.read(str(dst_path))
        return sr, _pcm_to_float32(raw)
    finally:
        dst_path.unlink(missing_ok=True)


def _decode_with_ffmpeg(src_path: Path) -> tuple[int, np.ndarray]:
    """Decode compressed audio containers to 16 kHz mono WAV via ffmpeg without shell interpolation."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg executable is not available.")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        dst_path = Path(tmp.name)
    try:
        res = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_path.resolve()),
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "1",
                "-acodec",
                "pcm_s16le",
                "-t",
                str(MAX_AUDIO_SECONDS),
                str(dst_path.resolve()),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode != 0:
            raise RuntimeError("ffmpeg decoding failed.")
        sr, raw = wavfile.read(str(dst_path))
        return sr, _pcm_to_float32(raw)
    finally:
        dst_path.unlink(missing_ok=True)


def read_raw_waveform(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Read an audio file from disk into mono float32 at sample_rate without trimming."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    sr: int | None = None
    audio: np.ndarray | None = None

    if file_path.suffix.lower() == ".wav":
        try:
            sr, raw = wavfile.read(str(file_path))
            audio = _pcm_to_float32(raw)
        except Exception:
            with wave.open(str(file_path), "rb") as wf:
                sr = wf.getframerate()
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                if sr < 4000 or sr > 384000 or n_channels < 1 or n_channels > 16 or sampwidth not in (1, 2, 4):
                    raise ValueError("Unsupported WAV stream parameters.")
                max_frames = int(MAX_AUDIO_SECONDS * sr)
                buf = wf.readframes(min(wf.getnframes(), max_frames))
                dtype = np.int16 if sampwidth == 2 else (np.int32 if sampwidth == 4 else np.uint8)
                arr = np.frombuffer(buf, dtype=dtype)
                if n_channels > 1:
                    arr = arr.reshape(-1, n_channels)
                audio = _pcm_to_float32(arr)

    if audio is None or sr is None:
        sf = _get_soundfile()
        if sf is not None:
            try:
                raw_sf, sr_sf = sf.read(str(file_path), dtype="float32", always_2d=False)
                sr = int(sr_sf)
                audio = _pcm_to_float32(raw_sf)
            except Exception:
                pass

    if audio is None or sr is None:
        if shutil.which("ffmpeg"):
            try:
                sr, audio = _decode_with_ffmpeg(file_path)
            except Exception:
                audio = None
                sr = None

    if audio is None or sr is None:
        if sys.platform == "win32":
            sr, audio = _decode_with_windows_media(file_path)
        else:
            raise RuntimeError("Audio decoding failed.")

    if audio.size == 0:
        raise ValueError(f"Audio file is empty or unreadable: {file_path}")

    max_orig = int(MAX_AUDIO_SECONDS * sr)
    audio = audio[:max_orig]
    return resample_audio(audio, sr, sample_rate)


def read_wav_bytes(raw_bytes: bytes, sample_rate: int = SAMPLE_RATE, suffix: str = ".wav") -> np.ndarray:
    """Validate audio magic bytes and decode WAV (or validated container) to mono 16kHz float32."""
    safe_suffix = validate_audio_magic(raw_bytes, suffix)
    if safe_suffix == ".wav":
        try:
            sr, raw = wavfile.read(io.BytesIO(raw_bytes))
            if sr < 4000 or sr > 384000:
                raise ValueError(f"Unsupported sample rate: {sr} Hz")
            audio = _pcm_to_float32(raw)
            if audio.size == 0:
                raise ValueError("Audio clip is empty.")
            audio = audio[: int(MAX_AUDIO_SECONDS * sr)]
            return resample_audio(audio, sr, sample_rate)
        except ValueError:
            raise
        except Exception:
            pass

    with tempfile.NamedTemporaryFile(suffix=safe_suffix, delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)
    try:
        return read_raw_waveform(tmp_path, sample_rate=sample_rate)
    finally:
        tmp_path.unlink(missing_ok=True)


def trim_silence(
    audio: np.ndarray,
    top_db: float = 35.0,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Librosa-compatible leading/trailing silence trimmer (centered RMS frames)."""
    if audio.size == 0:
        return audio
    pad = frame_length // 2
    padded = np.pad(audio, (pad, pad), mode="constant")
    if padded.size < frame_length:
        return audio
    windows = np.lib.stride_tricks.sliding_window_view(padded, frame_length)[::hop_length]
    rms = np.sqrt(np.mean(windows * windows, axis=-1) + 1e-12)
    peak = float(np.max(rms))
    if peak <= 1e-8:
        return audio
    threshold = peak * (10.0 ** (-top_db / 20.0))
    non_silent = np.flatnonzero(rms >= threshold)
    if non_silent.size == 0:
        return audio
    start = int(non_silent[0] * hop_length)
    end = min(audio.size, int((non_silent[-1] + 1) * hop_length))
    return audio[start:end] if end > start else audio


def analyze_voice_activity(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict:
    """Compute AC-coupled frame energy and speech-band metrics to reject silence, hum, and static."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return {
            "rms": 0.0,
            "peak": 0.0,
            "max_frame_rms": 0.0,
            "active_frames": 0,
            "speech_band_ratio": 0.0,
            "modulation_ratio": 1.0,
            "has_speech": False,
        }

    ac = np.nan_to_num(arr - float(np.mean(arr)), nan=0.0, posinf=1.0, neginf=-1.0)
    rms = float(np.sqrt(np.mean(ac * ac) + 1e-12))
    peak = float(np.max(np.abs(ac)))

    frame_len = max(160, int(0.03 * sample_rate))
    n_frames = max(1, ac.size // frame_len)
    trimmed = ac[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    max_frame_rms = float(np.max(frame_rms))
    p25_frame_rms = float(np.percentile(frame_rms, 25))
    p30_frame_rms = float(np.percentile(frame_rms, 30))
    modulation_ratio = max_frame_rms / max(p30_frame_rms, 1e-6)
    active_thresh = max(0.007, p25_frame_rms * 1.9)
    active_frames = int(np.sum(frame_rms >= active_thresh))

    # Speech-band energy ratio (200 Hz - 3800 Hz)
    spec = np.fft.rfft(ac)
    power = np.real(spec) ** 2 + np.imag(spec) ** 2
    freqs = np.fft.rfftfreq(ac.size, d=1.0 / sample_rate)
    total_power = float(np.sum(power)) + 1e-12
    speech_mask = (freqs >= 200.0) & (freqs <= 3800.0)
    speech_band_ratio = float(np.sum(power[speech_mask]) / total_power)

    is_steady_quiet_noise = (max_frame_rms < 0.045) and (modulation_ratio < 1.38)
    has_speech = bool(
        max_frame_rms >= 0.009
        and peak >= 0.022
        and active_frames >= 2
        and speech_band_ratio >= 0.25
        and not is_steady_quiet_noise
    )
    return {
        "rms": rms,
        "peak": peak,
        "max_frame_rms": max_frame_rms,
        "active_frames": active_frames,
        "speech_band_ratio": round(speech_band_ratio, 3),
        "modulation_ratio": round(modulation_ratio, 2),
        "has_speech": has_speech,
    }


def extract_active_speech(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Trim surrounding room noise from a rolling live-mic buffer around the active speech burst."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size < int(0.4 * sample_rate):
        return arr
    ac = np.nan_to_num(arr - float(np.mean(arr)), nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

    frame_len = max(160, int(0.03 * sample_rate))
    hop = max(80, int(0.01 * sample_rate))
    if ac.size <= frame_len:
        return ac
    windows = np.lib.stride_tricks.sliding_window_view(ac, frame_len)[::hop]
    frame_rms = np.sqrt(np.mean(windows * windows, axis=-1) + 1e-12)
    noise_floor = float(np.percentile(frame_rms, 20))
    peak_frame = float(np.max(frame_rms))
    thresh = max(peak_frame * 0.22, noise_floor * 2.1, 0.004)

    active = np.flatnonzero(frame_rms >= thresh)
    if active.size == 0:
        return ac
    pad = int(0.14 * sample_rate)
    start = max(0, int(active[0] * hop) - pad)
    end = min(ac.size, int(active[-1] * hop) + frame_len + pad)
    segment = ac[start:end]
    if segment.size < int(MIN_AUDIO_SECONDS * sample_rate):
        return ac
    return segment.astype(np.float32, copy=False)


def prepare_waveform(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Remove DC offset, trim leading/trailing silence, and bound duration for WavLM."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("Audio clip is empty.")
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    audio = (audio - float(np.mean(audio))).astype(np.float32)
    audio = audio[: int(MAX_AUDIO_SECONDS * sample_rate)]
    trimmed = trim_silence(audio, top_db=35.0)
    if trimmed.size:
        audio = trimmed
    minimum = int(MIN_AUDIO_SECONDS * sample_rate)
    if audio.size < minimum:
        audio = np.pad(audio, (0, minimum - audio.size))
    return audio.astype(np.float32, copy=False)


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load an audio file as trimmed mono 16 kHz float32 audio."""
    return prepare_waveform(read_raw_waveform(path, sample_rate=sample_rate), sample_rate=sample_rate)


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    """Save mono float32 waveform [-1, 1] as 16-bit PCM WAV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    wavfile.write(str(out), sample_rate, pcm16)
    return out
