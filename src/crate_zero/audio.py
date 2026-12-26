"""Shared audio I/O, metering, and safety helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def linear_to_db(value: float, floor: float = 1e-12) -> float:
    return float(20.0 * np.log10(max(abs(value), floor)))


def ensure_stereo(audio: np.ndarray) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float64)
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    elif data.ndim == 2 and data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.ndim == 2 and data.shape[0] == 2 and data.shape[1] != 2:
        data = data.T
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError(f"expected stereo audio, got shape {data.shape}")
    return np.ascontiguousarray(data, dtype=np.float64)


def to_mono(audio: np.ndarray) -> np.ndarray:
    stereo = ensure_stereo(audio)
    return stereo.mean(axis=1)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return ensure_stereo(audio)
    stereo = ensure_stereo(audio)
    gcd = np.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    channels = [resample_poly(stereo[:, ch], up, down) for ch in range(stereo.shape[1])]
    length = min(len(ch) for ch in channels)
    return np.stack([ch[:length] for ch in channels], axis=1)


def load_wav(path: Path | str, target_sr: int | None = 48000) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), always_2d=True, dtype="float64")
    stereo = ensure_stereo(audio)
    if target_sr is not None and sr != target_sr:
        stereo = resample_audio(stereo, sr, target_sr)
        sr = target_sr
    return stereo, int(sr)


def save_wav(path: Path | str, audio: np.ndarray, sample_rate: int) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    stereo = ensure_stereo(audio)
    peak = np.max(np.abs(stereo)) if stereo.size else 0.0
    if peak > 1.0:
        stereo = stereo / peak * 0.999
    sf.write(str(out), stereo.astype(np.float32), sample_rate, subtype="PCM_24")
    return out


def peak_dbfs(audio: np.ndarray) -> float:
    stereo = ensure_stereo(audio)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    return linear_to_db(peak)


def true_peak_dbfs(audio: np.ndarray, oversample: int = 4) -> float:
    stereo = ensure_stereo(audio)
    if stereo.size == 0:
        return -120.0
    peaks = []
    for ch in range(stereo.shape[1]):
        up = resample_poly(stereo[:, ch], oversample, 1)
        peaks.append(float(np.max(np.abs(up))))
    return linear_to_db(max(peaks) if peaks else 0.0)


def apply_gain(audio: np.ndarray, gain_db: float) -> np.ndarray:
    return ensure_stereo(audio) * db_to_linear(gain_db)


def limit_peaks(audio: np.ndarray, ceiling_dbfs: float = -1.0) -> np.ndarray:
    """Soft-knee peak limiter with a hard ceiling."""

    stereo = ensure_stereo(audio).copy()
    ceiling = db_to_linear(ceiling_dbfs)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak <= ceiling or peak == 0.0:
        return stereo
    # Soft saturation toward the ceiling, then a final hard clip for safety.
    driven = stereo / peak
    shaped = np.tanh(driven * 1.2) / np.tanh(1.2)
    limited = shaped * ceiling
    hard_peak = float(np.max(np.abs(limited)))
    if hard_peak > ceiling:
        limited *= ceiling / hard_peak
    return limited


def rms(audio: np.ndarray) -> float:
    stereo = ensure_stereo(audio)
    if stereo.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(stereo))))


def has_nan_or_inf(audio: np.ndarray) -> bool:
    return bool(np.isnan(audio).any() or np.isinf(audio).any())


def fade_curve(length: int, kind: str = "equal_power") -> np.ndarray:
    if length <= 0:
        return np.zeros(0, dtype=np.float64)
    t = np.linspace(0.0, 1.0, length, dtype=np.float64)
    if kind == "linear":
        return t
    # Equal-power sine fade-in.
    return np.sin(0.5 * np.pi * t)


def cosine_ramp(length: int, start: float, end: float) -> np.ndarray:
    if length <= 0:
        return np.zeros(0, dtype=np.float64)
    t = np.linspace(0.0, 1.0, length, dtype=np.float64)
    smooth = 0.5 - 0.5 * np.cos(np.pi * t)
    return start + (end - start) * smooth
