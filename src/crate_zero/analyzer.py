"""DJ prep worker: BPM, beatgrid, downbeats, key, LUFS, and normalization."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pyloudnorm as pyln
from scipy.signal import butter, find_peaks, sosfilt

from crate_zero.audio import (
    apply_gain,
    ensure_stereo,
    limit_peaks,
    load_wav,
    to_mono,
    true_peak_dbfs,
)
from crate_zero.camelot import camelot_to_label, key_to_camelot
from crate_zero.config import Settings

logger = logging.getLogger(__name__)

# Krumhansl-Kessler key profiles
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)


@dataclass
class TrackAnalysis:
    sample_rate: int
    duration_s: float
    bpm: float
    beat_samples: list[int]
    downbeat_samples: list[int]
    first_downbeat: int
    phrase_8_samples: list[int]
    phrase_16_samples: list[int]
    camelot_key: str
    musical_key: str
    key_confidence: float
    lufs: float
    true_peak_dbfs: float
    bars: int
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def shift(self, delta_samples: int, new_length: int | None = None) -> "TrackAnalysis":
        def _shift(values: list[int]) -> list[int]:
            shifted = [v + delta_samples for v in values]
            if new_length is None:
                return [v for v in shifted if v >= 0]
            return [v for v in shifted if 0 <= v < new_length]

        first = max(0, self.first_downbeat + delta_samples)
        duration = self.duration_s if new_length is None else new_length / float(self.sample_rate)
        return TrackAnalysis(
            sample_rate=self.sample_rate,
            duration_s=duration,
            bpm=self.bpm,
            beat_samples=_shift(self.beat_samples),
            downbeat_samples=_shift(self.downbeat_samples),
            first_downbeat=first,
            phrase_8_samples=_shift(self.phrase_8_samples),
            phrase_16_samples=_shift(self.phrase_16_samples),
            camelot_key=self.camelot_key,
            musical_key=self.musical_key,
            key_confidence=self.key_confidence,
            lufs=self.lufs,
            true_peak_dbfs=self.true_peak_dbfs,
            bars=self.bars,
            extras=dict(self.extras),
        )


def _low_band(mono: np.ndarray, sr: int, cutoff: float = 150.0) -> np.ndarray:
    sos = butter(4, cutoff, btype="lowpass", fs=sr, output="sos")
    return sosfilt(sos, mono)


def estimate_bpm_autocorr(mono: np.ndarray, sr: int, bpm_min: float, bpm_max: float) -> float:
    hop = 512
    onset = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    if onset.size < 8:
        return (bpm_min + bpm_max) / 2.0
    onset = onset - np.mean(onset)
    corr = np.correlate(onset, onset, mode="full")[len(onset) - 1 :]
    min_lag = max(1, int(round((60.0 * sr) / (bpm_max * hop))))
    max_lag = min(len(corr) - 1, int(round((60.0 * sr) / (bpm_min * hop))))
    if max_lag <= min_lag:
        return (bpm_min + bpm_max) / 2.0
    window = corr[min_lag : max_lag + 1]
    lag = int(np.argmax(window)) + min_lag
    bpm = 60.0 * sr / (lag * hop)
    # Fold into range if a harmonic was picked.
    while bpm < bpm_min:
        bpm *= 2.0
    while bpm > bpm_max:
        bpm /= 2.0
    return float(bpm)


def _onset_envelope(mono: np.ndarray, sr: int, hop: int = 256) -> np.ndarray:
    return librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)


def refine_bpm_and_phase(
    onset: np.ndarray,
    sr: int,
    hop: int,
    bpm_guess: float,
    bpm_min: float,
    bpm_max: float,
) -> tuple[float, int]:
    """Search a small BPM window and pulse-train phase against the onset envelope."""

    best_bpm = float(np.clip(bpm_guess, bpm_min, bpm_max))
    best_phase = 0
    best_score = -1e18
    # 0.25 BPM steps around the guess, clamped to the search range.
    candidates = np.arange(
        max(bpm_min, best_bpm - 4.0),
        min(bpm_max, best_bpm + 4.0) + 1e-9,
        0.25,
    )
    if candidates.size == 0:
        candidates = np.array([best_bpm])
    n = len(onset)
    for bpm in candidates:
        period = 60.0 * sr / (float(bpm) * hop)
        if period < 2:
            continue
        n_phases = max(1, int(round(period)))
        for phase in range(n_phases):
            idx = np.round(phase + np.arange(0, n, period)).astype(int)
            idx = idx[(idx >= 0) & (idx < n)]
            if idx.size < 4:
                continue
            score = float(np.mean(onset[idx]))
            if score > best_score:
                best_score = score
                best_bpm = float(bpm)
                best_phase = int(phase)
    return best_bpm, best_phase


def build_beat_grid(
    mono: np.ndarray,
    sr: int,
    bpm: float,
    phase_frames: int,
    hop: int,
) -> np.ndarray:
    period_samples = 60.0 * sr / max(bpm, 1e-6)
    start = phase_frames * hop
    # Walk backward so the grid covers the intro, not just the first detected onset.
    while start - period_samples >= 0:
        start -= period_samples
    beats = []
    t = start
    while t < len(mono):
        sample = int(round(t))
        if 0 <= sample < len(mono):
            beats.append(sample)
        t += period_samples
    if not beats:
        beats = [0]
    return np.unique(np.asarray(beats, dtype=int))


def detect_beats(mono: np.ndarray, sr: int, bpm_hint: float | None = None) -> tuple[float, np.ndarray]:
    hop = 256
    onset = _onset_envelope(mono, sr, hop=hop)
    bpm_min, bpm_max = 70.0, 180.0
    bpm_ac = estimate_bpm_autocorr(mono, sr, bpm_min, bpm_max)
    guess = bpm_ac
    if bpm_hint is not None and abs(bpm_hint - bpm_ac) <= 6.0:
        guess = 0.5 * (bpm_hint + bpm_ac)
    elif bpm_hint is not None and abs(bpm_hint - bpm_ac) > 6.0:
        # Prefer the hint when autocorrelation lands on a half/double tempo.
        if abs(bpm_ac * 2.0 - bpm_hint) <= 4.0 or abs(bpm_ac / 2.0 - bpm_hint) <= 4.0:
            guess = bpm_hint
    bpm, phase = refine_bpm_and_phase(onset, sr, hop, guess, bpm_min, bpm_max)
    beats = build_beat_grid(mono, sr, bpm, phase, hop)
    if beats.size < 4:
        tempo, beat_frames = librosa.beat.beat_track(
            y=mono,
            sr=sr,
            hop_length=512,
            start_bpm=bpm_hint or bpm,
            units="frames",
        )
        if isinstance(tempo, np.ndarray):
            tempo = float(tempo[0]) if tempo.size else bpm
        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=512)
        beats = np.unique(np.round(beat_times * sr).astype(int))
        beats = beats[(beats >= 0) & (beats < len(mono))]
        bpm = float(tempo)
    return float(bpm), beats


def snap_grid_to_transients(mono: np.ndarray, sr: int, bpm: float, beat_samples: np.ndarray) -> np.ndarray:
    """Slide the beat grid so low-frequency kick energy lands on beats."""

    if beat_samples.size == 0:
        return beat_samples
    period = 60.0 * sr / max(bpm, 1e-6)
    low = np.abs(_low_band(mono, sr, cutoff=180.0))
    # Search a full beat of offsets at ~1 ms resolution.
    step = max(1, int(round(sr / 1000.0)))
    best_offset = int(beat_samples[0] % max(int(round(period)), 1))
    best_score = -1.0
    window = max(1, int(0.02 * sr))
    n_beats = int(len(mono) / period) + 2
    for offset in range(0, int(round(period)), step):
        score = 0.0
        count = 0
        t = float(offset)
        for _ in range(n_beats):
            sample = int(round(t))
            if sample >= len(low):
                break
            lo = sample
            hi = min(len(low), sample + window)
            if hi > lo:
                score += float(np.mean(low[lo:hi]))
                count += 1
            t += period
        if count:
            score /= count
        if score > best_score:
            best_score = score
            best_offset = offset
    rebuilt = []
    t = float(best_offset)
    while t < len(mono):
        rebuilt.append(int(round(t)))
        t += period
    return np.unique(np.asarray(rebuilt, dtype=int))


def detect_downbeats(
    mono: np.ndarray,
    sr: int,
    beat_samples: np.ndarray,
    beats_per_bar: int = 4,
) -> np.ndarray:
    if beat_samples.size == 0:
        return np.array([0], dtype=int)
    low = np.abs(_low_band(mono, sr))
    # Score each phase by low-frequency energy around the candidate downbeat.
    scores = []
    window = int(0.04 * sr)
    # Mid/high energy helps locate snares on beats 2 and 4.
    mid = np.abs(mono - _low_band(mono, sr, cutoff=180.0))
    for phase in range(beats_per_bar):
        candidates = beat_samples[phase::beats_per_bar]
        energy = 0.0
        snare = 0.0
        for i, sample in enumerate(candidates):
            lo = max(0, sample - window // 4)
            hi = min(len(low), sample + window)
            energy += float(np.mean(low[lo:hi])) if hi > lo else 0.0
            # Beat after this candidate should carry the backbeat if this is "1".
            nxt_idx = phase + 1 + i * beats_per_bar
            if nxt_idx < len(beat_samples):
                nxt = int(beat_samples[nxt_idx])
                slo = max(0, nxt - window // 4)
                shi = min(len(mid), nxt + window)
                snare += float(np.mean(mid[slo:shi])) if shi > slo else 0.0
        scores.append(
            energy / max(len(candidates), 1) + 0.35 * snare / max(len(candidates), 1)
        )
    phase = int(np.argmax(scores))
    # If scores are nearly tied, prefer the earliest phase so intros start on bar 1.
    max_score = max(scores) if scores else 0.0
    tied = [i for i, s in enumerate(scores) if max_score - s <= 0.02 * max(max_score, 1e-9)]
    if tied:
        phase = min(tied, key=lambda p: int(beat_samples[p]) if p < len(beat_samples) else 10**12)
    downbeats = beat_samples[phase::beats_per_bar]
    if downbeats.size == 0:
        downbeats = beat_samples[:1]
    return downbeats.astype(int)


def detect_key(mono: np.ndarray, sr: int) -> tuple[str, str, float]:
    chroma = librosa.feature.chroma_cqt(y=mono, sr=sr)
    profile = chroma.mean(axis=1)
    if np.allclose(profile, 0):
        return "8A", camelot_to_label("8A"), 0.0
    profile = profile / (np.linalg.norm(profile) + 1e-12)
    best_score = -1e9
    best_pc = 0
    best_mode = "minor"
    for pc in range(12):
        major = np.roll(_MAJOR_PROFILE, pc)
        minor = np.roll(_MINOR_PROFILE, pc)
        major = major / np.linalg.norm(major)
        minor = minor / np.linalg.norm(minor)
        major_score = float(np.dot(profile, major))
        minor_score = float(np.dot(profile, minor))
        if major_score > best_score:
            best_score = major_score
            best_pc = pc
            best_mode = "major"
        if minor_score > best_score:
            best_score = minor_score
            best_pc = pc
            best_mode = "minor"
    camelot = key_to_camelot(best_pc, best_mode)
    return camelot, camelot_to_label(camelot), float(best_score)


def measure_lufs(audio: np.ndarray, sr: int) -> float:
    stereo = ensure_stereo(audio)
    meter = pyln.Meter(sr)
    try:
        loudness = float(meter.integrated_loudness(stereo))
    except Exception:  # noqa: BLE001
        loudness = -70.0
    if not np.isfinite(loudness):
        return -70.0
    return loudness


def normalize_loudness(
    audio: np.ndarray,
    sr: int,
    target_lufs: float,
    ceiling_dbfs: float = -1.0,
) -> tuple[np.ndarray, float, float]:
    stereo = ensure_stereo(audio)
    measured = measure_lufs(stereo, sr)
    gain_db = target_lufs - measured
    normalized = apply_gain(stereo, gain_db)
    peak = true_peak_dbfs(normalized)
    if peak > ceiling_dbfs:
        normalized = apply_gain(normalized, ceiling_dbfs - peak)
        peak = true_peak_dbfs(normalized)
    normalized = limit_peaks(normalized, ceiling_dbfs=ceiling_dbfs)
    final_lufs = measure_lufs(normalized, sr)
    return normalized, final_lufs, peak


def phrase_boundaries(downbeats: np.ndarray, bars: int) -> list[int]:
    if downbeats.size == 0:
        return [0]
    return [int(downbeats[i]) for i in range(0, len(downbeats), bars)]


class Analyzer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def analyze_array(
        self,
        audio: np.ndarray,
        sample_rate: int | None = None,
        bpm_hint: float | None = None,
    ) -> TrackAnalysis:
        sr = int(sample_rate or self.settings.sample_rate)
        stereo = ensure_stereo(audio)
        # Analyze at 22.05 kHz for speed, then map sample positions back.
        analysis_sr = 22050
        mono_full = to_mono(stereo)
        if sr != analysis_sr:
            mono = librosa.resample(mono_full, orig_sr=sr, target_sr=analysis_sr)
        else:
            mono = mono_full
        hint = bpm_hint or self.settings.start_bpm
        bpm, beats_a = detect_beats(mono, analysis_sr, bpm_hint=hint)

        scale = sr / float(analysis_sr)
        beat_samples = np.unique(np.round(beats_a * scale).astype(int))
        beat_samples = beat_samples[(beat_samples >= 0) & (beat_samples < len(stereo))]
        # Rebuild a sample-accurate grid at the mix sample rate from measured BPM.
        if beat_samples.size:
            phase = int(beat_samples[0])
            period = 60.0 * sr / max(bpm, 1e-6)
            rebuilt = []
            t = float(phase)
            while t - period >= 0:
                t -= period
            while t < len(stereo):
                rebuilt.append(int(round(t)))
                t += period
            beat_samples = np.unique(np.asarray(rebuilt, dtype=int))
            beat_samples = beat_samples[(beat_samples >= 0) & (beat_samples < len(stereo))]
        beat_samples = snap_grid_to_transients(mono_full, sr, bpm, beat_samples)
        downbeats = detect_downbeats(mono_full, sr, beat_samples, self.settings.beats_per_bar)
        first_downbeat = int(downbeats[0]) if downbeats.size else 0
        camelot, musical, confidence = detect_key(mono, analysis_sr)
        lufs = measure_lufs(stereo, sr)
        peak = true_peak_dbfs(stereo)
        duration_s = len(stereo) / float(sr)
        bars = int(downbeats.size)
        return TrackAnalysis(
            sample_rate=sr,
            duration_s=duration_s,
            bpm=float(bpm),
            beat_samples=[int(x) for x in beat_samples.tolist()],
            downbeat_samples=[int(x) for x in downbeats.tolist()],
            first_downbeat=first_downbeat,
            phrase_8_samples=phrase_boundaries(downbeats, 8),
            phrase_16_samples=phrase_boundaries(downbeats, 16),
            camelot_key=camelot,
            musical_key=musical,
            key_confidence=confidence,
            lufs=lufs,
            true_peak_dbfs=peak,
            bars=bars,
        )

    def analyze_file(self, path: Path | str, bpm_hint: float | None = None) -> tuple[np.ndarray, TrackAnalysis]:
        audio, sr = load_wav(path, target_sr=self.settings.sample_rate)
        analysis = self.analyze_array(audio, sr, bpm_hint=bpm_hint)
        return audio, analysis

    def prepare(
        self,
        audio: np.ndarray,
        sample_rate: int | None = None,
        bpm_hint: float | None = None,
    ) -> tuple[np.ndarray, TrackAnalysis]:
        sr = int(sample_rate or self.settings.sample_rate)
        normalized, lufs, peak = normalize_loudness(
            audio,
            sr,
            target_lufs=self.settings.target_lufs,
            ceiling_dbfs=self.settings.true_peak_ceiling_dbfs,
        )
        analysis = self.analyze_array(normalized, sr, bpm_hint=bpm_hint)
        analysis.lufs = lufs
        analysis.true_peak_dbfs = peak
        return normalized, analysis
