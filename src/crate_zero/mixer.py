"""Tier 1 Auto-DJ mixer: beatmatch, phrase-align, 3-band EQ bass-swap."""

from __future__ import annotations

import logging
import shutil
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt

from crate_zero.analyzer import Analyzer, TrackAnalysis
from crate_zero.audio import cosine_ramp, ensure_stereo, limit_peaks, rms
from crate_zero.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class TransitionMetadata:
    cue_out_sample: int
    cue_in_sample: int
    transition_samples: int
    stretch_ratio: float
    bpm_a: float
    bpm_b: float
    key_a: str
    key_b: str
    mode: str
    bass_swap_sample: int
    timestamp_s: float
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MixResult:
    audio: np.ndarray
    sample_rate: int
    analysis: TrackAnalysis
    transitions: list[TransitionMetadata]
    track_cues: list[dict[str, Any]]


def rubberband_available() -> bool:
    return shutil.which("rubberband") is not None


def time_stretch(audio: np.ndarray, sr: int, rate: float) -> np.ndarray:
    """Pitch-preserving time stretch. `rate` > 1 speeds up (shortens) the audio."""

    stereo = ensure_stereo(audio)
    if abs(rate - 1.0) < 1e-4:
        return stereo
    if rubberband_available():
        try:
            import pyrubberband as pyrb

            channels = [
                pyrb.time_stretch(stereo[:, ch], sr, rate) for ch in range(stereo.shape[1])
            ]
            length = min(len(ch) for ch in channels)
            return np.stack([ch[:length] for ch in channels], axis=1)
        except Exception as exc:  # noqa: BLE001
            logger.info("pyrubberband failed (%s); using librosa fallback", exc)
    import librosa

    channels = [
        librosa.effects.time_stretch(stereo[:, ch].astype(np.float32), rate=rate)
        for ch in range(stereo.shape[1])
    ]
    length = min(len(ch) for ch in channels)
    return np.stack([ch[:length] for ch in channels], axis=1).astype(np.float64)


def _lr_sos(sr: int, cutoff: float, btype: str) -> np.ndarray:
    # Linkwitz-Riley 4th order = two cascaded Butterworth 2nd-order sections.
    return butter(2, cutoff, btype=btype, fs=sr, output="sos")


def split_three_bands(
    audio: np.ndarray,
    sr: int,
    low_hz: float = 200.0,
    high_hz: float = 2500.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phase-coherent 3-band split with perfect reconstruction via residual mid."""

    stereo = ensure_stereo(audio)
    low_sos = _lr_sos(sr, low_hz, "lowpass")
    high_sos = _lr_sos(sr, high_hz, "highpass")
    low = np.stack(
        [sosfilt(low_sos, sosfilt(low_sos, stereo[:, ch])) for ch in range(2)],
        axis=1,
    )
    high = np.stack(
        [sosfilt(high_sos, sosfilt(high_sos, stereo[:, ch])) for ch in range(2)],
        axis=1,
    )
    mid = stereo - low - high
    return low, mid, high


def recombine_bands(low: np.ndarray, mid: np.ndarray, high: np.ndarray) -> np.ndarray:
    return low + mid + high


def _pad_or_trim(audio: np.ndarray, length: int) -> np.ndarray:
    stereo = ensure_stereo(audio)
    if len(stereo) == length:
        return stereo
    if len(stereo) > length:
        return stereo[:length]
    pad = np.zeros((length - len(stereo), 2), dtype=np.float64)
    return np.concatenate([stereo, pad], axis=0)


def bass_swap_transition(
    outro: np.ndarray,
    intro: np.ndarray,
    sr: int,
    settings: Settings,
) -> np.ndarray:
    """3-band EQ bass-swap over a phrase-aligned overlap region."""

    n = min(len(outro), len(intro))
    a = _pad_or_trim(outro, n)
    b = _pad_or_trim(intro, n)
    a_low, a_mid, a_high = split_three_bands(
        a, sr, settings.crossover_low_hz, settings.crossover_high_hz
    )
    b_low, b_mid, b_high = split_three_bands(
        b, sr, settings.crossover_low_hz, settings.crossover_high_hz
    )

    mid = n // 2
    swap = max(1, int(round(settings.bass_swap_ms * 0.001 * sr)))
    swap = min(swap, max(1, n // 8))
    swap_start = max(0, mid - swap // 2)
    swap_end = min(n, swap_start + swap)

    # First half: B mids/highs rise, B lows stay cut, A stays full.
    b_mh = np.zeros(n, dtype=np.float64)
    b_mh[:mid] = cosine_ramp(mid, 0.0, 1.0)
    b_mh[mid:] = 1.0

    # Second half: A mids/highs fade out.
    a_mh = np.ones(n, dtype=np.float64)
    tail = n - mid
    a_mh[mid:] = cosine_ramp(tail, 1.0, 0.0) if tail else a_mh[mid:]

    # Bass stays with A until the midpoint swap, then belongs to B.
    a_bass = np.ones(n, dtype=np.float64)
    b_bass = np.zeros(n, dtype=np.float64)
    a_bass[swap_start:swap_end] = cosine_ramp(swap_end - swap_start, 1.0, 0.0)
    b_bass[swap_start:swap_end] = cosine_ramp(swap_end - swap_start, 0.0, 1.0)
    a_bass[swap_end:] = 0.0
    b_bass[swap_end:] = 1.0

    mixed = (
        a_low * a_bass[:, None]
        + a_mid * a_mh[:, None]
        + a_high * a_mh[:, None]
        + b_low * b_bass[:, None]
        + b_mid * b_mh[:, None]
        + b_high * b_mh[:, None]
    )
    return mixed


def equal_power_crossfade(outro: np.ndarray, intro: np.ndarray) -> np.ndarray:
    n = min(len(outro), len(intro))
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    fade_out = np.cos(0.5 * np.pi * t)[:, None]
    fade_in = np.sin(0.5 * np.pi * t)[:, None]
    return outro[:n] * fade_out + intro[:n] * fade_in


def _transition_length_samples(analysis: TrackAnalysis, bars: int, settings: Settings) -> int:
    beats = bars * settings.beats_per_bar
    return int(round(beats * 60.0 / max(analysis.bpm, 1.0) * analysis.sample_rate))


def choose_outro_cue(analysis: TrackAnalysis, transition_samples: int) -> int:
    """Pick a phrase-aligned outro start, preferring 16 bars before the end."""

    length = int(round(analysis.duration_s * analysis.sample_rate))
    target = max(0, length - transition_samples)
    candidates = analysis.phrase_16_samples or analysis.phrase_8_samples or analysis.downbeat_samples
    usable = [c for c in candidates if 0 <= c <= target]
    if usable:
        return int(usable[-1])
    downbeats = [d for d in analysis.downbeat_samples if d <= target]
    if downbeats:
        return int(downbeats[-1])
    return int(target)


class Mixer:
    def __init__(self, settings: Settings, analyzer: Analyzer | None = None) -> None:
        self.settings = settings
        self.analyzer = analyzer or Analyzer(settings)

    def beatmatch(
        self,
        audio_b: np.ndarray,
        analysis_b: TrackAnalysis,
        target_bpm: float,
    ) -> tuple[np.ndarray, TrackAnalysis, float]:
        source_bpm = max(analysis_b.bpm, 1e-6)
        delta = abs(source_bpm - target_bpm) / target_bpm
        if delta > self.settings.beatmatch_window:
            logger.info(
                "BPM delta %.2f%% exceeds beatmatch window; leaving Track B unstretched",
                delta * 100.0,
            )
            return audio_b, analysis_b, 1.0
        # rate > 1 speeds up. To lock B to A's BPM: rate = bpm_b / bpm_a
        rate = source_bpm / max(target_bpm, 1e-6)
        stretched = time_stretch(audio_b, analysis_b.sample_rate, rate)
        # Re-analyze after stretch so the beatgrid matches the new audio.
        new_analysis = self.analyzer.analyze_array(
            stretched, analysis_b.sample_rate, bpm_hint=target_bpm
        )
        new_analysis.lufs = analysis_b.lufs
        return stretched, new_analysis, float(rate)

    def mix_pair(
        self,
        audio_a: np.ndarray,
        analysis_a: TrackAnalysis,
        audio_b: np.ndarray,
        analysis_b: TrackAnalysis,
        *,
        force_crossfade: bool = False,
        key_a: str | None = None,
        key_b: str | None = None,
    ) -> tuple[np.ndarray, TrackAnalysis, TransitionMetadata]:
        sr = self.settings.sample_rate
        a = ensure_stereo(audio_a)
        b = ensure_stereo(audio_b)

        stretch_ratio = 1.0
        analysis_b_use = analysis_b
        bpm_delta = abs(analysis_b.bpm - analysis_a.bpm)
        use_crossfade = force_crossfade or (
            abs(analysis_b.bpm - analysis_a.bpm) / max(analysis_a.bpm, 1e-6)
            > self.settings.beatmatch_window
        )
        if not use_crossfade:
            b, analysis_b_use, stretch_ratio = self.beatmatch(b, analysis_b, analysis_a.bpm)

        trans_samples = _transition_length_samples(
            analysis_a, self.settings.transition_bars, self.settings
        )
        # Keep at least a short overlap even on tiny test fixtures.
        trans_samples = min(trans_samples, max(1, len(a) // 2), max(1, len(b) // 2))
        cue_out = choose_outro_cue(analysis_a, trans_samples)
        if cue_out + trans_samples > len(a):
            trans_samples = max(1, len(a) - cue_out)

        cue_in = int(analysis_b_use.first_downbeat)
        if cue_in + trans_samples > len(b):
            cue_in = max(0, len(b) - trans_samples)

        outro = a[cue_out : cue_out + trans_samples]
        intro = b[cue_in : cue_in + trans_samples]
        if use_crossfade:
            overlapped = equal_power_crossfade(outro, intro)
            mode = "crossfade"
        else:
            overlapped = bass_swap_transition(outro, intro, sr, self.settings)
            mode = "bass_swap"

        head = a[:cue_out]
        tail = b[cue_in + trans_samples :]
        mixed = np.concatenate([head, overlapped, tail], axis=0)
        mixed = limit_peaks(mixed, ceiling_dbfs=self.settings.true_peak_ceiling_dbfs)

        # Carry Track B's grid into mix coordinates.
        mix_b_origin = len(head) - cue_in
        carried = analysis_b_use.shift(mix_b_origin, new_length=len(mixed))
        carried.bpm = analysis_a.bpm if not use_crossfade else analysis_b_use.bpm
        carried.duration_s = len(mixed) / float(sr)

        meta = TransitionMetadata(
            cue_out_sample=int(cue_out),
            cue_in_sample=int(cue_in),
            transition_samples=int(trans_samples),
            stretch_ratio=float(stretch_ratio),
            bpm_a=float(analysis_a.bpm),
            bpm_b=float(analysis_b.bpm),
            key_a=key_a or analysis_a.camelot_key,
            key_b=key_b or analysis_b.camelot_key,
            mode=mode,
            bass_swap_sample=int(cue_out + trans_samples // 2),
            timestamp_s=float(cue_out / sr),
            extras={
                "bpm_delta": float(bpm_delta),
                "output_rms": rms(mixed),
            },
        )
        return mixed, carried, meta

    def mix_sequence(
        self,
        tracks: list[tuple[np.ndarray, TrackAnalysis, dict[str, Any] | None]],
    ) -> MixResult:
        if not tracks:
            raise ValueError("mix_sequence requires at least one track")
        audio, analysis, meta0 = tracks[0]
        audio = ensure_stereo(audio)
        cues = [
            {
                "index": 0,
                "start_sample": 0,
                "start_s": 0.0,
                **(meta0 or {}),
            }
        ]
        transitions: list[TransitionMetadata] = []
        current_audio = audio
        current_analysis = analysis
        for i, (next_audio, next_analysis, meta) in enumerate(tracks[1:], start=1):
            force_xfade = bool(meta and meta.get("kind") == "breakdown")
            mixed, carried, transition = self.mix_pair(
                current_audio,
                current_analysis,
                next_audio,
                next_analysis,
                force_crossfade=force_xfade,
            )
            start_sample = transition.cue_out_sample
            cues.append(
                {
                    "index": i,
                    "start_sample": int(start_sample),
                    "start_s": float(start_sample / self.settings.sample_rate),
                    **(meta or {}),
                }
            )
            transitions.append(transition)
            current_audio = mixed
            current_analysis = carried
        current_audio = limit_peaks(
            current_audio, ceiling_dbfs=self.settings.true_peak_ceiling_dbfs
        )
        return MixResult(
            audio=current_audio,
            sample_rate=self.settings.sample_rate,
            analysis=current_analysis,
            transitions=transitions,
            track_cues=cues,
        )
