"""Deterministic beat-locked synthetic tracks for demos and tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from crate_zero.audio import ensure_stereo
from crate_zero.camelot import camelot_to_tonic, midi_tonic


def midi_to_hz(midi: float) -> float:
    return float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))


def _envelope(n: int, attack: int, release: int) -> np.ndarray:
    env = np.ones(n, dtype=np.float64)
    attack = max(1, min(attack, n))
    release = max(1, min(release, n))
    env[:attack] = np.linspace(0.0, 1.0, attack)
    env[-release:] *= np.linspace(1.0, 0.0, release)
    return env


def _place(buf: np.ndarray, start: int, wave: np.ndarray) -> None:
    if start >= len(buf) or start + len(wave) <= 0:
        return
    src_from = 0
    dst_from = start
    if dst_from < 0:
        src_from = -dst_from
        dst_from = 0
    n = min(len(wave) - src_from, len(buf) - dst_from)
    if n > 0:
        buf[dst_from : dst_from + n] += wave[src_from : src_from + n]


def _kick(sr: int, rng: np.random.Generator) -> np.ndarray:
    n = int(0.18 * sr)
    t = np.arange(n) / sr
    freq = 140.0 * np.exp(-t * 18.0) + 42.0
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    body = np.sin(phase) * np.exp(-t * 14.0)
    click = rng.normal(0.0, 0.15, n) * np.exp(-t * 80.0)
    return 0.95 * body + 0.08 * click


def _snare(sr: int, rng: np.random.Generator) -> np.ndarray:
    n = int(0.14 * sr)
    t = np.arange(n) / sr
    noise = rng.normal(0.0, 1.0, n) * np.exp(-t * 22.0)
    tone = np.sin(2.0 * np.pi * 190.0 * t) * np.exp(-t * 18.0)
    return 0.45 * noise + 0.25 * tone


def _hat(sr: int, rng: np.random.Generator, open_hat: bool = False) -> np.ndarray:
    dur = 0.12 if open_hat else 0.04
    n = int(dur * sr)
    t = np.arange(n) / sr
    noise = rng.normal(0.0, 1.0, n)
    # crude high-pass by differencing
    noise = np.diff(noise, prepend=noise[0])
    decay = 18.0 if open_hat else 55.0
    return 0.12 * noise * np.exp(-t * decay)


def _tone(sr: int, freq: float, n: int, amp: float) -> np.ndarray:
    t = np.arange(n) / sr
    wave = np.sin(2.0 * np.pi * freq * t)
    wave += 0.25 * np.sin(4.0 * np.pi * freq * t)
    return amp * wave


@dataclass
class SyntheticSpec:
    bpm: float
    camelot_key: str
    bars: int = 32
    sample_rate: int = 48000
    seed: int = 0
    bass_hz: float | None = None
    intro_bars: int = 8
    outro_bars: int = 8
    energy: float = 0.8
    title: str = "synthetic"


def synthesize_track(spec: SyntheticSpec) -> np.ndarray:
    """Render a stereo 4/4 groove locked to an exact BPM and key."""

    sr = spec.sample_rate
    rng = np.random.default_rng(spec.seed)
    beat_dur = 60.0 / spec.bpm
    bar_dur = beat_dur * 4.0
    duration = spec.bars * bar_dur
    n = int(round(duration * sr))
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    pc, mode = camelot_to_tonic(spec.camelot_key)
    tonic_midi = midi_tonic(spec.camelot_key, octave=2)
    bass_hz = spec.bass_hz if spec.bass_hz is not None else midi_to_hz(tonic_midi)
    third = 3 if mode == "minor" else 4
    chord = [
        midi_to_hz(tonic_midi + 12),
        midi_to_hz(tonic_midi + 12 + third),
        midi_to_hz(tonic_midi + 19),
    ]

    kick = _kick(sr, rng)
    snare = _snare(sr, rng)
    hat_c = _hat(sr, rng, open_hat=False)
    hat_o = _hat(sr, rng, open_hat=True)

    for bar in range(spec.bars):
        in_intro = bar < spec.intro_bars
        in_outro = bar >= spec.bars - spec.outro_bars
        perc_only = in_intro or in_outro
        for beat in range(4):
            beat_index = bar * 4 + beat
            start = int(round(beat_index * beat_dur * sr))
            _place(left, start, kick)
            _place(right, start, kick)
            if beat in (1, 3) and not (in_intro and bar < 2):
                _place(left, start, snare * 0.9)
                _place(right, start, snare)
            hat_start = start
            _place(left, hat_start, hat_c)
            _place(right, hat_start, hat_c * 0.85)
            eighth = int(round((beat_index + 0.5) * beat_dur * sr))
            hat = hat_o if beat == 3 else hat_c
            _place(left, eighth, hat * 0.8)
            _place(right, eighth, hat)

            if not perc_only:
                bass_n = int(round(beat_dur * sr * 0.9))
                bass = _tone(sr, bass_hz, bass_n, 0.28 * spec.energy)
                bass *= _envelope(bass_n, int(0.005 * sr), int(0.04 * sr))
                _place(left, start, bass)
                _place(right, start, bass)

        if not perc_only:
            bar_start = int(round(bar * bar_dur * sr))
            bar_n = int(round(bar_dur * sr))
            pad = np.zeros(bar_n, dtype=np.float64)
            for freq in chord:
                pad += _tone(sr, freq, bar_n, 0.06 * spec.energy)
            pad *= _envelope(bar_n, int(0.02 * sr), int(0.05 * sr))
            _place(left, bar_start, pad * 0.9)
            _place(right, bar_start, pad)

    stereo = np.stack([left, right], axis=1)
    peak = np.max(np.abs(stereo))
    if peak > 0:
        stereo *= 0.89 / peak
    # tiny stereo decorrelation already present via hat gains
    _ = pc
    return ensure_stereo(stereo)


def synthesize_tone_pulse(
    *,
    bpm: float,
    bars: int,
    sample_rate: int,
    freq: float,
    amplitude: float = 0.4,
) -> np.ndarray:
    """Simple bass-heavy pulse train used by mixer unit tests."""

    beat_dur = 60.0 / bpm
    n = int(round(bars * 4 * beat_dur * sample_rate))
    t = np.arange(n) / sample_rate
    wave = amplitude * np.sin(2.0 * np.pi * freq * t)
    # gate on each beat so downbeats are obvious
    gate = np.zeros(n, dtype=np.float64)
    for beat in range(bars * 4):
        start = int(round(beat * beat_dur * sample_rate))
        width = int(0.08 * sample_rate)
        end = min(n, start + width)
        gate[start:end] = 1.0
        # keep some sustain so LUFS is measurable
        sustain_end = min(n, start + int(0.4 * beat_dur * sample_rate))
        gate[start:sustain_end] = np.maximum(gate[start:sustain_end], 0.35)
    stereo = np.stack([wave * gate, wave * gate], axis=1)
    return stereo
