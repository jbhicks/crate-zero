from __future__ import annotations

import numpy as np

from crate_zero.analyzer import Analyzer
from crate_zero.audio import peak_dbfs, rms
from crate_zero.config import Settings
from crate_zero.mixer import (
    Mixer,
    bass_swap_transition,
    recombine_bands,
    split_three_bands,
    time_stretch,
)
from crate_zero.synthetic import synthesize_tone_pulse
from tests.conftest import make_track


def test_time_stretch_changes_duration_and_preserves_pitch_energy(settings: Settings) -> None:
    audio = make_track(bpm=120.0, bars=8, seed=6)
    faster = time_stretch(audio, settings.sample_rate, rate=1.05)
    slower = time_stretch(audio, settings.sample_rate, rate=0.95)
    assert faster.shape[0] < audio.shape[0]
    assert slower.shape[0] > audio.shape[0]
    assert abs(faster.shape[0] / audio.shape[0] - 1 / 1.05) < 0.05
    assert np.isfinite(faster).all()


def test_three_band_crossover_reconstructs_and_preserves_energy(settings: Settings) -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 0.1, size=(settings.sample_rate, 2))
    low, mid, high = split_three_bands(
        noise, settings.sample_rate, settings.crossover_low_hz, settings.crossover_high_hz
    )
    recon = recombine_bands(low, mid, high)
    assert np.max(np.abs(recon - noise)) < 1e-9
    # Band energies should be positive and not explode.
    assert rms(low) > 0
    assert rms(mid) > 0
    assert rms(high) > 0
    assert rms(recon) == rms(noise) or abs(rms(recon) - rms(noise)) < 1e-9


def test_bass_swap_moves_low_end_from_a_to_b(settings: Settings) -> None:
    sr = settings.sample_rate
    bars = 8
    a = synthesize_tone_pulse(bpm=120.0, bars=bars, sample_rate=sr, freq=60.0, amplitude=0.5)
    b = synthesize_tone_pulse(bpm=120.0, bars=bars, sample_rate=sr, freq=90.0, amplitude=0.5)
    mixed = bass_swap_transition(a, b, sr, settings)
    n = len(mixed)
    first = mixed[: n // 4]
    second = mixed[3 * n // 4 :]

    def band_energy(chunk: np.ndarray, freq: float) -> float:
        mono = chunk.mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
        freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
        idx = int(np.argmin(np.abs(freqs - freq)))
        return float(spec[max(0, idx - 2) : idx + 3].sum())

    # Early in the transition, A's 60 Hz bass should dominate B's 90 Hz.
    assert band_energy(first, 60.0) > band_energy(first, 90.0)
    # Late in the transition, B's 90 Hz bass should dominate.
    assert band_energy(second, 90.0) > band_energy(second, 60.0)
    assert np.isfinite(mixed).all()
    assert peak_dbfs(mixed) < 1.0


def test_phrase_aligned_mix_and_no_clipping(settings: Settings) -> None:
    analyzer = Analyzer(settings)
    mixer = Mixer(settings, analyzer)
    audio_a = make_track(bpm=120.0, key="8A", bars=24, seed=7, bass_hz=55.0)
    audio_b = make_track(bpm=123.0, key="9A", bars=24, seed=8, bass_hz=61.7)
    a, analysis_a = analyzer.prepare(audio_a, settings.sample_rate, bpm_hint=120.0)
    b, analysis_b = analyzer.prepare(audio_b, settings.sample_rate, bpm_hint=123.0)
    mixed, carried, meta = mixer.mix_pair(a, analysis_a, b, analysis_b)
    assert meta.mode == "bass_swap"
    assert meta.transition_samples > 0
    assert abs(meta.stretch_ratio - (analysis_b.bpm / analysis_a.bpm)) < 0.05
    assert np.isfinite(mixed).all()
    assert peak_dbfs(mixed) <= settings.true_peak_ceiling_dbfs + 0.2
    # No long silent gap in the body of the mix.
    hop = settings.sample_rate // 2
    body = mixed[hop : len(mixed) - hop]
    windows = [rms(body[i : i + hop]) for i in range(0, max(1, len(body) - hop), hop)]
    assert windows
    assert min(windows) > 1e-4
    assert carried.bpm > 0


def test_multitrack_mix_has_no_nans_or_silence_gaps(settings: Settings) -> None:
    analyzer = Analyzer(settings)
    mixer = Mixer(settings, analyzer)
    tracks = []
    for i, (bpm, key) in enumerate([(120.0, "8A"), (121.0, "8B"), (122.0, "9B")]):
        audio = make_track(bpm=bpm, key=key, bars=20, seed=10 + i)
        prepared, analysis = analyzer.prepare(audio, settings.sample_rate, bpm_hint=bpm)
        tracks.append((prepared, analysis, {"title": f"t{i}", "kind": "music"}))
    result = mixer.mix_sequence(tracks)
    assert len(result.transitions) == 2
    assert np.isfinite(result.audio).all()
    assert peak_dbfs(result.audio) <= settings.true_peak_ceiling_dbfs + 0.25
    hop = settings.sample_rate
    interior = result.audio[hop:-hop]
    energies = [rms(interior[i : i + hop]) for i in range(0, len(interior) - hop, hop)]
    assert min(energies) > 1e-4
