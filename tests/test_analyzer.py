from __future__ import annotations

import numpy as np

from crate_zero.analyzer import Analyzer, measure_lufs, normalize_loudness
from crate_zero.audio import true_peak_dbfs
from crate_zero.config import Settings
from tests.conftest import make_track


def test_bpm_and_downbeat_detection(settings: Settings) -> None:
    audio = make_track(bpm=120.0, key="8A", bars=16, seed=3)
    analyzer = Analyzer(settings)
    analysis = analyzer.analyze_array(audio, settings.sample_rate, bpm_hint=120.0)
    assert abs(analysis.bpm - 120.0) < 3.0
    assert len(analysis.beat_samples) >= 16
    assert len(analysis.downbeat_samples) >= 4
    # Downbeats should land near bar starts: multiples of 4 beats at 120 BPM = 2.0 s.
    bar_samples = int(round(4 * 60.0 / 120.0 * settings.sample_rate))
    first = analysis.first_downbeat
    # First downbeat should be near the start of the track (within one beat).
    beat = int(round(60.0 / 120.0 * settings.sample_rate))
    assert first < beat * 2
    if len(analysis.downbeat_samples) >= 3:
        gaps = np.diff(analysis.downbeat_samples[:6])
        assert abs(float(np.median(gaps)) - bar_samples) < beat * 0.35
    assert analysis.phrase_8_samples
    assert analysis.phrase_16_samples
    assert analysis.camelot_key[-1] in {"A", "B"}


def test_lufs_normalization(settings: Settings) -> None:
    audio = make_track(bpm=124.0, key="9A", bars=12, seed=4)
    quiet = audio * 0.1
    normalized, lufs, peak = normalize_loudness(
        quiet,
        settings.sample_rate,
        target_lufs=settings.target_lufs,
        ceiling_dbfs=settings.true_peak_ceiling_dbfs,
    )
    measured = measure_lufs(normalized, settings.sample_rate)
    assert abs(measured - settings.target_lufs) < 1.5 or peak <= settings.true_peak_ceiling_dbfs + 0.2
    assert true_peak_dbfs(normalized) <= settings.true_peak_ceiling_dbfs + 0.15
    assert np.isfinite(normalized).all()
    assert lufs < 0


def test_prepare_sets_target_loudness(settings: Settings) -> None:
    audio = make_track(bpm=120.0, bars=12, seed=5) * 0.2
    analyzer = Analyzer(settings)
    prepared, analysis = analyzer.prepare(audio, settings.sample_rate, bpm_hint=120.0)
    assert abs(analysis.lufs - settings.target_lufs) < 2.0 or analysis.true_peak_dbfs <= -0.8
    assert prepared.shape[1] == 2
    assert not np.isnan(prepared).any()
