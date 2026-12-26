from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from crate_zero.audio import save_wav
from crate_zero.config import Settings
from crate_zero.synthetic import SyntheticSpec, synthesize_track


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        crate_dir=tmp_path / "crate",
        output_dir=tmp_path / "output",
        sample_rate=48000,
        target_lufs=-14.0,
        transition_bars=8,
        intro_bars=4,
        outro_bars=4,
        track_duration_s=24.0,
        strixite_enabled=False,
        bpm_range={"min": 118.0, "max": 128.0},
        starting_bpm=120.0,
        starting_camelot_key="8A",
    )


@pytest.fixture
def sr() -> int:
    return 48000


def make_track(
    *,
    bpm: float = 120.0,
    key: str = "8A",
    bars: int = 24,
    seed: int = 1,
    sample_rate: int = 48000,
    bass_hz: float | None = None,
) -> np.ndarray:
    return synthesize_track(
        SyntheticSpec(
            bpm=bpm,
            camelot_key=key,
            bars=bars,
            sample_rate=sample_rate,
            seed=seed,
            bass_hz=bass_hz,
            intro_bars=4,
            outro_bars=4,
        )
    )


@pytest.fixture
def track_a() -> np.ndarray:
    return make_track(bpm=120.0, key="8A", bars=24, seed=1, bass_hz=55.0)


@pytest.fixture
def track_b() -> np.ndarray:
    return make_track(bpm=122.0, key="8B", bars=24, seed=2, bass_hz=82.4)


@pytest.fixture
def wav_pair(tmp_path: Path, track_a: np.ndarray, track_b: np.ndarray, sr: int) -> tuple[Path, Path]:
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    save_wav(a, track_a, sr)
    save_wav(b, track_b, sr)
    return a, b
