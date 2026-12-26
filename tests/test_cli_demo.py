from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from crate_zero.audio import load_wav, peak_dbfs
from crate_zero.cli import app
from crate_zero.config import Settings
from crate_zero.pipeline import run_mix_files
import numpy as np


runner = CliRunner()


def test_demo_cli_end_to_end(tmp_path: Path) -> None:
    output = tmp_path / "demo_mix.wav"
    result = runner.invoke(
        app,
        [
            "demo",
            "--output",
            str(output),
            "--tracks",
            "2",
            "--duration",
            "20",
            "--log-level",
            "WARNING",
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.is_file()
    cue_path = output.with_suffix(".json")
    assert cue_path.is_file()
    cue = json.loads(cue_path.read_text(encoding="utf-8"))
    assert len(cue["tracks"]) >= 2
    assert cue["transitions"]
    audio, sr = load_wav(output, target_sr=48000)
    assert sr == 48000
    assert audio.shape[1] == 2
    assert np.isfinite(audio).all()
    assert peak_dbfs(audio) <= -0.7
    assert cue["duration_s"] > 10.0


def test_mix_cli_two_wavs(tmp_path: Path, wav_pair: tuple[Path, Path], settings: Settings) -> None:
    a, b = wav_pair
    output = tmp_path / "file_mix.wav"
    cue = run_mix_files(settings, [a, b], output)
    assert output.is_file()
    assert len(cue["transitions"]) == 1
    audio, _sr = load_wav(output, target_sr=settings.sample_rate)
    assert np.isfinite(audio).all()
    result = runner.invoke(
        app,
        ["mix", str(a), str(b), "--output", str(tmp_path / "cli_mix.wav"), "--log-level", "WARNING"],
    )
    assert result.exit_code == 0, result.output
