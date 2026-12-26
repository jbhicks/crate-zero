from __future__ import annotations

from pathlib import Path

from crate_zero.config import Settings, load_settings


def test_defaults() -> None:
    settings = Settings()
    assert settings.braid_url == "http://127.0.0.1:8005"
    assert settings.strixite_url == "http://127.0.0.1:5300/v1"
    assert settings.target_lufs == -14.0
    assert settings.sample_rate == 48000
    assert settings.transition_bars == 16
    assert settings.starting_camelot_key == "8A"


def test_yaml_and_env_override(tmp_path: Path, monkeypatch) -> None:
    cfg = tmp_path / "crate-zero.yaml"
    cfg.write_text(
        "\n".join(
            [
                "braid_url: http://127.0.0.1:9000",
                "target_lufs: -16.0",
                "bpm_range: [120, 126]",
                "starting_camelot_key: 9A",
                "genre: deep house",
                "crate_dir: mycrate",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CRATE_ZERO_TARGET_LUFS", "-13.5")
    monkeypatch.setenv("CRATE_ZERO_SAMPLE_RATE", "48000")
    settings = load_settings(cfg)
    assert settings.braid_url == "http://127.0.0.1:9000"
    assert settings.target_lufs == -13.5
    assert settings.bpm_range.min == 120.0
    assert settings.bpm_range.max == 126.0
    assert settings.starting_camelot_key == "9A"
    assert settings.genre == "deep house"
    assert settings.crate_dir == Path("mycrate")
