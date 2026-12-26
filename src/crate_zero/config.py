"""Configuration loading from YAML files and environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_CONFIG_NAMES = (
    "crate-zero.yaml",
    "crate-zero.yml",
    "config.yaml",
    "config.yml",
)


class BpmRange(BaseModel):
    min: float = 118.0
    max: float = 128.0

    @field_validator("max")
    @classmethod
    def _max_ge_min(cls, value: float, info: Any) -> float:
        min_bpm = info.data.get("min", 118.0)
        if value < min_bpm:
            raise ValueError("bpm_range.max must be >= bpm_range.min")
        return value


class Settings(BaseSettings):
    """Runtime settings for crate-zero Phase 1."""

    model_config = SettingsConfigDict(
        env_prefix="CRATE_ZERO_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    braid_url: str = "http://127.0.0.1:8005"
    braid_api_token: str | None = None
    braid_model: str = "ace"
    braid_poll_interval_s: float = 1.0
    braid_timeout_s: float = 300.0
    braid_max_duration_s: float = 240.0

    strixite_url: str = "http://127.0.0.1:5300/v1"
    strixite_api_key: str | None = None
    strixite_model: str = "qwen4-35b-a3b"
    strixite_enabled: bool = True
    strixite_timeout_s: float = 30.0

    target_lufs: float = -14.0
    true_peak_ceiling_dbfs: float = -1.0
    sample_rate: int = 48000
    channels: int = 2

    bpm_range: BpmRange = Field(default_factory=BpmRange)
    starting_bpm: float | None = None
    starting_camelot_key: str = "8A"
    genre: str = "melodic techno"
    mood: str = "driving night-time groove"
    instrumental: bool = False

    transition_bars: int = 16
    intro_bars: int = 16
    outro_bars: int = 16
    beats_per_bar: int = 4
    track_duration_s: float = 96.0
    crate_size: int = 4

    beatmatch_window: float = 0.06
    bpm_jump_threshold: float = 6.0
    bpm_nudge_max: float = 2.0
    breakdown_duration_s: float = 24.0
    bass_swap_ms: float = 35.0
    crossover_low_hz: float = 200.0
    crossover_high_hz: float = 2500.0

    crate_dir: Path = Path("crate")
    output_dir: Path = Path("output")
    log_level: str = "INFO"

    @field_validator("starting_camelot_key")
    @classmethod
    def _normalize_key(cls, value: str) -> str:
        key = value.strip().upper()
        if len(key) < 2 or key[-1] not in {"A", "B"}:
            raise ValueError(f"invalid Camelot key: {value}")
        number = int(key[:-1])
        if number < 1 or number > 12:
            raise ValueError(f"invalid Camelot key: {value}")
        return f"{number}{key[-1]}"

    @field_validator("transition_bars", "intro_bars", "outro_bars")
    @classmethod
    def _positive_bars(cls, value: int) -> int:
        if value < 1:
            raise ValueError("bar counts must be >= 1")
        return value

    @property
    def start_bpm(self) -> float:
        if self.starting_bpm is not None:
            return float(self.starting_bpm)
        return (self.bpm_range.min + self.bpm_range.max) / 2.0

    def ensure_dirs(self) -> None:
        self.crate_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config file {path} must contain a mapping")
    return data


def find_config_file(explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        return explicit
    env_path = os.environ.get("CRATE_ZERO_CONFIG")
    if env_path:
        return Path(env_path)
    cwd = Path.cwd()
    for name in DEFAULT_CONFIG_NAMES:
        candidate = cwd / name
        if candidate.is_file():
            return candidate
    home_cfg = Path.home() / ".config" / "crate-zero" / "config.yaml"
    if home_cfg.is_file():
        return home_cfg
    return None


def _coerce_yaml(data: dict[str, Any]) -> dict[str, Any]:
    coerced = dict(data)
    bpm = coerced.get("bpm_range")
    if isinstance(bpm, (list, tuple)) and len(bpm) == 2:
        coerced["bpm_range"] = {"min": float(bpm[0]), "max": float(bpm[1])}
    for key in ("crate_dir", "output_dir"):
        if key in coerced and coerced[key] is not None:
            coerced[key] = Path(coerced[key])
    return coerced


def load_settings(
    config_path: Path | str | None = None,
    overrides: dict[str, Any] | None = None,
) -> Settings:
    """Load settings from YAML, then environment variables, then explicit overrides."""

    yaml_data: dict[str, Any] = {}
    path = find_config_file(Path(config_path) if config_path else None)
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(f"config file not found: {path}")
        yaml_data = _coerce_yaml(_read_yaml(path))

    merged = {**yaml_data, **(overrides or {})}
    # Environment variables still win over YAML because BaseSettings reads env
    # after init kwargs only if we construct with _env_file. Passing YAML as
    # init kwargs would override env. Apply YAML first, then let env fill gaps
    # by constructing Settings twice: env-only defaults, then overlay YAML for
    # keys that were not provided via the environment.
    env_settings = Settings()
    env_keys = {
        field_name
        for field_name in Settings.model_fields
        if f"CRATE_ZERO_{field_name.upper()}" in os.environ
        or (
            field_name == "bpm_range"
            and (
                "CRATE_ZERO_BPM_RANGE__MIN" in os.environ
                or "CRATE_ZERO_BPM_RANGE__MAX" in os.environ
            )
        )
    }
    init_data = dict(merged)
    for key in env_keys:
        init_data.pop(key, None)
        if key in env_settings.model_fields:
            init_data[key] = getattr(env_settings, key)
    # Nested bpm_range from env
    if "bpm_range" in env_keys:
        init_data["bpm_range"] = env_settings.bpm_range
    settings = Settings(**init_data) if init_data else env_settings
    # Re-apply env on top so CRATE_ZERO_* always wins.
    final = settings.model_dump()
    env_dump = env_settings.model_dump()
    for key in env_keys:
        final[key] = env_dump[key]
    if overrides:
        final.update(overrides)
    return Settings(**final)
