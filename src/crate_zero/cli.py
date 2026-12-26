"""crate-zero command-line interface."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Optional

import typer

from crate_zero.config import load_settings
from crate_zero.pipeline import run_demo, run_mix_files, run_radio

app = typer.Typer(
    name="crate-zero",
    help="Always-on local generative AI DJ radio for AMD Strix Halo.",
    no_args_is_help=True,
    add_completion=False,
)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _settings(config: Optional[Path], log_level: Optional[str] = None):
    settings = load_settings(config)
    _configure_logging(log_level or settings.log_level)
    return settings


@app.command()
def demo(
    output: Path = typer.Option(..., "--output", "-o", help="Mixed WAV output path."),
    tracks: int = typer.Option(3, "--tracks", "-n", min=1, help="Number of music tracks."),
    duration: Optional[float] = typer.Option(
        None, "--duration", help="Per-track duration in seconds (demo default: 48)."
    ),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config path."),
    log_level: Optional[str] = typer.Option(None, "--log-level"),
) -> None:
    """Synthesize beat-locked tracks and render a full offline DJ mix."""

    settings = _settings(config, log_level)
    cue = asyncio.run(run_demo(settings, output, tracks=tracks, duration_s=duration))
    typer.echo(f"wrote {output} ({cue['duration_s']:.2f}s) and {output.with_suffix('.json')}")


@app.command()
def mix(
    inputs: list[Path] = typer.Argument(..., help="Input WAV files to DJ-mix."),
    output: Path = typer.Option(..., "--output", "-o", help="Mixed WAV output path."),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    log_level: Optional[str] = typer.Option(None, "--log-level"),
) -> None:
    """Analyze and DJ-mix existing WAV files end-to-end."""

    settings = _settings(config, log_level)
    missing = [str(p) for p in inputs if not p.is_file()]
    if missing:
        raise typer.BadParameter(f"input files not found: {', '.join(missing)}")
    cue = run_mix_files(settings, inputs, output)
    typer.echo(f"wrote {output} ({cue['duration_s']:.2f}s) and {output.with_suffix('.json')}")


@app.command()
def run(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    offline: bool = typer.Option(
        False, "--offline", help="Use the synthetic provider instead of braid-halo."
    ),
    max_tracks: Optional[int] = typer.Option(
        None, "--max-tracks", help="Stop after N rendered tracks (omit for continuous)."
    ),
    log_level: Optional[str] = typer.Option(None, "--log-level"),
) -> None:
    """Connect to braid-halo and continuously render beatmatched transitions."""

    settings = _settings(config, log_level)
    try:
        asyncio.run(run_radio(settings, offline=offline, max_tracks=max_tracks))
    except KeyboardInterrupt:
        typer.echo("shutting down")


@app.callback()
def _main() -> None:
    """crate-zero Phase 1: Set Director, analyzer, and Tier 1 bass-swap mixer."""
