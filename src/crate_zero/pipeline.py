"""End-to-end demo, mix, and rolling radio pipelines."""

from __future__ import annotations

import asyncio
import json
import logging
import signal
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from crate_zero.analyzer import Analyzer, TrackAnalysis
from crate_zero.audio import has_nan_or_inf, load_wav, save_wav
from crate_zero.braid_client import (
    BraidClient,
    GeneratedTrack,
    LocalCrateProvider,
    SyntheticTrackProvider,
    TrackProvider,
)
from crate_zero.config import Settings
from crate_zero.director import SetDirector, StrixiteClient, TrackPlan
from crate_zero.mixer import MixResult, Mixer

logger = logging.getLogger(__name__)


def _cue_sheet(
    *,
    output: Path,
    settings: Settings,
    plans: list[TrackPlan],
    analyses: list[TrackAnalysis],
    mix: MixResult,
    sources: list[str],
) -> dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output": str(output),
        "sample_rate": settings.sample_rate,
        "target_lufs": settings.target_lufs,
        "transition_bars": settings.transition_bars,
        "duration_s": len(mix.audio) / float(settings.sample_rate),
        "tracks": [
            {
                "plan": plan.to_dict(),
                "analysis": analysis.to_dict(),
                "source": source,
                "cue": mix.track_cues[i] if i < len(mix.track_cues) else None,
            }
            for i, (plan, analysis, source) in enumerate(zip(plans, analyses, sources, strict=False))
        ],
        "transitions": [t.to_dict() for t in mix.transitions],
    }


def write_outputs(output: Path, mix: MixResult, cue: dict[str, Any], sample_rate: int) -> tuple[Path, Path]:
    wav_path = save_wav(output, mix.audio, sample_rate)
    cue_path = output.with_suffix(".json")
    cue_path.write_text(json.dumps(cue, indent=2), encoding="utf-8")
    return wav_path, cue_path


async def _maybe_enrich(settings: Settings, plans: list[TrackPlan]) -> list[TrackPlan]:
    if not settings.strixite_enabled:
        return plans
    try:
        async with StrixiteClient(settings) as client:
            if not await client.available():
                logger.info("strixite not reachable; using deterministic offline prompts")
                return plans
            enriched = []
            for plan in plans:
                enriched.append(await client.enrich(plan))
            return enriched
    except Exception as exc:  # noqa: BLE001
        logger.info("strixite enrichment skipped (%s)", exc)
        return plans


async def render_plans(
    settings: Settings,
    plans: list[TrackPlan],
    provider: TrackProvider,
) -> tuple[list[GeneratedTrack], list[np.ndarray], list[TrackAnalysis]]:
    analyzer = Analyzer(settings)
    generated: list[GeneratedTrack] = []
    prepared: list[np.ndarray] = []
    analyses: list[TrackAnalysis] = []
    for plan in plans:
        logger.info(
            "generating track %s (%s, %.1f BPM, %s)",
            plan.title,
            plan.kind,
            plan.bpm,
            plan.camelot_key,
        )
        track = await provider.generate(plan)
        audio, analysis = analyzer.prepare(track.audio, track.sample_rate, bpm_hint=plan.bpm)
        generated.append(track)
        prepared.append(audio)
        analyses.append(analysis)
        logger.info(
            "analyzed %s: bpm=%.2f key=%s lufs=%.2f downbeat=%d",
            plan.title,
            analysis.bpm,
            analysis.camelot_key,
            analysis.lufs,
            analysis.first_downbeat,
        )
    return generated, prepared, analyses


async def run_demo(
    settings: Settings,
    output: Path,
    tracks: int = 3,
    duration_s: float | None = None,
) -> dict[str, Any]:
    settings.ensure_dirs()
    director = SetDirector(settings)
    # Demo tracks are shorter than a full radio record so the offline path stays snappy.
    demo_duration = duration_s if duration_s is not None else min(settings.track_duration_s, 48.0)
    plans = director.plan_set(tracks, duration_s=demo_duration)
    plans = await _maybe_enrich(settings, plans)
    provider = SyntheticTrackProvider(settings)
    try:
        generated, prepared, analyses = await render_plans(settings, plans, provider)
    finally:
        await provider.aclose()

    mixer = Mixer(settings)
    sequence = [
        (
            audio,
            analysis,
            {
                "title": plan.title,
                "kind": plan.kind,
                "planned_bpm": plan.bpm,
                "planned_key": plan.camelot_key,
            },
        )
        for plan, audio, analysis in zip(plans, prepared, analyses, strict=True)
    ]
    mix = mixer.mix_sequence(sequence)
    if has_nan_or_inf(mix.audio):
        raise RuntimeError("demo mix contains NaN or Inf samples")
    cue = _cue_sheet(
        output=output,
        settings=settings,
        plans=plans,
        analyses=analyses,
        mix=mix,
        sources=[g.source for g in generated],
    )
    wav_path, cue_path = write_outputs(output, mix, cue, settings.sample_rate)
    logger.info("wrote demo mix %s and cue sheet %s", wav_path, cue_path)
    return cue


def run_mix_files(settings: Settings, inputs: list[Path], output: Path) -> dict[str, Any]:
    if len(inputs) < 1:
        raise ValueError("mix requires at least one WAV file")
    settings.ensure_dirs()
    analyzer = Analyzer(settings)
    mixer = Mixer(settings, analyzer)
    prepared: list[np.ndarray] = []
    analyses: list[TrackAnalysis] = []
    plans: list[TrackPlan] = []
    director = SetDirector(settings)
    for i, path in enumerate(inputs):
        audio, _sr = load_wav(path, target_sr=settings.sample_rate)
        audio, analysis = analyzer.prepare(audio, settings.sample_rate)
        plan = director.plan_track(
            bpm=analysis.bpm,
            camelot_key=analysis.camelot_key,
            duration_s=analysis.duration_s,
        )
        plan.title = path.stem
        plans.append(plan)
        prepared.append(audio)
        analyses.append(analysis)
        logger.info("loaded %s bpm=%.2f key=%s", path, analysis.bpm, analysis.camelot_key)

    sequence = [
        (audio, analysis, {"title": plan.title, "kind": "music", "path": str(path)})
        for plan, audio, analysis, path in zip(plans, prepared, analyses, inputs, strict=True)
    ]
    mix = mixer.mix_sequence(sequence)
    cue = _cue_sheet(
        output=output,
        settings=settings,
        plans=plans,
        analyses=analyses,
        mix=mix,
        sources=["file"] * len(inputs),
    )
    write_outputs(output, mix, cue, settings.sample_rate)
    return cue


class RadioStation:
    """Continuously generate, analyze, and mix a rolling crate."""

    def __init__(
        self,
        settings: Settings,
        provider: TrackProvider,
        *,
        max_tracks: int | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.max_tracks = max_tracks
        self._stop = asyncio.Event()

    def request_stop(self) -> None:
        logger.info("shutdown requested")
        self._stop.set()

    async def run(self) -> None:
        self.settings.ensure_dirs()
        director = SetDirector(self.settings)
        analyzer = Analyzer(self.settings)
        mixer = Mixer(self.settings, analyzer)
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self.request_stop)
            except NotImplementedError:
                pass

        current_audio: np.ndarray | None = None
        current_analysis: TrackAnalysis | None = None
        rendered = 0
        set_log: list[dict[str, Any]] = []

        logger.info("crate-zero radio starting (crate size %d)", self.settings.crate_size)
        try:
            while not self._stop.is_set():
                if self.max_tracks is not None and rendered >= self.max_tracks:
                    break
                plans = director.plan_next()
                plans = await _maybe_enrich(self.settings, plans)
                for plan in plans:
                    if self._stop.is_set():
                        break
                    track = await self.provider.generate(plan)
                    audio, analysis = analyzer.prepare(
                        track.audio, track.sample_rate, bpm_hint=plan.bpm
                    )
                    if current_audio is None or current_analysis is None:
                        current_audio = audio
                        current_analysis = analysis
                    else:
                        current_audio, current_analysis, transition = mixer.mix_pair(
                            current_audio,
                            current_analysis,
                            audio,
                            analysis,
                            force_crossfade=plan.kind == "breakdown",
                        )
                        logger.info(
                            "mixed transition %s -> %s mode=%s stretch=%.4f",
                            transition.key_a,
                            transition.key_b,
                            transition.mode,
                            transition.stretch_ratio,
                        )
                    rendered += 1
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                    out_path = self.settings.output_dir / f"live_{stamp}_{rendered:04d}.wav"
                    save_wav(out_path, current_audio, self.settings.sample_rate)
                    entry = {
                        "index": rendered,
                        "plan": plan.to_dict(),
                        "analysis": analysis.to_dict(),
                        "output": str(out_path),
                    }
                    set_log.append(entry)
                    log_path = self.settings.output_dir / "setlog.json"
                    log_path.write_text(json.dumps(set_log, indent=2), encoding="utf-8")
                    logger.info("rolling mix written to %s", out_path)
                    if self.max_tracks is not None and rendered >= self.max_tracks:
                        break
                # Keep the rolling buffer from growing without bound in Phase 1.
                if current_audio is not None and current_analysis is not None:
                    max_samples = int(self.settings.sample_rate * 60 * 12)
                    if len(current_audio) > max_samples:
                        trim = len(current_audio) - max_samples
                        current_audio = current_audio[trim:]
                        current_analysis = current_analysis.shift(-trim, new_length=len(current_audio))
        finally:
            await self.provider.aclose()
            logger.info("crate-zero radio stopped after %d tracks", rendered)


async def run_radio(
    settings: Settings,
    *,
    offline: bool = False,
    max_tracks: int | None = None,
) -> None:
    if offline:
        provider: TrackProvider = SyntheticTrackProvider(settings)
    else:
        client = BraidClient(settings)
        healthy = await client.health()
        if not healthy:
            await client.aclose()
            raise RuntimeError(
                f"braid-halo is not reachable at {settings.braid_url}; "
                "start braid-halo or pass --offline"
            )
        provider = client
    station = RadioStation(settings, provider, max_tracks=max_tracks)
    await station.run()
