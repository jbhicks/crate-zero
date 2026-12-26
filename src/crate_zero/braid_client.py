"""Async braid-halo client plus offline crate/synthetic providers."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx
import numpy as np

from crate_zero.audio import load_wav, save_wav
from crate_zero.config import Settings
from crate_zero.director import TrackPlan
from crate_zero.synthetic import SyntheticSpec, synthesize_track

logger = logging.getLogger(__name__)


@dataclass
class GeneratedTrack:
    plan: TrackPlan
    audio: np.ndarray
    sample_rate: int
    path: Path | None = None
    job_id: str | None = None
    source: str = "unknown"
    metrics: dict[str, Any] | None = None


class TrackProvider(Protocol):
    async def generate(self, plan: TrackPlan) -> GeneratedTrack: ...

    async def aclose(self) -> None: ...


INSTRUMENTAL_LYRICS = "[Instrumental]"
BRAID_MAX_DURATION_S = 240.0
VALID_JOB_STATUSES = frozenset({"queued", "running", "succeeded", "failed", "cancelled"})


@dataclass
class BraidJob:
    job_id: str
    status: str
    status_url: str
    audio_url: str
    model: str = "ace"
    error: str | None = None
    metrics: dict[str, Any] | None = None
    raw: dict[str, Any] | None = None


class BraidApiAdapter:
    """braid-halo v0.1.0 HTTP mapping verified on omarchy (no auth).

    Tempo and key are not JSON fields; they must be embedded in `style`.
    """

    generate_path = "/v1/music/generations"
    job_path = "/v1/jobs/{job_id}"
    audio_path = "/v1/jobs/{job_id}/audio"
    health_path = "/health"
    max_duration_s = BRAID_MAX_DURATION_S

    def clamp_duration(self, duration_s: float, max_duration_s: float | None = None) -> float:
        limit = float(max_duration_s if max_duration_s is not None else self.max_duration_s)
        duration = float(duration_s)
        if duration <= 0:
            raise ValueError(f"duration_seconds must be > 0, got {duration_s}")
        return min(duration, limit)

    def build_style(self, plan: TrackPlan) -> str:
        """Embed BPM and musical key in style; braid-halo has no bpm/key fields."""

        style = (plan.prompt or "").strip()
        bpm_token = f"{plan.bpm:.0f} BPM"
        key_token = plan.musical_key
        prefix_parts: list[str] = []
        if bpm_token.lower() not in style.lower() and f"{plan.bpm:.1f} bpm" not in style.lower():
            prefix_parts.append(bpm_token)
        if key_token.lower() not in style.lower():
            prefix_parts.append(f"in {key_token}")
        if plan.instrumental and "instrumental" not in style.lower():
            prefix_parts.append("instrumental")
        if prefix_parts:
            prefix = " ".join(prefix_parts)
            style = f"{prefix}, {style}" if style else prefix
        return style

    def build_lyrics(self, plan: TrackPlan) -> str:
        if plan.instrumental or plan.kind == "breakdown":
            return INSTRUMENTAL_LYRICS
        lyrics = (plan.lyrics or "").strip()
        return lyrics if lyrics else INSTRUMENTAL_LYRICS

    def build_generate_payload(
        self,
        plan: TrackPlan,
        model: str,
        max_duration_s: float | None = None,
    ) -> dict[str, Any]:
        return {
            "model": model,
            "style": self.build_style(plan),
            "lyrics": self.build_lyrics(plan),
            "duration_seconds": self.clamp_duration(plan.duration_s, max_duration_s),
            "seed": int(plan.seed),
            "generate_score": True,
        }

    def parse_health(self, data: dict[str, Any]) -> bool:
        return data.get("status") == "ok" and data.get("engine") == "braid-halo"

    def parse_submit(self, data: dict[str, Any]) -> BraidJob:
        job_id = data.get("job_id") or data.get("id")
        if not job_id:
            raise ValueError(f"braid submit response missing job id: {data}")
        job_id = str(job_id)
        return BraidJob(
            job_id=job_id,
            status=str(data.get("status") or "queued"),
            status_url=str(data.get("status_url") or self.job_url(job_id)),
            audio_url=str(data.get("audio_url") or self.audio_url(job_id)),
            model=str(data.get("model") or "ace"),
            raw=data,
        )

    def parse_status(self, data: dict[str, Any]) -> BraidJob:
        job_id = str(data.get("job_id") or data.get("id") or "")
        status = str(data.get("status") or "unknown")
        error = data.get("error")
        metrics = data.get("metrics")
        return BraidJob(
            job_id=job_id,
            status=status,
            status_url=str(data.get("status_url") or (self.job_url(job_id) if job_id else "")),
            audio_url=str(data.get("audio_url") or (self.audio_url(job_id) if job_id else "")),
            model=str(data.get("model") or "ace"),
            error=str(error) if error else None,
            metrics=metrics if isinstance(metrics, dict) else None,
            raw=data,
        )

    def job_url(self, job_id: str) -> str:
        return self.job_path.format(job_id=job_id)

    def audio_url(self, job_id: str) -> str:
        return self.audio_path.format(job_id=job_id)


class BraidClient:
    """Async HTTP client for ACE Music generation on braid-halo."""

    def __init__(
        self,
        settings: Settings,
        adapter: BraidApiAdapter | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.adapter = adapter or BraidApiAdapter()
        self._client = client
        self._owns_client = client is None

    async def __aenter__(self) -> "BraidClient":
        await self._ensure_client()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = {}
            if self.settings.braid_api_token:
                headers["Authorization"] = f"Bearer {self.settings.braid_api_token}"
            # Live braid-halo v0.1.0 on omarchy has no auth; token is optional.
            self._client = httpx.AsyncClient(
                base_url=self.settings.braid_url.rstrip("/"),
                headers=headers,
                timeout=self.settings.braid_timeout_s,
            )
        return self._client

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def health(self) -> bool:
        client = await self._ensure_client()
        try:
            response = await client.get(self.adapter.health_path)
            if response.status_code != 200:
                return False
            return self.adapter.parse_health(response.json())
        except (httpx.HTTPError, ValueError):
            return False

    async def cancel(self, job_id: str) -> dict[str, Any]:
        """Cancel a queued job. Running jobs return HTTP 409."""

        client = await self._ensure_client()
        response = await client.delete(self.adapter.job_url(job_id))
        if response.status_code == 409:
            raise RuntimeError(f"braid job {job_id} cannot be cancelled: {response.text}")
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else {"id": job_id, "status": "cancelled"}

    async def generate(self, plan: TrackPlan) -> GeneratedTrack:
        client = await self._ensure_client()
        payload = self.adapter.build_generate_payload(
            plan,
            self.settings.braid_model,
            max_duration_s=self.settings.braid_max_duration_s,
        )
        response = await client.post(self.adapter.generate_path, json=payload)
        if response.status_code != 202:
            response.raise_for_status()
            raise RuntimeError(
                f"braid submit expected HTTP 202, got {response.status_code}: {response.text}"
            )
        job = self.adapter.parse_submit(response.json())
        logger.info("braid job %s submitted for %s", job.job_id, plan.title)

        deadline = asyncio.get_event_loop().time() + self.settings.braid_timeout_s
        while True:
            status_resp = await client.get(job.status_url)
            status_resp.raise_for_status()
            job = self.adapter.parse_status(status_resp.json())
            if job.status == "succeeded":
                break
            if job.status in {"failed", "cancelled"}:
                raise RuntimeError(f"braid job {job.job_id} {job.status}: {job.error}")
            if asyncio.get_event_loop().time() > deadline:
                if job.status == "queued":
                    try:
                        await self.cancel(job.job_id)
                    except Exception as exc:  # noqa: BLE001
                        logger.info("could not cancel timed-out job %s: %s", job.job_id, exc)
                raise TimeoutError(f"braid job {job.job_id} timed out")
            await asyncio.sleep(self.settings.braid_poll_interval_s)

        audio_resp = await client.get(job.audio_url)
        audio_resp.raise_for_status()
        self.settings.crate_dir.mkdir(parents=True, exist_ok=True)
        path = self.settings.crate_dir / f"{plan.index:04d}_{plan.kind}_{job.job_id[:8]}.wav"
        path.write_bytes(audio_resp.content)
        audio, sr = load_wav(path, target_sr=self.settings.sample_rate)
        if job.metrics:
            logger.info(
                "braid job %s metrics total_sec=%s audio_duration_sec=%s rtf=%s",
                job.job_id,
                job.metrics.get("total_sec"),
                job.metrics.get("audio_duration_sec"),
                job.metrics.get("rtf"),
            )
        return GeneratedTrack(
            plan=plan,
            audio=audio,
            sample_rate=sr,
            path=path,
            job_id=job.job_id,
            source="braid-halo",
            metrics=job.metrics,
        )


class SyntheticTrackProvider:
    """Offline provider that renders beat-locked synthetic WAVs from a plan."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def generate(self, plan: TrackPlan) -> GeneratedTrack:
        bars = max(
            plan.intro_bars + plan.outro_bars + 8,
            int(round(plan.duration_s * plan.bpm / (60.0 * self.settings.beats_per_bar))),
        )
        if plan.kind == "breakdown":
            bars = max(8, int(round(plan.duration_s * plan.bpm / (60.0 * 4.0))))
        audio = synthesize_track(
            SyntheticSpec(
                bpm=plan.bpm,
                camelot_key=plan.camelot_key,
                bars=bars,
                sample_rate=self.settings.sample_rate,
                seed=plan.seed,
                intro_bars=min(plan.intro_bars, max(2, bars // 4)),
                outro_bars=min(plan.outro_bars, max(2, bars // 4)),
                energy=plan.energy,
                title=plan.title,
            )
        )
        self.settings.crate_dir.mkdir(parents=True, exist_ok=True)
        path = self.settings.crate_dir / f"{plan.index:04d}_{plan.kind}_synth.wav"
        save_wav(path, audio, self.settings.sample_rate)
        return GeneratedTrack(
            plan=plan,
            audio=audio,
            sample_rate=self.settings.sample_rate,
            path=path,
            source="synthetic",
        )

    async def aclose(self) -> None:
        return None


class LocalCrateProvider:
    """Serve already-rendered WAV files from the crate directory in name order."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._paths = sorted(settings.crate_dir.glob("*.wav"))
        self._index = 0

    async def generate(self, plan: TrackPlan) -> GeneratedTrack:
        if self._index >= len(self._paths):
            raise FileNotFoundError(f"no more WAV files in {self.settings.crate_dir}")
        path = self._paths[self._index]
        self._index += 1
        audio, sr = load_wav(path, target_sr=self.settings.sample_rate)
        return GeneratedTrack(
            plan=plan,
            audio=audio,
            sample_rate=sr,
            path=path,
            source="local-crate",
        )

    async def aclose(self) -> None:
        return None
