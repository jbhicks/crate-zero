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


class TrackProvider(Protocol):
    async def generate(self, plan: TrackPlan) -> GeneratedTrack: ...

    async def aclose(self) -> None: ...


class BraidApiAdapter:
    """Isolated braid-halo route and JSON field mapping.

    Adjust these paths and field names if the live omarchy API differs.
    Current mapping follows braid-halo `POST /v1/music/generations`.
    """

    generate_path = "/v1/music/generations"
    job_path = "/v1/jobs/{job_id}"
    audio_path = "/v1/jobs/{job_id}/audio"
    health_path = "/health/live"

    def build_generate_payload(self, plan: TrackPlan, model: str) -> dict[str, Any]:
        lyrics = "" if plan.instrumental else plan.lyrics
        return {
            "model": model,
            "style": plan.prompt,
            "prompt": plan.prompt,
            "lyrics": lyrics,
            "duration_seconds": plan.duration_s,
            "duration": plan.duration_s,
            "seed": plan.seed,
            "generate_score": True,
        }

    def parse_submit(self, data: dict[str, Any]) -> str:
        job_id = data.get("job_id") or data.get("id")
        if not job_id:
            raise ValueError(f"braid submit response missing job id: {data}")
        return str(job_id)

    def parse_status(self, data: dict[str, Any]) -> tuple[str, str | None]:
        status = str(data.get("status") or "unknown")
        error = data.get("error")
        return status, str(error) if error else None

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
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    async def generate(self, plan: TrackPlan) -> GeneratedTrack:
        client = await self._ensure_client()
        payload = self.adapter.build_generate_payload(plan, self.settings.braid_model)
        response = await client.post(self.adapter.generate_path, json=payload)
        response.raise_for_status()
        job_id = self.adapter.parse_submit(response.json())
        logger.info("braid job %s submitted for %s", job_id, plan.title)

        deadline = asyncio.get_event_loop().time() + self.settings.braid_timeout_s
        while True:
            status_resp = await client.get(self.adapter.job_url(job_id))
            status_resp.raise_for_status()
            status, error = self.adapter.parse_status(status_resp.json())
            if status == "succeeded":
                break
            if status in {"failed", "cancelled"}:
                raise RuntimeError(f"braid job {job_id} {status}: {error}")
            if asyncio.get_event_loop().time() > deadline:
                raise TimeoutError(f"braid job {job_id} timed out")
            await asyncio.sleep(self.settings.braid_poll_interval_s)

        audio_resp = await client.get(self.adapter.audio_url(job_id))
        audio_resp.raise_for_status()
        self.settings.crate_dir.mkdir(parents=True, exist_ok=True)
        path = self.settings.crate_dir / f"{plan.index:04d}_{plan.kind}_{job_id[:8]}.wav"
        path.write_bytes(audio_resp.content)
        audio, sr = load_wav(path, target_sr=self.settings.sample_rate)
        return GeneratedTrack(
            plan=plan,
            audio=audio,
            sample_rate=sr,
            path=path,
            job_id=job_id,
            source="braid-halo",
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
