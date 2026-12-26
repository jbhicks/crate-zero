from __future__ import annotations

import json

import httpx
import pytest

from crate_zero.braid_client import (
    INSTRUMENTAL_LYRICS,
    BraidApiAdapter,
    BraidClient,
    SyntheticTrackProvider,
)
from crate_zero.config import Settings
from crate_zero.director import SetDirector


def test_adapter_payload_matches_live_contract() -> None:
    adapter = BraidApiAdapter()
    settings = Settings(strixite_enabled=False, starting_bpm=124.0, instrumental=True)
    plan = SetDirector(settings).plan_track()
    payload = adapter.build_generate_payload(plan, "ace")
    assert set(payload) == {
        "model",
        "style",
        "lyrics",
        "duration_seconds",
        "seed",
        "generate_score",
    }
    assert payload["model"] == "ace"
    assert payload["generate_score"] is True
    assert payload["lyrics"] == INSTRUMENTAL_LYRICS
    assert "bpm" not in payload
    assert "key" not in payload
    assert "prompt" not in payload
    assert "124 BPM" in payload["style"]
    assert plan.musical_key in payload["style"]
    assert 0 < payload["duration_seconds"] <= 240
    job = adapter.parse_submit(
        {
            "id": "abc",
            "job_id": "abc",
            "model": "ace",
            "status": "queued",
            "created_at": 1.0,
            "status_url": "/v1/jobs/abc",
            "audio_url": "/v1/jobs/abc/audio",
        }
    )
    assert job.job_id == "abc"
    assert job.status_url == "/v1/jobs/abc"
    succeeded = adapter.parse_status(
        {
            "id": "abc",
            "status": "succeeded",
            "metrics": {"total_sec": 78.3, "audio_duration_sec": 180.0, "rtf": 0.435},
        }
    )
    assert succeeded.status == "succeeded"
    assert succeeded.metrics is not None
    assert succeeded.metrics["rtf"] == 0.435
    failed = adapter.parse_status({"id": "abc", "status": "failed", "error": "boom"})
    assert failed.error == "boom"
    assert adapter.parse_health({"status": "ok", "engine": "braid-halo"})
    assert not adapter.parse_health({"status": "ok"})
    assert adapter.health_path == "/health"
    assert adapter.audio_url("abc") == "/v1/jobs/abc/audio"


def test_adapter_clamps_duration_and_embeds_style() -> None:
    adapter = BraidApiAdapter()
    settings = Settings(strixite_enabled=False)
    plan = SetDirector(settings).plan_track(duration_s=300.0)
    payload = adapter.build_generate_payload(plan, "ace", max_duration_s=240.0)
    assert payload["duration_seconds"] == 240.0
    with pytest.raises(ValueError):
        adapter.clamp_duration(0)
    vocal = SetDirector(Settings(strixite_enabled=False, instrumental=False)).plan_track()
    vocal_payload = adapter.build_generate_payload(vocal, "ace")
    assert vocal_payload["lyrics"] != INSTRUMENTAL_LYRICS
    assert vocal_payload["lyrics"]


def test_default_braid_url_is_omarchy_port() -> None:
    assert Settings().braid_url == "http://127.0.0.1:8005"


@pytest.mark.asyncio
async def test_synthetic_provider_writes_wav(settings: Settings) -> None:
    plan = SetDirector(settings).plan_track(duration_s=16.0)
    provider = SyntheticTrackProvider(settings)
    track = await provider.generate(plan)
    assert track.audio.shape[1] == 2
    assert track.path is not None and track.path.is_file()
    assert track.source == "synthetic"


@pytest.mark.asyncio
async def test_braid_client_polls_job(settings: Settings, tmp_path) -> None:
    settings.crate_dir = tmp_path / "crate"
    settings.braid_url = "http://127.0.0.1:8005"
    wav_bytes = _minimal_wav_bytes()
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "engine": "braid-halo"})
        if request.url.path == "/v1/music/generations":
            body = json.loads(request.content.decode())
            seen["payload"] = body
            assert body["model"] == "ace"
            assert "style" in body
            assert "lyrics" in body
            assert "duration_seconds" in body
            assert "prompt" not in body
            assert "bpm" not in body
            assert "key" not in body
            return httpx.Response(
                202,
                json={
                    "id": "job1",
                    "job_id": "job1",
                    "model": "ace",
                    "status": "queued",
                    "created_at": 1.0,
                    "status_url": "/v1/jobs/job1",
                    "audio_url": "/v1/jobs/job1/audio",
                },
            )
        if request.url.path == "/v1/jobs/job1" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "id": "job1",
                    "job_id": "job1",
                    "status": "succeeded",
                    "metrics": {"total_sec": 12.0, "audio_duration_sec": 8.0, "rtf": 1.5},
                },
            )
        if request.url.path == "/v1/jobs/job1/audio":
            return httpx.Response(200, content=wav_bytes, headers={"content-type": "audio/wav"})
        if request.url.path == "/v1/jobs/job1" and request.method == "DELETE":
            return httpx.Response(200, json={"id": "job1", "status": "cancelled"})
        return httpx.Response(404, json={"error": "missing"})

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport, base_url="http://braid.test")
    braid = BraidClient(settings, client=client)
    assert await braid.health()
    plan = SetDirector(settings).plan_track(duration_s=8.0)
    track = await braid.generate(plan)
    assert track.job_id == "job1"
    assert track.audio.shape[1] == 2
    assert track.metrics is not None
    assert track.metrics["audio_duration_sec"] == 8.0
    cancelled = await braid.cancel("job1")
    assert cancelled["status"] == "cancelled"
    await client.aclose()


@pytest.mark.asyncio
async def test_cancel_running_job_is_conflict(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(409, json={"error": "job already running"})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport, base_url="http://braid.test")
    braid = BraidClient(settings, client=client)
    with pytest.raises(RuntimeError, match="cannot be cancelled"):
        await braid.cancel("running-job")
    await client.aclose()


def _minimal_wav_bytes() -> bytes:
    import io

    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    audio = np.zeros((4800, 2), dtype=np.float32)
    audio[100:200] = 0.1
    sf.write(buf, audio, 48000, format="WAV")
    return buf.getvalue()
