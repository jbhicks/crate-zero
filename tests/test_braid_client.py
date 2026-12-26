from __future__ import annotations

import json

import httpx
import pytest

from crate_zero.braid_client import BraidApiAdapter, BraidClient, SyntheticTrackProvider
from crate_zero.config import Settings
from crate_zero.director import SetDirector


def test_adapter_payload_and_job_parsing() -> None:
    adapter = BraidApiAdapter()
    settings = Settings(strixite_enabled=False)
    plan = SetDirector(settings).plan_track()
    payload = adapter.build_generate_payload(plan, "ace")
    assert payload["model"] == "ace"
    assert payload["style"] == plan.prompt
    assert payload["duration_seconds"] == plan.duration_s
    assert adapter.parse_submit({"job_id": "abc", "id": "abc"}) == "abc"
    status, error = adapter.parse_status({"status": "succeeded"})
    assert status == "succeeded"
    assert error is None
    assert adapter.audio_url("abc") == "/v1/jobs/abc/audio"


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
    wav_bytes = _minimal_wav_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health/live":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/music/generations":
            body = json.loads(request.content.decode())
            assert body["model"] == "ace"
            return httpx.Response(
                202,
                json={
                    "id": "job1",
                    "job_id": "job1",
                    "status": "queued",
                    "status_url": "/v1/jobs/job1",
                    "audio_url": "/v1/jobs/job1/audio",
                },
            )
        if request.url.path == "/v1/jobs/job1":
            return httpx.Response(200, json={"id": "job1", "status": "succeeded"})
        if request.url.path == "/v1/jobs/job1/audio":
            return httpx.Response(200, content=wav_bytes, headers={"content-type": "audio/wav"})
        return httpx.Response(404, json={"error": "missing"})

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport, base_url="http://braid.test")
    braid = BraidClient(settings, client=client)
    plan = SetDirector(settings).plan_track(duration_s=8.0)
    track = await braid.generate(plan)
    assert track.job_id == "job1"
    assert track.audio.shape[1] == 2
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
