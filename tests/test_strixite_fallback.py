from __future__ import annotations

import httpx
import pytest

from crate_zero.config import Settings
from crate_zero.director import SetDirector, StrixiteClient


@pytest.mark.asyncio
async def test_strixite_unreachable_falls_back(settings: Settings) -> None:
    settings.strixite_enabled = True
    plan = SetDirector(settings).plan_track()

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport, base_url="http://strixite.test/v1")
    async with StrixiteClient(settings, client=client) as strixite:
        enriched = await strixite.enrich(plan)
    assert enriched.prompt == plan.prompt
    assert enriched.lyrics == plan.lyrics
    await client.aclose()


@pytest.mark.asyncio
async def test_strixite_enrichment_uses_json(settings: Settings) -> None:
    settings.strixite_enabled = True
    plan = SetDirector(settings).plan_track()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"title":"Night Grid","theme":"neon rain","lyrics":"hold on","prompt_extra":"wide pads"}'
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport, base_url="http://strixite.test/v1")
    strixite = StrixiteClient(settings, client=client)
    strixite._client = client
    enriched = await strixite.enrich(plan)
    assert enriched.title == "Night Grid"
    assert "neon rain" in enriched.prompt
    assert enriched.lyrics == "hold on"
    await client.aclose()
