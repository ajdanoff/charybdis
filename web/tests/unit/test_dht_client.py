import uuid

import pytest
from web.app.p2p.core.dht import InMemoryDHTClient
from web.app.p2p.schemas.registry import (
    DHTPeerRecord,
    DHTShardManifest,  # noqa: F401
    LoRACheckpointRecord,
)


@pytest.mark.asyncio
async def test_publish_and_get_peer_record():
    dht = InMemoryDHTClient()

    record = DHTPeerRecord(
        peer_id="12D3Koo...",
        owner_user_id=uuid.uuid4(),
        multiaddrs=["/ip4/127.0.0.1/tcp/31337"],
    )

    published = await dht.publish_peer_record(
        record,
    )

    assert published is True

    stored = await dht.get_peer_record(
        "12D3Koo...",
    )

    assert stored is not None
    assert stored.peer_id == "12D3Koo..."


@pytest.mark.asyncio
async def test_publish_and_get_checkpoint():
    dht = InMemoryDHTClient()

    checkpoint = LoRACheckpointRecord(
        round_number=1,
        model_version="traffic-vlm-v1",
        checkpoint_cid="bafycheckpoint001",
        parent_weights_cid="bafyparent0001",
        is_aggregated=True,
    )

    published = await dht.publish_lora_checkpoint(
        checkpoint,
    )

    assert published is True

    stored = await dht.get_lora_checkpoint(
        model_version="traffic-vlm-v1",
        round_number=1,
    )

    assert stored is not None
    assert stored.is_aggregated is True


@pytest.mark.asyncio
async def test_find_providers_returns_peer():
    dht = InMemoryDHTClient()

    await dht.provide("bafy...")

    providers = await dht.find_providers(
        "bafy...",
    )

    assert providers == ["local-peer"]
