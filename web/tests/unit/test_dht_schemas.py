import uuid

import pytest
from web.app.p2p.schemas.registry import (
    DHTGradientUpdateRecord,  # noqa: F401
    DHTPeerRecord,
    DHTShardManifest,  # noqa: F401
    DHTShardRecord,
    LoRACheckpointRecord,
    QuorumStatusResponse,
)
from pydantic import ValidationError


def test_peer_record_valid():
    record = DHTPeerRecord(
        peer_id="12D3Koo...",
        owner_user_id=uuid.uuid4(),
        multiaddrs=["/ip4/127.0.0.1/tcp/31337"],
        available_vram_mb=8192,
        available_ram_mb=16384,
        cpu_cores=8,
    )

    assert record.status.value == "online"
    assert record.expires_at > record.timestamp


def test_peer_record_rejects_empty_multiaddrs():
    with pytest.raises(ValidationError):
        DHTPeerRecord(
            peer_id="12D3Koo...",
            owner_user_id=uuid.uuid4(),
            multiaddrs=[],
        )


def test_shard_record_requires_sha256_hashes():
    with pytest.raises(ValidationError):
        DHTShardRecord(
            video_id=uuid.uuid4(),
            shard_cid="bafy...",
            dataset_name="traffic",
            shard_index=0,
            provider_peer_id="12D3Koo...",
            owner_user_id=uuid.uuid4(),
            telemetry_hash="invalid",
            content_hash="invalid",
        )


def test_checkpoint_record_rejects_invalid_round():
    with pytest.raises(ValidationError):
        LoRACheckpointRecord(
            round_number=0,
            model_version="v1",
            checkpoint_cid="bafy...",
            parent_weights_cid="bafy...",
        )


def test_quorum_status_response():
    response = QuorumStatusResponse(
        data_ready=True,
        peer_quorum_ready=True,
        quorum_ready=True,
        ready_samples=25,
        required_samples=20,
        online_peers=4,
        required_peers=3,
    )

    assert response.quorum_ready is True
