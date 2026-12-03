import json
import uuid

import pytest
from web.app.p2p.core.dht import InMemoryDHTClient
from web.app.p2p.models.registry import NodeStatus, P2PNode
from web.app.p2p.schemas.registry import (
    DHTGradientUpdateRecord,
    LoRACheckpointRecord,  # noqa: F401
)
from web.app.p2p.services.aggregator import (
    AggregationError,
    Aggregator,
    InMemoryLoRAUpdateLoader,
    InvalidParticipantUpdateError,
)
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
)


def test_verify_update_record_accepts_valid_ed25519_signature():
    aggregator = Aggregator(
        session_factory=None,
        dht=InMemoryDHTClient(),
        update_loader=InMemoryLoRAUpdateLoader(),
    )

    private_key = Ed25519PrivateKey.generate()
    public_key_hex = (
        private_key.public_key()
        .public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        .hex()
    )

    round_id = uuid.uuid4()
    participant = P2PNode(
        peer_id="12D3KooWValidPeer",
        status=NodeStatus.ONLINE,
        hardware_specs={"ed25519_public_key": public_key_hex},
    )

    record = DHTGradientUpdateRecord(
        round_id=round_id,
        round_number=1,
        contributor_peer_id="12D3KooWValidPeer",
        update_cid="bafy_update_1",
        base_weights_cid="bafy_base_0",
        sample_count=12,
        loss_metric=0.35,
        signature="00" * 64,
    )

    canonical_bytes = aggregator._canonical_json_bytes(
        aggregator._canonical_update_payload(record)
    )
    record.signature = private_key.sign(canonical_bytes).hex()

    # Should not raise
    aggregator._verify_update_record(
        update_record=record,
        participant=participant,
        expected_round_id=round_id,
        expected_round_number=1,
        expected_base_cid="bafy_base_0",
    )


def test_verify_update_record_rejects_tampered_signature():
    aggregator = Aggregator(
        session_factory=None,
        dht=InMemoryDHTClient(),
        update_loader=InMemoryLoRAUpdateLoader(),
    )

    private_key = Ed25519PrivateKey.generate()
    public_key_hex = (
        private_key.public_key()
        .public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        .hex()
    )

    round_id = uuid.uuid4()
    participant = P2PNode(
        peer_id="12D3KooWTamperedPeer",
        status=NodeStatus.ONLINE,
        hardware_specs={"ed25519_public_key": public_key_hex},
    )

    record = DHTGradientUpdateRecord(
        round_id=round_id,
        round_number=1,
        contributor_peer_id="12D3KooWTamperedPeer",
        update_cid="bafy_update_1",
        base_weights_cid="bafy_base_0",
        sample_count=12,
        loss_metric=0.35,
        signature="00" * 64,
    )

    canonical_bytes = aggregator._canonical_json_bytes(
        aggregator._canonical_update_payload(record)
    )
    record.signature = private_key.sign(canonical_bytes).hex()

    # Tamper with sample_count after signing
    record.sample_count = 999

    with pytest.raises(InvalidParticipantUpdateError):
        aggregator._verify_update_record(
            update_record=record,
            participant=participant,
            expected_round_id=round_id,
            expected_round_number=1,
            expected_base_cid="bafy_base_0",
        )


def test_valid_ed25519_signature():
    private_key = Ed25519PrivateKey.generate()

    public_key = private_key.public_key()

    public_key_bytes = public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )

    public_key_hex = public_key_bytes.hex()

    payload = {
        "round_id": str(uuid.uuid4()),
        "round_number": 1,
        "contributor_peer_id": "12D3Koo...",
        "update_cid": "bafyupdate0001",
        "base_weights_cid": "bafyweights001",
        "sample_count": 10,
        "created_at": 1764568800.0,
    }

    canonical_bytes = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")

    signature = private_key.sign(
        canonical_bytes,
    )

    assert len(signature) == 64
    assert len(public_key_hex) == 64


@pytest.mark.asyncio
async def test_aggregator_requires_aggregating_round(async_session_factory):
    dht = InMemoryDHTClient()
    loader = InMemoryLoRAUpdateLoader()

    aggregator = Aggregator(
        session_factory=async_session_factory,
        dht=dht,
        update_loader=loader,
    )

    with pytest.raises(AggregationError):
        await aggregator.aggregate_round(
            uuid.uuid4(),
        )


def test_weighted_fed_average_prefers_larger_sample_count():
    aggregator = Aggregator(
        session_factory=None,
        dht=InMemoryDHTClient(),
        update_loader=InMemoryLoRAUpdateLoader(),
    )

    update_a = {
        "layer": {
            "weight": [2.0, 2.0],
        },
    }

    update_b = {
        "layer": {
            "weight": [4.0, 4.0],
        },
    }

    records = [
        (
            _make_update(
                sample_count=1,
            ),
            update_a,
        ),
        (
            _make_update(
                sample_count=3,
            ),
            update_b,
        ),
    ]

    aggregated = aggregator._weighted_fed_average(
        records,
    )

    assert aggregated["layer"]["weight"] == [
        3.5,
        3.5,
    ]


def _make_update(
    sample_count: int,
) -> DHTGradientUpdateRecord:
    return DHTGradientUpdateRecord(
        round_id=uuid.uuid4(),
        round_number=1,
        contributor_peer_id="12D3Koo...",
        update_cid="bafyupdate0001",
        base_weights_cid="bafyweights001",
        sample_count=sample_count,
        loss_metric=0.5,
        signature="a" * 128,
    )
