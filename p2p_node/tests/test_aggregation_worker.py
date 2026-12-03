"""Tests for the LoRA aggregation worker."""

from __future__ import annotations

import uuid
from datetime import (
    UTC,
    datetime,
    timedelta,
)
from pathlib import Path
from unittest.mock import (
    AsyncMock,
    patch,
)

import pytest

from p2p_node.aggregator.worker import (
    LoRAAggregationWorker,
)
from web.app.p2p.core.dht import InMemoryDHTClient
from web.app.p2p.models.registry import (
    NodeStatus,
    P2PNode,
    RoundStatus,
    TrainingRound,
    UserAccount,
)
from web.app.p2p.schemas.registry import (
    DHTGradientUpdateRecord,
    LoRACheckpointRecord,
)


def utcnow() -> datetime:
    return datetime.now(UTC)


def make_update(
    round_id: uuid.UUID,
    peer_id: str,
    sample_count: int = 10,
    loss_metric: float | None = 0.5,
) -> DHTGradientUpdateRecord:
    return DHTGradientUpdateRecord(
        round_id=round_id,
        round_number=1,
        contributor_peer_id=peer_id,
        update_cid=f"bafy-update-{peer_id}",
        base_weights_cid="bafy-base-weights",
        sample_count=sample_count,
        loss_metric=loss_metric,
        signature="a" * 128,
    )


async def create_user(
    db,
    email: str = "owner@example.com",
) -> UserAccount:
    user = UserAccount(
        email=email,
        username=email.split("@")[0],
        hashed_password="hashed",
    )

    db.add(user)
    await db.commit()
    await db.refresh(user)

    return user


async def create_online_node(
    db,
    user: UserAccount,
    peer_id: str,
) -> P2PNode:
    node = P2PNode(
        peer_id=peer_id,
        owner_id=user.id,
        node_token_hash=f"hash-{peer_id}",
        multiaddrs=["/ip4/127.0.0.1/tcp/31337"],
        hardware_specs={
            "gpu_vram_mb": 8192,
            "cpu_cores": 8,
            "ram_mb": 16384,
        },
        capabilities=[
            "lora_training",
        ],
        status=NodeStatus.ONLINE,
        last_heartbeat=utcnow(),
        is_trusted=True,
    )

    db.add(node)
    await db.commit()
    await db.refresh(node)

    return node


async def create_aggregating_round(
    db,
    user: UserAccount,
) -> TrainingRound:
    training_round = TrainingRound(
        initiator_id=user.id,
        round_number=1,
        model_version="traffic-vlm-v1",
        base_weights_cid="bafy-base-weights",
        status=RoundStatus.AGGREGATING,
        target_participants=2,
        started_at=utcnow(),
    )

    db.add(training_round)
    await db.commit()
    await db.refresh(training_round)

    return training_round


class FakeIPFSStore:
    """Deterministic IPFS store used by worker tests."""

    def __init__(
        self,
        tmp_path: Path,
    ) -> None:
        self.tmp_path = tmp_path
        self.uploaded: list[Path] = []
        self.downloaded_cids: list[str] = []

    async def download_file(
        self,
        cid: str,
        destination_path: Path,
    ) -> Path:
        self.downloaded_cids.append(cid)

        destination_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        destination_path.write_bytes(
            f"artifact:{cid}".encode(),
        )

        return destination_path

    async def upload_file(
        self,
        file_path: Path,
        pin: bool = True,
    ) -> str:
        self.uploaded.append(file_path)

        return "bafy-aggregated-checkpoint"


@pytest.mark.asyncio
async def test_worker_waits_for_insufficient_updates(
    async_session_factory,
    tmp_path: Path,
):
    dht = InMemoryDHTClient()
    ipfs = FakeIPFSStore(tmp_path)

    worker = LoRAAggregationWorker(
        session_factory=async_session_factory,
        dht=dht,
        ipfs=ipfs,
        min_valid_updates=2,
    )

    async with async_session_factory() as db:
        user = await create_user(db)

        node = await create_online_node(
            db,
            user,
            "12D3KooWPeer01",
        )

        training_round = await create_aggregating_round(
            db,
            user,
        )

        await dht.publish_gradient_update(
            make_update(
                round_id=training_round.id,
                peer_id=node.peer_id,
            ),
        )

        await worker._process_single_round(
            training_round.id,
        )

        await db.refresh(training_round)

        assert training_round.status == RoundStatus.AGGREGATING

        assert training_round.aggregated_weights_cid is None

        assert ipfs.uploaded == []


@pytest.mark.asyncio
async def test_worker_aggregates_valid_updates(
    async_session_factory,
    tmp_path: Path,
):
    dht = InMemoryDHTClient()
    ipfs = FakeIPFSStore(tmp_path)

    worker = LoRAAggregationWorker(
        session_factory=async_session_factory,
        dht=dht,
        ipfs=ipfs,
        min_valid_updates=2,
    )

    async with async_session_factory() as db:
        user = await create_user(db)

        first_node = await create_online_node(
            db,
            user,
            "12D3KooWPeer01",
        )

        second_node = await create_online_node(
            db,
            user,
            "12D3KooWPeer02",
        )

        training_round = await create_aggregating_round(
            db,
            user,
        )

        await dht.publish_gradient_update(
            make_update(
                round_id=training_round.id,
                peer_id=first_node.peer_id,
                sample_count=10,
                loss_metric=0.4,
            ),
        )

        await dht.publish_gradient_update(
            make_update(
                round_id=training_round.id,
                peer_id=second_node.peer_id,
                sample_count=30,
                loss_metric=0.8,
            ),
        )

    def fake_aggregate(*, checkpoint_paths, weights, output_path, metadata=None):
        output_path.write_bytes(b"fake-aggregated-safetensors")
        return output_path

    with patch(
        "p2p_node.aggregator.worker.aggregate_lora_checkpoints",
        side_effect=fake_aggregate,
    ) as aggregate_mock:

        await worker._process_single_round(
            training_round.id,
        )

    async with async_session_factory() as db:

        training_round = await db.get(TrainingRound, training_round.id)
        assert training_round is not None

        assert training_round.status == RoundStatus.COMPLETED

        assert training_round.aggregated_weights_cid == "bafy-aggregated-checkpoint"

        assert training_round.current_loss == 0.7

        assert len(ipfs.downloaded_cids) == 2

        assert len(ipfs.uploaded) == 1

        aggregate_mock.assert_called_once()

        call_kwargs = aggregate_mock.call_args.kwargs

        assert call_kwargs["weights"] == [
            10,
            30,
        ]


@pytest.mark.asyncio
async def test_worker_ignores_round_with_existing_global_checkpoint(
    async_session_factory,
    tmp_path: Path,
):
    dht = InMemoryDHTClient()
    ipfs = FakeIPFSStore(tmp_path)

    worker = LoRAAggregationWorker(
        session_factory=async_session_factory,
        dht=dht,
        ipfs=ipfs,
    )

    async with async_session_factory() as db:
        user = await create_user(db)

        await create_online_node(
            db,
            user,
            "12D3KooWPeer01",
        )

        training_round = await create_aggregating_round(
            db,
            user,
        )

        await dht.publish_lora_checkpoint(
            LoRACheckpointRecord(
                round_number=1,
                model_version=(training_round.model_version),
                checkpoint_cid=("bafy-existing-global"),
                parent_weights_cid=(training_round.base_weights_cid),
                contributor_peer_id=None,
                is_aggregated=True,
                loss_metric=0.25,
                sample_count=40,
            ),
        )

        await worker._process_single_round(
            training_round.id,
        )

        await db.refresh(training_round)

        assert training_round.status == RoundStatus.COMPLETED

        assert training_round.aggregated_weights_cid == "bafy-existing-global"

        assert training_round.current_loss == 0.25

        assert ipfs.downloaded_cids == []
        assert ipfs.uploaded == []


@pytest.mark.asyncio
async def test_worker_fails_round_after_timeout(
    async_session_factory,
    tmp_path: Path,
):
    dht = InMemoryDHTClient()
    ipfs = FakeIPFSStore(tmp_path)

    worker = LoRAAggregationWorker(
        session_factory=async_session_factory,
        dht=dht,
        ipfs=ipfs,
        round_timeout_seconds=60,
    )

    async with async_session_factory() as db:
        user = await create_user(db)

        training_round = await create_aggregating_round(
            db,
            user,
        )

        training_round.started_at = utcnow() - timedelta(
            seconds=120,
        )

        await db.commit()

        await worker._process_single_round(
            training_round.id,
        )

        await db.refresh(training_round)

        assert training_round.status == RoundStatus.FAILED

        assert training_round.error_message == "Aggregation timed out."

        assert ipfs.downloaded_cids == []
        assert ipfs.uploaded == []


@pytest.mark.asyncio
async def test_worker_ignores_invalid_update(
    async_session_factory,
    tmp_path: Path,
):
    dht = InMemoryDHTClient()
    ipfs = FakeIPFSStore(tmp_path)

    worker = LoRAAggregationWorker(
        session_factory=async_session_factory,
        dht=dht,
        ipfs=ipfs,
        min_valid_updates=1,
    )

    async with async_session_factory() as db:
        user = await create_user(db)

        node = await create_online_node(
            db,
            user,
            "12D3KooWPeer01",
        )

        training_round = await create_aggregating_round(
            db,
            user,
        )

        invalid_update = make_update(
            round_id=training_round.id,
            peer_id=node.peer_id,
        )

        invalid_update.base_weights_cid = "bafy-wrong-base-weights"

        await dht.publish_gradient_update(
            invalid_update,
        )

        await worker._process_single_round(
            training_round.id,
        )

        await db.refresh(training_round)

        assert training_round.status == RoundStatus.AGGREGATING

        assert ipfs.downloaded_cids == []
        assert ipfs.uploaded == []
