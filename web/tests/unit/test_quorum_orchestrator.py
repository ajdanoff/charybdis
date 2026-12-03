from datetime import (
    UTC,
    datetime,
    timedelta,
)

import pytest
from web.app.models import VideoRecord
from web.app.p2p.core.dht import InMemoryDHTClient
from web.app.p2p.models.registry import (
    DatasetShard,
    NodeStatus,
    P2PNode,
    UserAccount,
)
from web.app.p2p.services.orchestrator import (
    QuorumOrchestrator,
)


def utcnow() -> datetime:
    return datetime.now(UTC)


async def create_user(
    db,
    email: str = "owner@example.com",
    username: str = "owner",
) -> UserAccount:
    user = UserAccount(
        email=email,
        username=username,
        hashed_password="hashed",
    )

    db.add(user)
    await db.commit()
    await db.refresh(user)

    return user


async def create_online_node(
    db,
    user: UserAccount,
    index: int,
) -> P2PNode:
    node = P2PNode(
        peer_id=f"peer-{index:04d}",
        owner_id=user.id,
        node_token_hash=f"hash-{index}",
        multiaddrs=[f"/ip4/127.0.0.1/tcp/" f"{31337 + index}"],  # noqa: ISC004
        status=NodeStatus.ONLINE,
        last_heartbeat=utcnow(),
        is_trusted=True,
    )

    db.add(node)
    await db.commit()
    await db.refresh(node)

    return node


async def create_ready_shard(
    db,
    owner: UserAccount,
    index: int,
) -> tuple[VideoRecord, DatasetShard]:
    video = VideoRecord(
        source_type="upload",
        original_filename=(f"traffic-{index:04d}.mts"),
        input_path=(f"/app/data/uploads/" f"traffic-{index:04d}.mts"),
        user_comment=("Плотный городской трафик " "в зимних условиях"),
        ready_for_training=True,
        result_video_path=(f"/app/data/results/" f"traffic-{index:04d}.mp4"),
        telemetry_json_path=(f"/app/data/telemetry/" f"traffic-{index:04d}.json"),
        summary_json={
            "unique_tracks": 10 + index,
            "avg_speed_kmh": 35.0,
            "max_speed_kmh": 60.0,
            "p95_latency_ms": 42.0,
        },
        telemetry_json={
            "tracks": [],
        },
    )

    db.add(video)
    await db.commit()
    await db.refresh(video)

    shard = DatasetShard(
        video_id=video.id,
        owner_id=owner.id,
        shard_cid=f"cid-shard-{index:04d}",
        dataset_name="traffic",
        shard_index=index,
        size_bytes=1024,
        telemetry={
            "unique_tracks": 10 + index,
        },
        user_comment=video.user_comment,
        telemetry_hash=f"a{index:063d}",
        content_hash=f"b{index:063d}",
        is_ready_for_training=True,
        is_active=True,
    )

    db.add(shard)
    await db.commit()
    await db.refresh(shard)

    return video, shard


@pytest.mark.asyncio
async def test_quorum_fails_without_peers(
    async_session_factory,
):
    orchestrator = QuorumOrchestrator(
        session_factory=async_session_factory,
        dht=InMemoryDHTClient(),
        min_online_peers=3,
        min_ready_samples=20,
    )

    async with async_session_factory() as db:
        assert (
            await orchestrator.evaluate_quorum(
                db,
            )
            is False
        )


@pytest.mark.asyncio
async def test_quorum_fails_without_ready_samples(
    async_session_factory,
):
    async with async_session_factory() as db:
        user = await create_user(db)

        for index in range(3):
            await create_online_node(
                db,
                user,
                index,
            )

        orchestrator = QuorumOrchestrator(
            session_factory=(async_session_factory),
            dht=InMemoryDHTClient(),
            min_online_peers=3,
            min_ready_samples=20,
        )

        assert (
            await orchestrator.evaluate_quorum(
                db,
            )
            is False
        )


@pytest.mark.asyncio
async def test_quorum_fails_without_online_peers(
    async_session_factory,
):
    async with async_session_factory() as db:
        user = await create_user(db)

        for index in range(20):
            await create_ready_shard(
                db,
                user,
                index,
            )

        orchestrator = QuorumOrchestrator(
            session_factory=(async_session_factory),
            dht=InMemoryDHTClient(),
            min_online_peers=3,
            min_ready_samples=20,
        )

        assert (
            await orchestrator.evaluate_quorum(
                db,
            )
            is False
        )


@pytest.mark.asyncio
async def test_quorum_passes_with_peers_and_samples(
    async_session_factory,
):
    async with async_session_factory() as db:
        user = await create_user(db)

        for index in range(3):
            await create_online_node(
                db,
                user,
                index,
            )

        for index in range(20):
            await create_ready_shard(
                db,
                user,
                index,
            )

        orchestrator = QuorumOrchestrator(
            session_factory=(async_session_factory),
            dht=InMemoryDHTClient(),
            min_online_peers=3,
            min_ready_samples=20,
        )

        assert (
            await orchestrator.evaluate_quorum(
                db,
            )
            is True
        )


@pytest.mark.asyncio
async def test_stale_node_is_marked_offline(
    async_session_factory,
):
    async with async_session_factory() as db:
        user = await create_user(db)

        node = await create_online_node(
            db,
            user,
            0,
        )

        node.last_heartbeat = utcnow() - timedelta(
            seconds=120,
        )

        await db.commit()

        orchestrator = QuorumOrchestrator(
            session_factory=(async_session_factory),
            dht=InMemoryDHTClient(),
            node_ttl_seconds=90,
        )

        offline_count = await orchestrator.detect_offline_nodes(
            db,
        )

        await db.refresh(node)

        assert offline_count == 1
        assert node.status == NodeStatus.OFFLINE
