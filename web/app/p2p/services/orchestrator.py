"""Quorum orchestrator for decentralized LoRA training rounds."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
)

from web.app.p2p.core.dht import BaseDHTClient
from web.app.p2p.models.registry import (
    DatasetShard,
    NodeStatus,
    P2PNode,
    RoundStatus,
    TrainingRound,
    TrainingRoundParticipant,
    TrainingRoundShard,
)
from web.app.p2p.schemas.registry import (
    DHTGradientUpdateRecord,
    DHTPeerRecord,
    DHTShardManifest,
    DHTShardRecord,
    DHTTrainingRoundState,
    LoRACheckpointRecord,  # noqa: F401
)

logger = logging.getLogger(__name__)


class RoundStateMachineError(Exception):
    """Raised when a training round transition is invalid."""


class QuorumNotSatisfiedError(Exception):
    """Raised when a training round cannot start."""


class QuorumOrchestrator:
    """Coordinates quorum, shard assignment and training round lifecycle."""

    ALLOWED_TRANSITIONS: dict[
        RoundStatus,
        set[RoundStatus],
    ] = {  # noqa: RUF012
        RoundStatus.INITIALIZING: {
            RoundStatus.IN_PROGRESS,
            RoundStatus.FAILED,
            RoundStatus.CANCELLED,
        },
        RoundStatus.IN_PROGRESS: {
            RoundStatus.AGGREGATING,
            RoundStatus.FAILED,
            RoundStatus.CANCELLED,
        },
        RoundStatus.AGGREGATING: {
            RoundStatus.COMPLETED,
            RoundStatus.FAILED,
            RoundStatus.CANCELLED,
        },
        RoundStatus.COMPLETED: set(),
        RoundStatus.FAILED: set(),
        RoundStatus.CANCELLED: set(),
    }

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        dht: BaseDHTClient,
        node_ttl_seconds: int = 90,
        round_timeout_seconds: int = 1800,
        tick_interval_seconds: int = 10,
        min_ready_samples: int = 20,
        min_online_peers: int = 3,
        min_new_samples_per_round: int = 5,
    ) -> None:
        self.session_factory = session_factory
        self.dht = dht

        self.node_ttl_seconds = node_ttl_seconds
        self.round_timeout_seconds = round_timeout_seconds
        self.tick_interval_seconds = tick_interval_seconds

        self.min_ready_samples = min_ready_samples
        self.min_online_peers = min_online_peers
        self.min_new_samples_per_round = min_new_samples_per_round

        self._running = False
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._running:
            return

        self._running = True

        self._task = asyncio.create_task(self._control_loop())

        logger.info("QuorumOrchestrator started.")

    async def stop(self) -> None:
        self._running = False

        if self._task is not None:
            self._task.cancel()

            try:
                await self._task
            except asyncio.CancelledError:
                pass

        logger.info("QuorumOrchestrator stopped.")

    async def _control_loop(self) -> None:
        while self._running:
            try:
                await self.reconcile_step()
            except Exception:
                logger.exception("QuorumOrchestrator control loop failed.")

            await asyncio.sleep(self.tick_interval_seconds)

    async def reconcile_step(self) -> None:
        """Reconcile node TTL state and active training round."""

        async with self.session_factory() as db:
            offline_count = await self.detect_offline_nodes(
                db,
            )

            if offline_count:
                logger.warning(
                    "Marked %d P2P nodes offline due to heartbeat TTL.",
                    offline_count,
                )

            active_round = await self._get_active_round(
                db,
            )

            if active_round is None:
                return

            await self._advance_round_state_machine(
                db,
                active_round,
            )

    async def detect_offline_nodes(
        self,
        db: AsyncSession,
    ) -> int:
        """Mark nodes offline after heartbeat TTL expiration."""

        now = datetime.now(UTC)

        heartbeat_cutoff = now - timedelta(
            seconds=self.node_ttl_seconds,
        )

        statement = select(P2PNode).where(
            P2PNode.status == NodeStatus.ONLINE,
            P2PNode.last_heartbeat < heartbeat_cutoff,
        )

        stale_nodes = list((await db.execute(statement)).scalars().all())

        if not stale_nodes:
            return 0

        stale_node_ids = [node.id for node in stale_nodes]

        for node in stale_nodes:
            node.status = NodeStatus.OFFLINE

        await db.execute(
            update(TrainingRoundShard)
            .where(
                TrainingRoundShard.assigned_node_id.in_(stale_node_ids),
                TrainingRoundShard.status == "assigned",
            )
            .values(
                status="reassigned",
                assigned_node_id=None,
            )
        )

        await db.commit()

        return len(stale_nodes)

    async def evaluate_quorum(
        self,
        db: AsyncSession,
    ) -> bool:
        """Check data readiness and peer quorum."""

        now = datetime.now(UTC)

        heartbeat_cutoff = now - timedelta(
            seconds=self.node_ttl_seconds,
        )

        ready_samples_statement = select(DatasetShard).where(
            DatasetShard.is_ready_for_training.is_(True),
            DatasetShard.is_active.is_(True),
        )

        ready_samples = len(
            list((await db.execute(ready_samples_statement)).scalars().all())
        )

        online_peers_statement = select(P2PNode).where(
            P2PNode.status == NodeStatus.ONLINE,
            P2PNode.last_heartbeat >= heartbeat_cutoff,
        )

        online_peers = len(
            list((await db.execute(online_peers_statement)).scalars().all())
        )

        data_ready = ready_samples >= self.min_ready_samples

        peer_quorum_ready = online_peers >= self.min_online_peers

        return data_ready and peer_quorum_ready

    def _transition_state(
        self,
        training_round: TrainingRound,
        target_state: RoundStatus,
    ) -> None:
        allowed_transitions = self.ALLOWED_TRANSITIONS.get(
            training_round.status,
            set(),
        )

        if target_state not in allowed_transitions:
            raise RoundStateMachineError(
                "Invalid transition: "
                f"{training_round.status.value} "
                "-> "
                f"{target_state.value}"
            )

        logger.info(
            "Training round %d transition: %s -> %s",
            training_round.round_number,
            training_round.status.value,
            target_state.value,
        )

        training_round.status = target_state

    async def _get_active_round(
        self,
        db: AsyncSession,
    ) -> TrainingRound | None:
        statement = (
            select(TrainingRound)
            .where(
                TrainingRound.status.in_(
                    [
                        RoundStatus.INITIALIZING,
                        RoundStatus.IN_PROGRESS,
                        RoundStatus.AGGREGATING,
                    ]
                )
            )
            .order_by(TrainingRound.round_number.desc())
            .limit(1)
        )

        return (await db.execute(statement)).scalar_one_or_none()

    async def _advance_round_state_machine(
        self,
        db: AsyncSession,
        training_round: TrainingRound,
    ) -> None:
        now = datetime.now(UTC)

        round_age_seconds = (now - training_round.started_at).total_seconds()

        if round_age_seconds > self.round_timeout_seconds:
            self._transition_state(
                training_round,
                RoundStatus.FAILED,
            )

            training_round.completed_at = now
            training_round.error_message = "Training round timed out."

            await db.commit()
            return

        online_nodes = await self._get_eligible_online_nodes(
            db,
        )

        if training_round.status == RoundStatus.INITIALIZING:
            await self._handle_initializing_round(
                db,
                training_round,
                online_nodes,
            )

        elif training_round.status == RoundStatus.IN_PROGRESS:
            await self._handle_in_progress_round(
                db,
                training_round,
                online_nodes,
            )

        elif training_round.status == RoundStatus.AGGREGATING:
            await self._handle_aggregating_round(
                db,
                training_round,
            )

    async def _get_eligible_online_nodes(
        self,
        db: AsyncSession,
    ) -> list[P2PNode]:
        statement = (
            select(P2PNode)
            .where(
                P2PNode.status == NodeStatus.ONLINE,
                P2PNode.is_trusted.is_(True),
            )
            .order_by(
                P2PNode.reputation_score.desc(),
                P2PNode.last_heartbeat.desc(),
            )
        )

        return list((await db.execute(statement)).scalars().all())

    async def _handle_initializing_round(
        self,
        db: AsyncSession,
        training_round: TrainingRound,
        online_nodes: list[P2PNode],
    ) -> None:
        if not await self.evaluate_quorum(
            db,
        ):
            return

        if len(online_nodes) < training_round.target_participants:
            return

        participants = online_nodes[: training_round.target_participants]

        assigned_count = await self._assign_shards_and_publish_dht(
            db=db,
            training_round=training_round,
            participants=participants,
        )

        if assigned_count < training_round.target_participants:
            logger.warning(
                "Not enough free shards for round %d.",
                training_round.round_number,
            )

            return

        for participant in participants:
            db.add(
                TrainingRoundParticipant(
                    training_round=training_round,
                    node=participant,
                    assigned_shard_count=1,
                )
            )

        await self.dht.publish_training_round_state(
            DHTTrainingRoundState(
                round_id=training_round.id,
                round_number=training_round.round_number,
                status=RoundStatus.IN_PROGRESS,
                initiator_user_id=(training_round.initiator_id),
                participant_peer_ids=[
                    participant.peer_id for participant in participants
                ],
                target_shard_ids=[],
                base_weights_cid=(training_round.base_weights_cid),
            )
        )

        self._transition_state(
            training_round,
            RoundStatus.IN_PROGRESS,
        )

        training_round.started_at = datetime.now(UTC)

        await db.commit()

    async def _handle_in_progress_round(
        self,
        db: AsyncSession,
        training_round: TrainingRound,
        online_nodes: list[P2PNode],
    ) -> None:
        if len(online_nodes) < training_round.target_participants:
            logger.error(
                "Quorum lost during IN_PROGRESS for round %d.",
                training_round.round_number,
            )

            self._transition_state(
                training_round,
                RoundStatus.FAILED,
            )

            training_round.completed_at = datetime.now(UTC)

            training_round.error_message = "Peer quorum was lost."

            await db.commit()
            return

        submitted_updates = await self._collect_round_updates(
            training_round=training_round,
            participants=online_nodes,
        )

        if len(submitted_updates) >= training_round.target_participants:
            self._transition_state(
                training_round,
                RoundStatus.AGGREGATING,
            )

            await db.commit()

    async def _handle_aggregating_round(
        self,
        db: AsyncSession,
        training_round: TrainingRound,
    ) -> None:
        aggregated_checkpoint = await self.dht.get_lora_checkpoint(
            model_version=(training_round.model_version),
            round_number=(training_round.round_number),
            contributor_peer_id=None,
        )

        if aggregated_checkpoint is None or not aggregated_checkpoint.is_aggregated:
            return

        training_round.aggregated_weights_cid = aggregated_checkpoint.checkpoint_cid

        training_round.current_loss = aggregated_checkpoint.loss_metric

        training_round.completed_at = datetime.now(UTC)

        self._transition_state(
            training_round,
            RoundStatus.COMPLETED,
        )

        await db.commit()

    async def _assign_shards_and_publish_dht(
        self,
        db: AsyncSession,
        training_round: TrainingRound,
        participants: list[P2PNode],
    ) -> int:
        """Assign free shards and publish signed DHT metadata."""

        free_shard_statement = (
            select(DatasetShard)
            .where(
                DatasetShard.is_ready_for_training.is_(True),
                DatasetShard.is_active.is_(True),
            )
            .order_by(DatasetShard.shard_index.asc())
            .limit(len(participants))
        )

        free_shards = list((await db.execute(free_shard_statement)).scalars().all())

        assigned_count = 0

        for participant, shard in zip(
            participants,
            free_shards,
        ):
            peer_record = DHTPeerRecord(
                peer_id=participant.peer_id,
                owner_user_id=(participant.owner_id),
                multiaddrs=(participant.multiaddrs),
                available_vram_mb=(
                    participant.hardware_specs.get(
                        "gpu_vram_mb",
                        0,
                    )
                ),
                available_ram_mb=(
                    participant.hardware_specs.get(
                        "ram_mb",
                        0,
                    )
                ),
                cpu_cores=(
                    participant.hardware_specs.get(
                        "cpu_cores",
                        0,
                    )
                ),
                supported_models=[training_round.model_version],
                capabilities=["lora_training"],
                ttl_seconds=(self.node_ttl_seconds * 2),
            )

            await self.dht.publish_peer_record(
                peer_record,
            )

            shard_record = DHTShardRecord(
                video_id=shard.video_id,
                shard_cid=shard.shard_cid,
                dataset_name=(shard.dataset_name),
                shard_index=shard.shard_index,
                size_bytes=shard.size_bytes,
                provider_peer_id=(participant.peer_id),
                owner_user_id=shard.owner_id,
                telemetry_hash=(shard.telemetry_hash),
                content_hash=shard.content_hash,
                user_comment=shard.user_comment,
                is_ready_for_training=True,
            )

            await self.dht.publish_dataset_shard(
                shard_record,
            )

            manifest = DHTShardManifest(
                dataset_name=shard.dataset_name,
                total_shards=shard.shard_index + 1,
                ready_shards=shard.shard_index + 1,
                shard_ids=[shard.id],
            )

            await self.dht.publish_dataset_manifest(
                manifest,
            )

            db.add(
                TrainingRoundShard(
                    training_round=training_round,
                    dataset_shard=shard,
                    assigned_node_id=(participant.id),
                    status="assigned",
                )
            )

            assigned_count += 1

        await db.commit()

        return assigned_count

    async def _collect_round_updates(
        self,
        training_round: TrainingRound,
        participants: list[P2PNode],
    ) -> list[DHTGradientUpdateRecord]:
        """Read participant updates from DHT concurrently."""

        tasks = [
            self.dht.get_gradient_update(
                round_id=training_round.id,
                contributor_peer_id=(participant.peer_id),
            )
            for participant in participants
        ]

        results = await asyncio.gather(
            *tasks,
            return_exceptions=True,
        )

        updates: list[DHTGradientUpdateRecord] = []

        for result in results:
            if isinstance(
                result,
                DHTGradientUpdateRecord,
            ):
                updates.append(result)

            elif isinstance(result, Exception):
                logger.warning(
                    "Failed to read participant update: %s",
                    result,
                )

        return updates
