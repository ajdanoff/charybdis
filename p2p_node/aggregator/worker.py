"""Background worker that aggregates participant LoRA updates for a training round."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import tempfile
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
)

from p2p_node.aggregator.fedavg import (
    aggregate_lora_checkpoints,
    compute_file_sha256,
)
from web.app.p2p.core.dht import BaseDHTClient
from web.app.p2p.core.ipfs_store import (
    ArtifactDownloadError,
    ArtifactStoreError,
    KuboArtifactStore,
)
from web.app.p2p.models.registry import (
    NodeStatus,
    P2PNode,
    RoundStatus,
    TrainingRound,
)
from web.app.p2p.schemas.registry import (
    DHTGradientUpdateRecord,
    LoRACheckpointRecord,
)

logger = logging.getLogger(__name__)


class AggregationWorkerError(Exception):
    """Base aggregation worker error."""


class InsufficientUpdatesError(AggregationWorkerError):
    """Raised when a round does not have enough valid participant updates."""


class LoRAAggregationWorker:
    """Watches AGGREGATING rounds, downloads updates, aggregates and publishes result."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        dht: BaseDHTClient,
        ipfs: KuboArtifactStore,
        poll_interval_seconds: int = 10,
        round_timeout_seconds: int = 1800,
        min_valid_updates: int = 2,
    ) -> None:
        self.session_factory = session_factory
        self.dht = dht
        self.ipfs = ipfs

        self.poll_interval_seconds = poll_interval_seconds
        self.round_timeout_seconds = round_timeout_seconds
        self.min_valid_updates = min_valid_updates

        self._running = False
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._running:
            return

        self._running = True

        self._task = asyncio.create_task(
            self._loop(),
        )

        logger.info(
            "LoRA aggregation worker started.",
        )

    async def stop(self) -> None:
        self._running = False

        if self._task is not None:
            self._task.cancel()

            try:
                await self._task
            except asyncio.CancelledError:
                pass

        logger.info(
            "LoRA aggregation worker stopped.",
        )

    async def _loop(self) -> None:
        while self._running:
            try:
                await self._process_aggregating_rounds()
            except Exception:
                logger.exception(
                    "LoRA aggregation worker iteration failed.",
                )

            await asyncio.sleep(
                self.poll_interval_seconds,
            )

    async def _process_aggregating_rounds(
        self,
    ) -> None:
        async with self.session_factory() as db:
            statement = (
                select(TrainingRound)
                .where(
                    TrainingRound.status == RoundStatus.AGGREGATING,
                )
                .order_by(
                    TrainingRound.round_number.asc(),
                )
            )

            rounds = list((await db.execute(statement)).scalars().all())

        for training_round in rounds:
            try:
                await self._process_single_round(
                    training_round.id,
                )
            except Exception:
                logger.exception(
                    "Failed to aggregate training round %s.",
                    training_round.id,
                )

    async def _process_single_round(
        self,
        round_id: Any,
    ) -> None:
        async with self.session_factory() as db:
            training_round = await db.get(
                TrainingRound,
                round_id,
            )

            if training_round is None:
                return

            if training_round.status != RoundStatus.AGGREGATING:
                return

            now = datetime.now(UTC)

            started_at = training_round.started_at
            if started_at is not None:
                if started_at.tzinfo is None:
                    started_at = started_at.replace(tzinfo=UTC)
                round_age_seconds = (now - started_at).total_seconds()
            else:
                round_age_seconds = 0.0

            if round_age_seconds > self.round_timeout_seconds:
                training_round.status = RoundStatus.FAILED

                training_round.completed_at = now

                training_round.error_message = "Aggregation timed out."

                await db.commit()

                logger.error(
                    "Training round %s aggregation timed out.",
                    round_id,
                )

                return

            existing_global_checkpoint = await self.dht.get_lora_checkpoint(
                model_version=(training_round.model_version),
                round_number=(training_round.round_number),
                contributor_peer_id=None,
            )

            if (
                existing_global_checkpoint is not None
                and existing_global_checkpoint.is_aggregated
            ):
                training_round.aggregated_weights_cid = (
                    existing_global_checkpoint.checkpoint_cid
                )

                training_round.current_loss = existing_global_checkpoint.loss_metric

                training_round.completed_at = now

                training_round.status = RoundStatus.COMPLETED

                await db.commit()

                return

        verified_updates = await self._collect_verified_updates(
            round_id=round_id,
        )

        if len(verified_updates) < self.min_valid_updates:
            logger.info(
                "Waiting for participant updates: " "round=%s valid=%d required=%d",
                round_id,
                len(verified_updates),
                self.min_valid_updates,
            )

            return

        await self._aggregate_and_publish(
            round_id=round_id,
            verified_updates=verified_updates,
        )

    async def _collect_verified_updates(
        self,
        round_id: Any,
    ) -> list[
        tuple[
            DHTGradientUpdateRecord,
            Path,
        ]
    ]:
        """Read participant updates and download their LoRA payloads."""

        async with self.session_factory() as db:
            training_round = await db.get(
                TrainingRound,
                round_id,
            )

            if training_round is None:
                return []

            participant_statement = select(P2PNode).where(
                P2PNode.status == NodeStatus.ONLINE,
            )

            participants = list(
                (
                    await db.execute(
                        participant_statement,
                    )
                )
                .scalars()
                .all()
            )

        update_records: list[DHTGradientUpdateRecord] = []

        read_tasks = [
            self.dht.get_gradient_update(
                round_id=round_id,
                contributor_peer_id=(participant.peer_id),
            )
            for participant in participants
        ]

        read_results = await asyncio.gather(
            *read_tasks,
            return_exceptions=True,
        )

        for result in read_results:
            if isinstance(
                result,
                DHTGradientUpdateRecord,
            ):
                update_records.append(
                    result,
                )

            elif isinstance(
                result,
                Exception,
            ):
                logger.warning(
                    "Failed to read participant update: %s",
                    result,
                )

        valid_records: list[DHTGradientUpdateRecord] = []

        for update_record in update_records:
            if self._is_update_record_valid(
                update_record=update_record,
                expected_round_id=round_id,
                expected_base_cid=(training_round.base_weights_cid),
            ):
                valid_records.append(
                    update_record,
                )

        if not valid_records:
            return []

        with tempfile.TemporaryDirectory(
            prefix=(f"lora-round-{round_id}-"),
        ) as temporary_directory:
            temporary_path = Path(
                temporary_directory,
            )

            download_tasks = [
                self.ipfs.download_file(
                    cid=update_record.update_cid,
                    destination_path=(
                        temporary_path
                        / (f"{update_record.contributor_peer_id}" ".safetensors")
                    ),
                )
                for update_record in valid_records
            ]

            download_results = await asyncio.gather(
                *download_tasks,
                return_exceptions=True,
            )

            downloaded: list[
                tuple[
                    DHTGradientUpdateRecord,
                    Path,
                ]
            ] = []

            for (
                update_record,
                result,
            ) in zip(
                valid_records,
                download_results,
            ):
                if isinstance(
                    result,
                    Path,
                ):
                    downloaded.append(
                        (
                            update_record,
                            result,
                        )
                    )

                elif isinstance(
                    result,
                    Exception,
                ):
                    logger.warning(
                        "Failed to download update %s: %s",
                        update_record.update_cid,
                        result,
                    )

            return downloaded

    def _is_update_record_valid(
        self,
        update_record: DHTGradientUpdateRecord,
        expected_round_id: Any,
        expected_base_cid: str,
    ) -> bool:
        if update_record.round_id != expected_round_id:
            logger.warning(
                "Rejected update with mismatched round ID: %s",
                update_record.contributor_peer_id,
            )

            return False

        if update_record.base_weights_cid != expected_base_cid:
            logger.warning(
                "Rejected update based on unexpected checkpoint: %s",
                update_record.contributor_peer_id,
            )

            return False

        if update_record.sample_count <= 0:
            logger.warning(
                "Rejected update with non-positive sample count: %s",
                update_record.contributor_peer_id,
            )

            return False

        if not update_record.signature:
            logger.warning(
                "Rejected update without signature: %s",
                update_record.contributor_peer_id,
            )

            return False

        return True

    async def _aggregate_and_publish(
        self,
        round_id: Any,
        verified_updates: list[
            tuple[
                DHTGradientUpdateRecord,
                Path,
            ]
        ],
    ) -> None:
        async with self.session_factory() as db:
            training_round = await db.get(
                TrainingRound,
                round_id,
            )

            if training_round is None:
                return

            if training_round.status != RoundStatus.AGGREGATING:
                return

        with tempfile.TemporaryDirectory(
            prefix=(f"lora-aggregate-{round_id}-"),
        ) as temporary_directory:
            temporary_path = Path(
                temporary_directory,
            )

            checkpoint_paths = [
                local_path
                for (
                    _,
                    local_path,
                ) in verified_updates
            ]

            weights = [
                update_record.sample_count
                for (
                    update_record,
                    _,
                ) in verified_updates
            ]

            aggregated_path = temporary_path / ("global_adapter_model.safetensors")

            aggregate_lora_checkpoints(
                checkpoint_paths=checkpoint_paths,
                weights=weights,
                output_path=aggregated_path,
                metadata={
                    "round_id": str(round_id),
                    "model_version": (training_round.model_version),
                    "participant_count": str(len(verified_updates)),
                    "total_samples": str(sum(weights)),
                },
            )

            aggregated_sha256 = compute_file_sha256(
                aggregated_path,
            )

            global_cid = await self.ipfs.upload_file(
                aggregated_path,
                pin=True,
            )

            total_samples = sum(weights)

            losses = [
                update_record.loss_metric
                for (
                    update_record,
                    _,
                ) in verified_updates
                if update_record.loss_metric is not None
            ]

            weighted_loss = (
                sum(
                    loss * sample_count
                    for loss, sample_count in zip(
                        losses,
                        [
                            update_record.sample_count
                            for (
                                update_record,
                                _,
                            ) in verified_updates
                            if update_record.loss_metric is not None
                        ],
                    )
                )
                / total_samples
                if losses
                else None
            )

            global_checkpoint = LoRACheckpointRecord(
                round_number=(training_round.round_number),
                model_version=(training_round.model_version),
                checkpoint_cid=global_cid,
                parent_weights_cid=(training_round.base_weights_cid),
                contributor_peer_id=None,
                is_aggregated=True,
                loss_metric=weighted_loss,
                sample_count=total_samples,
            )

            published = await self.dht.publish_lora_checkpoint(
                global_checkpoint,
            )

            if not published:
                raise AggregationWorkerError(
                    "Failed to publish aggregated " "LoRA checkpoint to DHT.",
                )

        async with self.session_factory() as db:
            training_round = await db.get(
                TrainingRound,
                round_id,
            )

            if training_round is None:
                return

            training_round.aggregated_weights_cid = global_cid

            training_round.current_loss = weighted_loss

            training_round.completed_at = datetime.now(UTC)

            training_round.status = RoundStatus.COMPLETED

            training_round.metrics = {
                **training_round.metrics,
                "aggregation": {
                    "participant_count": len(verified_updates),
                    "total_samples": total_samples,
                    "weighted_loss": weighted_loss,
                    "aggregated_cid": global_cid,
                    "aggregated_sha256": (aggregated_sha256),
                },
            }

            await db.commit()

        logger.info(
            "Aggregated training round %s: cid=%s sha256=%s",
            round_id,
            global_cid,
            aggregated_sha256,
        )
