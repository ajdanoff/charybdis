"""Aggregation service for decentralized LoRA training rounds.

The aggregator:
1. Reads participant updates from the DHT.
2. Verifies participant signatures.
3. Performs sample-weighted FedAvg aggregation.
4. Publishes an aggregated LoRA checkpoint record.
5. Updates the durable training-round state in PostgreSQL.
"""

from __future__ import annotations

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PublicKey,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
)

from web.app.p2p.core.dht import BaseDHTClient
from web.app.p2p.models.registry import (
    NodeStatus,
    P2PNode,
    RoundStatus,
    TrainingRound,
    TrainingRoundParticipant,
)
from web.app.p2p.schemas.registry import (
    DHTGradientUpdateRecord,
    LoRACheckpointRecord,
)

logger = logging.getLogger(__name__)


def verify_ed25519_signature(
    public_key: Ed25519PublicKey,
    signature: bytes,
    message: bytes,
) -> bool:
    """Verify an Ed25519 signature over canonical message bytes."""

    try:
        public_key.verify(
            signature,
            message,
        )
        return True
    except InvalidSignature:
        return False


def _decode_ed25519_public_key(
    raw_key: str,
) -> Ed25519PublicKey:
    """Parse a 32-byte Ed25519 public key encoded as hexadecimal."""

    try:
        key_bytes = bytes.fromhex(
            raw_key.strip(),
        )

        return Ed25519PublicKey.from_public_bytes(
            key_bytes,
        )
    except ValueError as exc:
        raise InvalidParticipantUpdateError(
            "Invalid participant Ed25519 public key format.",
        ) from exc


class AggregationError(Exception):
    """Raised when a training round cannot be aggregated."""


class InvalidParticipantUpdateError(AggregationError):
    """Raised when a participant update fails validation."""


class LoRAUpdateLoader(ABC):
    """Abstract loader for participant LoRA updates."""

    @abstractmethod
    async def load_update(
        self,
        update_cid: str,
    ) -> dict[str, Any]:
        """Load a LoRA update payload identified by CID."""


class InMemoryLoRAUpdateLoader(LoRAUpdateLoader):
    """In-memory update loader for tests and local development."""

    def __init__(self) -> None:
        self._updates: dict[
            str,
            dict[str, Any],
        ] = {}

    def register_update(
        self,
        update_cid: str,
        update: dict[str, Any],
    ) -> None:
        self._updates[update_cid] = update

    async def load_update(
        self,
        update_cid: str,
    ) -> dict[str, Any]:
        update = self._updates.get(
            update_cid,
        )

        if update is None:
            raise InvalidParticipantUpdateError(
                "LoRA update is not available: " f"{update_cid}",
            )

        return update


class Aggregator:
    """Performs secure, weighted FedAvg aggregation for a training round."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        dht: BaseDHTClient,
        update_loader: LoRAUpdateLoader,
        min_contributors: int = 2,
    ) -> None:
        self.session_factory = session_factory
        self.dht = dht
        self.update_loader = update_loader
        self.min_contributors = min_contributors

    async def aggregate_round(
        self,
        round_id: str | Any,
    ) -> LoRACheckpointRecord | None:
        """Aggregate a training round and publish the global checkpoint."""

        async with self.session_factory() as db:
            training_round = await self._get_training_round(
                db,
                round_id,
            )

            if training_round is None:
                raise AggregationError("Training round is not found.")

            if training_round.status != RoundStatus.AGGREGATING:
                raise AggregationError("Training round is not in " "AGGREGATING state.")

            participants = await self._get_round_participants(
                db,
                training_round,
            )

            if len(participants) < self.min_contributors:
                raise AggregationError(
                    "Not enough participant updates " "for aggregation."
                )

            verified_updates = await self._collect_verified_updates(
                training_round=training_round,
                participants=participants,
            )

            if not verified_updates:
                raise AggregationError("No valid participant updates " "were found.")

            aggregated_update = self._weighted_fed_average(
                updates=verified_updates,
            )

            aggregated_cid = self._compute_payload_cid(
                aggregated_update,
            )

            total_samples = sum(update.sample_count for update in verified_updates)

            weighted_loss = self._compute_weighted_loss(
                updates=verified_updates,
                total_samples=total_samples,
            )

            checkpoint = LoRACheckpointRecord(
                round_number=(training_round.round_number),
                model_version=(training_round.model_version),
                checkpoint_cid=aggregated_cid,
                parent_weights_cid=(training_round.base_weights_cid),
                contributor_peer_id=None,
                is_aggregated=True,
                loss_metric=weighted_loss,
                sample_count=total_samples,
            )

            published = await self.dht.publish_lora_checkpoint(
                checkpoint,
            )

            if not published:
                raise AggregationError(
                    "Failed to publish aggregated " "LoRA checkpoint to DHT.",
                )

            training_round.aggregated_weights_cid = aggregated_cid

            training_round.current_loss = weighted_loss

            training_round.completed_at = datetime.now(UTC)

            training_round.metrics = {
                **training_round.metrics,
                "aggregation": {
                    "contributor_count": len(verified_updates),
                    "total_samples": total_samples,
                    "weighted_loss": weighted_loss,
                    "aggregated_cid": aggregated_cid,
                },
            }

            await db.commit()

            logger.info(
                "Aggregated training round %d: " "contributors=%d samples=%d loss=%.6f",
                training_round.round_number,
                len(verified_updates),
                total_samples,
                weighted_loss,
            )

            return checkpoint

    async def _get_training_round(
        self,
        db: AsyncSession,
        round_id: str | Any,
    ) -> TrainingRound | None:
        statement = select(TrainingRound).where(
            TrainingRound.id == round_id,
        )

        return (await db.execute(statement)).scalar_one_or_none()

    async def _get_round_participants(
        self,
        db: AsyncSession,
        training_round: TrainingRound,
    ) -> list[P2PNode]:
        statement = (
            select(P2PNode)
            .join(
                TrainingRoundParticipant,
                TrainingRoundParticipant.node_id == P2PNode.id,
            )
            .where(
                TrainingRoundParticipant.training_round_id == training_round.id,
                P2PNode.status == NodeStatus.ONLINE,
            )
        )

        return list((await db.execute(statement)).scalars().all())

    async def _collect_verified_updates(
        self,
        training_round: TrainingRound,
        participants: list[P2PNode],
    ) -> list[
        tuple[
            DHTGradientUpdateRecord,
            dict[str, Any],
        ]
    ]:
        verified: list[
            tuple[
                DHTGradientUpdateRecord,
                dict[str, Any],
            ]
        ] = []

        for participant in participants:
            update_record = await self.dht.get_gradient_update(
                round_id=training_round.id,
                contributor_peer_id=(participant.peer_id),
            )

            if update_record is None:
                logger.warning(
                    "Participant %s did not submit " "an update for round %d.",
                    participant.peer_id,
                    training_round.round_number,
                )

                continue

            try:
                self._verify_update_record(
                    update_record=update_record,
                    participant=participant,
                    expected_round_id=training_round.id,
                    expected_round_number=training_round.round_number,
                    expected_base_cid=training_round.base_weights_cid,
                )

                update_payload = await self.update_loader.load_update(
                    update_record.update_cid,
                )

                self._validate_update_payload(
                    update_payload=update_payload,
                )

            except InvalidParticipantUpdateError as exc:
                logger.warning(
                    "Rejected invalid update from %s: %s",
                    participant.peer_id,
                    exc,
                )

                continue

            verified.append(
                (
                    update_record,
                    update_payload,
                )
            )

        return verified

    def _verify_update_record(
        self,
        update_record: DHTGradientUpdateRecord,
        participant: P2PNode,
        expected_round_id: str | Any,
        expected_round_number: int,
        expected_base_cid: str,
    ) -> None:
        """Validate participant identity, round binding and Ed25519 signature."""

        if update_record.contributor_peer_id != participant.peer_id:
            raise InvalidParticipantUpdateError(
                "Update contributor does not match " "the expected participant.",
            )

        if update_record.round_id != expected_round_id:
            raise InvalidParticipantUpdateError(
                "Update round ID does not match " "the training round.",
            )

        if update_record.round_number != expected_round_number:
            raise InvalidParticipantUpdateError(
                "Update round number does not match " "the training round.",
            )

        if update_record.base_weights_cid != expected_base_cid:
            raise InvalidParticipantUpdateError(
                "Update is based on an unexpected " "model checkpoint.",
            )

        if update_record.sample_count <= 0:
            raise InvalidParticipantUpdateError(
                "Update sample count must be positive.",
            )

        public_key_hex = getattr(
            participant,
            "public_key",
            None,
        ) or (participant.hardware_specs or {}).get(
            "ed25519_public_key",
        )

        if not public_key_hex or not isinstance(
            public_key_hex,
            str,
        ):
            raise InvalidParticipantUpdateError(
                "Participant has no registered " "Ed25519 public key.",
            )

        public_key = _decode_ed25519_public_key(
            public_key_hex,
        )

        try:
            signature_bytes = bytes.fromhex(
                update_record.signature.strip(),
            )
        except ValueError as exc:
            raise InvalidParticipantUpdateError(
                "Update signature is not valid hex.",
            ) from exc

        canonical_bytes = self._canonical_json_bytes(
            self._canonical_update_payload(
                update_record,
            ),
        )

        if not verify_ed25519_signature(
            public_key=public_key,
            signature=signature_bytes,
            message=canonical_bytes,
        ):
            raise InvalidParticipantUpdateError(
                "Update Ed25519 signature is invalid.",
            )

    def _validate_update_payload(
        self,
        update_payload: dict[str, Any],
    ) -> None:
        if not update_payload:
            raise InvalidParticipantUpdateError(
                "LoRA update payload is empty.",
            )

        for value in update_payload.values():
            if not isinstance(value, dict):
                raise InvalidParticipantUpdateError(
                    "LoRA update payload must contain " "tensor dictionaries.",
                )

    def _weighted_fed_average(
        self,
        updates: list[
            tuple[
                DHTGradientUpdateRecord,
                dict[str, Any],
            ]
        ],
    ) -> dict[str, Any]:
        """Perform sample-weighted FedAvg over LoRA updates.

        FedAvg computes a weighted average of participant model updates,
        commonly weighted by the number of local training samples.
        """

        total_samples = sum(
            update_record.sample_count
            for (
                update_record,
                _,
            ) in updates
        )

        if total_samples <= 0:
            raise AggregationError("Total sample count must be positive.")

        aggregated: dict[str, Any] = {}

        for (
            update_record,
            update_payload,
        ) in updates:
            weight = update_record.sample_count / total_samples

            for layer_name, tensors in update_payload.items():
                if layer_name not in aggregated:
                    aggregated[layer_name] = {}

                for tensor_name, tensor in tensors.items():
                    weighted_tensor = self._multiply_tensor(
                        tensor,
                        weight,
                    )

                    existing_tensor = aggregated[layer_name].get(tensor_name)

                    if existing_tensor is None:
                        aggregated[layer_name][tensor_name] = weighted_tensor
                    else:
                        aggregated[layer_name][tensor_name] = self._add_tensors(
                            existing_tensor,
                            weighted_tensor,
                        )
        return aggregated

    def _compute_weighted_loss(
        self,
        updates: list[
            tuple[
                DHTGradientUpdateRecord,
                dict[str, Any],
            ]
        ],
        total_samples: int,
    ) -> float | None:
        losses = [
            (
                update_record.loss_metric,
                update_record.sample_count,
            )
            for (
                update_record,
                _,
            ) in updates
            if update_record.loss_metric is not None
        ]

        if not losses:
            return None

        weighted_loss = sum(loss * sample_count for loss, sample_count in losses)

        return weighted_loss / total_samples

    def _compute_payload_cid(
        self,
        payload: dict[str, Any],
    ) -> str:
        canonical_bytes = self._canonical_json_bytes(payload)

        digest = hashlib.sha256(
            canonical_bytes,
        ).hexdigest()

        return f"sha256:{digest}"

    def _canonical_update_payload(
        self,
        update_record: DHTGradientUpdateRecord,
    ) -> dict[str, Any]:
        return {
            "round_id": str(
                update_record.round_id,
            ),
            "round_number": (update_record.round_number,),
            "contributor_peer_id": (update_record.contributor_peer_id,),
            "update_cid": (update_record.update_cid,),
            "base_weights_cid": (update_record.base_weights_cid,),
            "sample_count": (update_record.sample_count,),
            "created_at": (update_record.created_at,),
        }

    @staticmethod
    def _canonical_json_bytes(
        payload: dict[str, Any],
    ) -> bytes:
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")

    @staticmethod
    def _multiply_tensor(
        tensor: Any,
        weight: float,
    ) -> Any:
        if isinstance(tensor, list):
            return [
                Aggregator._multiply_tensor(
                    item,
                    weight,
                )
                for item in tensor
            ]

        if isinstance(tensor, (int, float)):
            return tensor * weight

        raise InvalidParticipantUpdateError("Unsupported tensor type for aggregation.")

    @staticmethod
    def _add_tensors(
        left: Any,
        right: Any,
    ) -> Any:
        if isinstance(left, list) and isinstance(
            right,
            list,
        ):
            if len(left) != len(right):
                raise InvalidParticipantUpdateError(
                    "Tensor shape mismatch during " "aggregation.",
                )

            return [
                Aggregator._add_tensors(
                    left_item,
                    right_item,
                )
                for (
                    left_item,
                    right_item,
                ) in zip(left, right)
            ]

        if isinstance(
            left,
            (int, float),
        ) and isinstance(
            right,
            (int, float),
        ):
            return left + right

        raise InvalidParticipantUpdateError("Unsupported tensor type for aggregation.")
