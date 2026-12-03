"""DHT client abstractions for P2P discovery, metadata and coordination."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Any

import aiohttp

from web.app.p2p.schemas.registry import (
    DHTGradientUpdateRecord,
    DHTPeerRecord,
    DHTShardManifest,
    DHTShardRecord,
    DHTTrainingRoundState,
    LoRACheckpointRecord,
)

logger = logging.getLogger(__name__)


DHT_NAMESPACE = "traffic-p2p"


class DHTError(Exception):
    """Base exception for DHT operations."""


class DHTUnavailableError(DHTError):
    """Raised when the DHT backend is unavailable."""


class BaseDHTClient(ABC):
    """Abstract interface over a Kademlia-compatible DHT."""

    @abstractmethod
    async def put_value(
        self,
        key: str,
        value: bytes,
        ttl_seconds: int = 3600,
    ) -> bool:
        """Store a signed, versioned value under a DHT key."""

    @abstractmethod
    async def get_value(
        self,
        key: str,
    ) -> bytes | None:
        """Read the latest value stored under a DHT key."""

    @abstractmethod
    async def delete_value(
        self,
        key: str,
    ) -> bool:
        """Remove a locally controlled DHT record."""

    @abstractmethod
    async def provide(
        self,
        content_id: str,
    ) -> bool:
        """Announce this node as a provider for a content ID."""

    @abstractmethod
    async def find_providers(
        self,
        content_id: str,
        limit: int = 10,
    ) -> list[str]:
        """Return peer IDs providing a content ID."""

    # --- Peer records ---

    async def publish_peer_record(
        self,
        record: DHTPeerRecord,
    ) -> bool:
        key = self.peer_key(
            record.peer_id,
        )

        return await self.put_value(
            key=key,
            value=record.model_dump_json().encode("utf-8"),
            ttl_seconds=record.ttl_seconds,
        )

    async def get_peer_record(
        self,
        peer_id: str,
    ) -> DHTPeerRecord | None:
        raw_value = await self.get_value(
            self.peer_key(peer_id),
        )

        if raw_value is None:
            return None

        return DHTPeerRecord.model_validate_json(
            raw_value,
        )

    # --- Dataset shards ---

    async def publish_dataset_manifest(
        self,
        manifest: DHTShardManifest,
    ) -> bool:
        key = self.dataset_manifest_key(
            manifest.dataset_name,
        )

        return await self.put_value(
            key=key,
            value=manifest.model_dump_json().encode("utf-8"),
            ttl_seconds=86400,
        )

    async def get_dataset_manifest(
        self,
        dataset_name: str,
    ) -> DHTShardManifest | None:
        raw_value = await self.get_value(
            self.dataset_manifest_key(
                dataset_name,
            ),
        )

        if raw_value is None:
            return None

        return DHTShardManifest.model_validate_json(
            raw_value,
        )

    async def publish_dataset_shard(
        self,
        record: DHTShardRecord,
    ) -> bool:
        key = self.dataset_shard_key(
            dataset_name=record.dataset_name,
            shard_index=record.shard_index,
        )

        metadata_published = await self.put_value(
            key=key,
            value=record.model_dump_json().encode("utf-8"),
            ttl_seconds=record.ttl_seconds,
        )

        content_provided = await self.provide(
            record.shard_cid,
        )

        return metadata_published and content_provided

    async def get_dataset_shard(
        self,
        dataset_name: str,
        shard_index: int,
    ) -> DHTShardRecord | None:
        raw_value = await self.get_value(
            self.dataset_shard_key(
                dataset_name=dataset_name,
                shard_index=shard_index,
            ),
        )

        if raw_value is None:
            return None

        return DHTShardRecord.model_validate_json(
            raw_value,
        )

    # --- LoRA checkpoints ---

    async def publish_lora_checkpoint(
        self,
        checkpoint: LoRACheckpointRecord,
    ) -> bool:
        key = self.lora_checkpoint_key(
            model_version=checkpoint.model_version,
            round_number=checkpoint.round_number,
            contributor_peer_id=(checkpoint.contributor_peer_id),
        )

        metadata_published = await self.put_value(
            key=key,
            value=checkpoint.model_dump_json().encode("utf-8"),
            ttl_seconds=604800,
        )

        content_provided = await self.provide(
            checkpoint.checkpoint_cid,
        )

        return metadata_published and content_provided

    async def get_lora_checkpoint(
        self,
        model_version: str,
        round_number: int,
        contributor_peer_id: str | None = None,
    ) -> LoRACheckpointRecord | None:
        raw_value = await self.get_value(
            self.lora_checkpoint_key(
                model_version=model_version,
                round_number=round_number,
                contributor_peer_id=(contributor_peer_id),
            ),
        )

        if raw_value is None:
            return None

        return LoRACheckpointRecord.model_validate_json(
            raw_value,
        )

    # --- Training rounds ---

    async def publish_training_round_state(
        self,
        state: DHTTrainingRoundState,
    ) -> bool:
        key = self.training_round_key(
            state.round_id,
        )

        return await self.put_value(
            key=key,
            value=state.model_dump_json().encode("utf-8"),
            ttl_seconds=state.ttl_seconds,
        )

    async def get_training_round_state(
        self,
        round_id: str | Any,
    ) -> DHTTrainingRoundState | None:
        raw_value = await self.get_value(
            self.training_round_key(round_id),
        )

        if raw_value is None:
            return None

        return DHTTrainingRoundState.model_validate_json(
            raw_value,
        )

    async def publish_gradient_update(
        self,
        update: DHTGradientUpdateRecord,
    ) -> bool:
        key = self.gradient_update_key(
            round_id=update.round_id,
            contributor_peer_id=(update.contributor_peer_id),
        )

        return await self.put_value(
            key=key,
            value=update.model_dump_json().encode("utf-8"),
            ttl_seconds=update.ttl_seconds,
        )

    async def get_gradient_update(
        self,
        round_id: str | Any,
        contributor_peer_id: str,
    ) -> DHTGradientUpdateRecord | None:
        raw_value = await self.get_value(
            self.gradient_update_key(
                round_id=round_id,
                contributor_peer_id=(contributor_peer_id),
            ),
        )

        if raw_value is None:
            return None

        return DHTGradientUpdateRecord.model_validate_json(
            raw_value,
        )

    # --- Key helpers ---

    @staticmethod
    def peer_key(peer_id: str) -> str:
        return f"/{DHT_NAMESPACE}/peers/{peer_id}"

    @staticmethod
    def dataset_manifest_key(
        dataset_name: str,
    ) -> str:
        return f"/{DHT_NAMESPACE}/datasets/" f"{dataset_name}/manifest"

    @staticmethod
    def dataset_shard_key(
        dataset_name: str,
        shard_index: int,
    ) -> str:
        return f"/{DHT_NAMESPACE}/datasets/" f"{dataset_name}/shards/{shard_index}"

    @staticmethod
    def lora_checkpoint_key(
        model_version: str,
        round_number: int,
        contributor_peer_id: str | None,
    ) -> str:
        suffix = (
            "global" if contributor_peer_id is None else f"peer-{contributor_peer_id}"
        )

        return (
            f"/{DHT_NAMESPACE}/lora/"
            f"{model_version}/"
            f"round-{round_number}/{suffix}"
        )

    @staticmethod
    def training_round_key(
        round_id: str | Any,
    ) -> str:
        return f"/{DHT_NAMESPACE}/training-rounds/" f"{round_id}/state"

    @staticmethod
    def gradient_update_key(
        round_id: str | Any,
        contributor_peer_id: str,
    ) -> str:
        return (
            f"/{DHT_NAMESPACE}/training-rounds/"
            f"{round_id}/gradients/"
            f"{contributor_peer_id}"
        )


class InMemoryDHTClient(BaseDHTClient):
    """Deterministic in-memory DHT implementation for tests and local MVP."""

    def __init__(self) -> None:
        self._values: dict[str, bytes] = {}
        self._providers: dict[
            str,
            set[str],
        ] = {}

    async def put_value(
        self,
        key: str,
        value: bytes,
        ttl_seconds: int = 3600,
    ) -> bool:
        self._values[key] = value
        return True

    async def get_value(
        self,
        key: str,
    ) -> bytes | None:
        return self._values.get(key)

    async def delete_value(
        self,
        key: str,
    ) -> bool:
        return self._values.pop(key, None) is not None

    async def provide(
        self,
        content_id: str,
    ) -> bool:
        self._providers.setdefault(
            content_id,
            set(),
        ).add("local-peer")

        return True

    async def find_providers(
        self,
        content_id: str,
        limit: int = 10,
    ) -> list[str]:
        providers = list(
            self._providers.get(
                content_id,
                set(),
            )
        )

        return providers[:limit]

    def clear(self) -> None:
        self._values.clear()
        self._providers.clear()


class KuboDHTClient(BaseDHTClient):
    """Kubo (IPFS) RPC-backed DHT client.

    The configured URL must include the Kubo RPC prefix, for example:
    http://127.0.0.1:5001/api/v0
    """

    def __init__(
        self,
        rpc_url: str,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.rpc_url = rpc_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._session: aiohttp.ClientSession | None = None

    async def _get_session(
        self,
    ) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(
                    total=self.timeout_seconds,
                ),
            )

        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    async def put_value(
        self,
        key: str,
        value: bytes,
        ttl_seconds: int = 3600,
    ) -> bool:
        session = await self._get_session()

        form = aiohttp.FormData()
        form.add_field(
            "file",
            value,
            filename="record.json",
            content_type="application/json",
        )

        try:
            async with session.post(
                f"{self.rpc_url}/routing/put",
                params={"arg": key},
                data=form,
            ) as response:
                return response.status == 200
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "DHT put failed: key=%s error=%s",
                key,
                exc,
            )
            return False

    async def get_value(
        self,
        key: str,
    ) -> bytes | None:
        session = await self._get_session()

        try:
            async with session.post(
                f"{self.rpc_url}/routing/get",
                params={"arg": key},
            ) as response:
                if response.status != 200:
                    return None

                return await response.read()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "DHT get failed: key=%s error=%s",
                key,
                exc,
            )
            return None

    async def delete_value(
        self,
        key: str,
    ) -> bool:
        # Public DHTs generally do not support reliable deletion.
        # Records must expire through TTL and versioning.
        logger.warning(
            "DHT delete is not supported by public Kademlia networks: %s",
            key,
        )

        return False

    async def provide(
        self,
        content_id: str,
    ) -> bool:
        session = await self._get_session()

        try:
            async with session.post(
                f"{self.rpc_url}/routing/provide",
                params={"arg": content_id},
            ) as response:
                return response.status == 200
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "DHT provide failed: cid=%s error=%s",
                content_id,
                exc,
            )
            return False

    async def find_providers(
        self,
        content_id: str,
        limit: int = 10,
    ) -> list[str]:
        session = await self._get_session()

        providers: list[str] = []

        try:
            async with session.post(
                f"{self.rpc_url}/routing/findprovs",
                params={
                    "arg": content_id,
                    "num-providers": limit,
                },
            ) as response:
                if response.status != 200:
                    return []

                text = await response.text()

                for line in text.strip().splitlines():
                    if not line:
                        continue

                    event = json.loads(line)

                    if event.get("Type") != 4:
                        continue

                    for peer in event.get(
                        "Responses",
                        [],
                    ):
                        peer_id = peer.get("ID")

                        if peer_id:
                            providers.append(peer_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "DHT find_providers failed: cid=%s error=%s",
                content_id,
                exc,
            )

        return list(dict.fromkeys(providers))
