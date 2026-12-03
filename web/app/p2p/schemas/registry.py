"""Pydantic schemas for P2P authentication, node registry and training rounds."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    SecretStr,
)

from web.app.p2p.models.registry import (
    NodeStatus,
    RoundStatus,
)

# --- Auth ---


class UserRegisterRequest(BaseModel):
    email: EmailStr
    username: str = Field(
        min_length=3,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_-]+$",
    )
    password: SecretStr = Field(
        min_length=12,
        max_length=128,
    )


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: SecretStr


class AccessTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_seconds: int


class NodeEnrollmentTokenResponse(BaseModel):
    node_enrollment_token: str
    expires_in_seconds: int


class UserRegistrationResponse(BaseModel):
    user_id: uuid.UUID
    access_token: str
    token_type: str = "bearer"
    access_token_expires_in_seconds: int
    node_enrollment_token: str
    node_enrollment_token_expires_in_seconds: int
    run_command: str


# --- P2P nodes ---


class HardwareSpecs(BaseModel):
    model_config = ConfigDict(extra="allow")

    gpu_name: str | None = None
    gpu_vram_mb: int = Field(default=0, ge=0)
    cpu_cores: int = Field(default=0, ge=0)
    ram_mb: int = Field(default=0, ge=0)
    disk_free_mb: int = Field(default=0, ge=0)


class NodeCapabilities(BaseModel):
    lora_training: bool = False
    vlm_inference: bool = False
    dataset_sharding: bool = False
    relay: bool = False


class NodeRegisterRequest(BaseModel):
    enrollment_token: SecretStr
    peer_id: str = Field(
        min_length=10,
        max_length=128,
    )
    multiaddrs: list[str] = Field(
        default_factory=list,
        min_length=1,
    )
    public_ip: str | None = Field(
        default=None,
        max_length=64,
    )
    public_key: str = Field(
        min_length=64,
        max_length=128,
        pattern=r"^[a-fA-F0-9]{64}$",
    )
    port: int = Field(
        ge=1,
        le=65535,
    )
    hardware_specs: HardwareSpecs = Field(
        default_factory=HardwareSpecs,
    )
    capabilities: NodeCapabilities = Field(
        default_factory=NodeCapabilities,
    )


class NodeHeartbeatRequest(BaseModel):
    multiaddrs: list[str] | None = None
    hardware_specs: HardwareSpecs | None = None
    metrics: dict[str, float | int | str] = Field(
        default_factory=dict,
    )
    status: NodeStatus | None = None


class NodeResponse(BaseModel):
    model_config = ConfigDict(
        from_attributes=True,
    )

    id: uuid.UUID
    peer_id: str
    status: NodeStatus
    multiaddrs: list[str]
    hardware_specs: dict[str, Any]
    capabilities: list[str]
    is_online: bool
    is_trusted: bool
    reputation_score: float
    last_heartbeat: datetime | None
    last_probe_at: datetime | None
    last_probe_succeeded: bool | None
    registered_at: datetime
    updated_at: datetime


class NetworkStatusResponse(BaseModel):
    total_nodes: int = Field(ge=0)
    online_nodes: int = Field(ge=0)
    offline_nodes: int = Field(ge=0)
    active_round: TrainingRoundSummaryResponse | None = None
    nodes: list[NodeResponse]


# --- Dataset shards ---


class DatasetShardResponse(BaseModel):
    model_config = ConfigDict(
        from_attributes=True,
    )

    id: uuid.UUID
    video_id: uuid.UUID
    shard_cid: str
    dataset_name: str
    shard_index: int
    size_bytes: int
    telemetry: dict[str, Any]
    user_comment: str
    is_ready_for_training: bool
    is_active: bool
    created_at: datetime


# --- Training rounds ---


class TrainingRoundSummaryResponse(BaseModel):
    model_config = ConfigDict(
        from_attributes=True,
    )

    id: uuid.UUID
    round_number: int
    model_version: str
    status: RoundStatus
    target_participants: int
    current_loss: float | None
    started_at: datetime
    completed_at: datetime | None


class TrainingRoundResponse(BaseModel):
    model_config = ConfigDict(
        from_attributes=True,
    )

    id: uuid.UUID
    round_number: int
    model_version: str
    base_weights_cid: str
    aggregated_weights_cid: str | None
    status: RoundStatus
    target_participants: int
    current_loss: float | None
    training_config: dict[str, Any]
    metrics: dict[str, Any]
    error_message: str | None
    started_at: datetime
    completed_at: datetime | None
    updated_at: datetime


# --- DHT records ---


class DHTPeerRecord(BaseModel):
    """Ephemeral discovery record published by an online P2P node."""

    model_config = ConfigDict(extra="forbid")

    peer_id: str = Field(
        min_length=10,
        max_length=128,
    )

    owner_user_id: uuid.UUID

    multiaddrs: list[str] = Field(
        min_length=1,
    )

    available_vram_mb: int = Field(
        default=0,
        ge=0,
    )

    available_ram_mb: int = Field(
        default=0,
        ge=0,
    )

    cpu_cores: int = Field(
        default=0,
        ge=0,
    )

    supported_models: list[str] = Field(
        default_factory=list,
    )

    capabilities: list[str] = Field(
        default_factory=list,
    )

    status: NodeStatus = NodeStatus.ONLINE

    timestamp: float = Field(
        default_factory=lambda: datetime.now(UTC).timestamp(),
        ge=0,
    )

    ttl_seconds: int = Field(
        default=45,
        ge=1,
        le=600,
    )

    @property
    def expires_at(self) -> float:
        return self.timestamp + self.ttl_seconds


class DHTShardManifest(BaseModel):
    """Global index of dataset shards available for training."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(
        min_length=1,
        max_length=128,
    )

    total_shards: int = Field(
        ge=0,
    )

    ready_shards: int = Field(
        ge=0,
    )

    shard_ids: list[uuid.UUID] = Field(
        default_factory=list,
    )

    updated_at: float = Field(
        default_factory=lambda: datetime.now(UTC).timestamp(),
        ge=0,
    )

    version: int = Field(
        default=1,
        ge=1,
    )


class DHTShardRecord(BaseModel):
    """Metadata for one training-ready video shard."""

    model_config = ConfigDict(extra="forbid")

    video_id: uuid.UUID

    shard_cid: str = Field(
        min_length=8,
        max_length=128,
    )

    dataset_name: str = Field(
        min_length=1,
        max_length=128,
    )

    shard_index: int = Field(
        ge=0,
    )

    size_bytes: int = Field(
        ge=0,
    )

    provider_peer_id: str = Field(
        min_length=10,
        max_length=128,
    )

    owner_user_id: uuid.UUID

    telemetry_hash: str = Field(
        pattern=r"^[a-fA-F0-9]{64}$",
    )

    content_hash: str = Field(
        pattern=r"^[a-fA-F0-9]{64}$",
    )

    user_comment: str = Field(
        default="",
        max_length=2000,
    )

    is_ready_for_training: bool = True

    created_at: float = Field(
        default_factory=lambda: datetime.now(UTC).timestamp(),
        ge=0,
    )

    ttl_seconds: int = Field(
        default=86400,
        ge=60,
        le=604800,
    )


class LoRACheckpointRecord(BaseModel):
    """Versioned LoRA checkpoint or aggregated model update."""

    model_config = ConfigDict(extra="forbid")

    round_number: int = Field(
        ge=1,
    )

    model_version: str = Field(
        min_length=1,
        max_length=64,
    )

    checkpoint_cid: str = Field(
        min_length=8,
        max_length=128,
    )

    parent_weights_cid: str = Field(
        min_length=8,
        max_length=128,
    )

    contributor_peer_id: str | None = Field(
        default=None,
        min_length=10,
        max_length=128,
    )

    is_aggregated: bool = False

    loss_metric: float | None = Field(
        default=None,
        ge=0,
    )

    sample_count: int = Field(
        default=0,
        ge=0,
    )

    created_at: float = Field(
        default_factory=lambda: datetime.now(UTC).timestamp(),
        ge=0,
    )


class DHTTrainingRoundState(BaseModel):
    """Coordination state for one distributed training round."""

    model_config = ConfigDict(extra="forbid")

    round_id: uuid.UUID

    round_number: int = Field(
        ge=1,
    )

    status: RoundStatus

    initiator_user_id: uuid.UUID

    participant_peer_ids: list[str] = Field(
        default_factory=list,
    )

    target_shard_ids: list[uuid.UUID] = Field(
        default_factory=list,
    )

    base_weights_cid: str = Field(
        min_length=8,
        max_length=128,
    )

    aggregated_weights_cid: str | None = Field(
        default=None,
        min_length=8,
        max_length=128,
    )

    created_at: float = Field(
        default_factory=lambda: datetime.now(UTC).timestamp(),
        ge=0,
    )

    ttl_seconds: int = Field(
        default=7200,
        ge=60,
        le=86400,
    )


class DHTGradientUpdateRecord(BaseModel):
    """A signed LoRA update contributed by one participant."""

    model_config = ConfigDict(extra="forbid")

    round_id: uuid.UUID

    round_number: int = Field(
        ge=1,
    )

    contributor_peer_id: str = Field(
        min_length=10,
        max_length=128,
    )

    update_cid: str = Field(
        min_length=8,
        max_length=128,
    )

    base_weights_cid: str = Field(
        min_length=8,
        max_length=128,
    )

    sample_count: int = Field(
        ge=1,
    )

    loss_metric: float | None = Field(
        default=None,
        ge=0,
    )

    signature: str = Field(
        min_length=128,
        max_length=256,
        pattern=r"^[a-fA-F0-9]+$",
    )

    created_at: float = Field(
        default_factory=lambda: datetime.now(UTC).timestamp(),
        ge=0,
    )

    ttl_seconds: int = Field(
        default=7200,
        ge=60,
        le=86400,
    )


class QuorumStatusResponse(BaseModel):
    """Current distributed-training readiness."""

    model_config = ConfigDict(extra="forbid")

    data_ready: bool

    peer_quorum_ready: bool

    quorum_ready: bool

    ready_samples: int = Field(
        ge=0,
    )

    required_samples: int = Field(
        ge=1,
    )

    online_peers: int = Field(
        ge=0,
    )

    required_peers: int = Field(
        ge=1,
    )

    new_samples_since_last_round: int = Field(
        default=0,
        ge=0,
    )

    required_new_samples: int = Field(
        default=0,
        ge=0,
    )


class TrainingRoundCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_version: str = Field(
        min_length=1,
        max_length=64,
    )

    base_weights_cid: str = Field(
        min_length=8,
        max_length=128,
    )

    target_participants: int = Field(
        default=3,
        ge=2,
        le=100,
    )

    training_config: dict[str, Any] = Field(
        default_factory=dict,
    )


class VlmAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_id: uuid.UUID

    model_version: str = Field(
        min_length=1,
        max_length=64,
    )

    min_vram_or_ram_mb: int = Field(
        default=4096,
        ge=0,
    )


class VlmAnalyzeResponse(BaseModel):
    video_id: uuid.UUID
    assigned_peer_id: str
    model_version: str
    checkpoint_cid: str | None
    status: str
    scene_report: str | None
