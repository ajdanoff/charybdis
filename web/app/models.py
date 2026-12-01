import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base
from .p2p.models.registry import (  # noqa: F401
    DatasetShard,
    NodeStatus,
    P2PNode,
    RoundStatus,
    TrainingRound,
    TrainingRoundParticipant,
    TrainingRoundShard,
    UserAccount,
)
from .p2p.models.vlm_jobs import (  # noqa: F401
    VlmAnalysisJob,
    VlmJobStatus,
)


def utcnow() -> datetime:
    return datetime.now(UTC)


class VideoRecord(Base):
    __tablename__ = "videos"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        onupdate=utcnow,
        nullable=False,
    )

    source_type: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
    )

    original_filename: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
    )

    input_path: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    # Data flywheel fields for future VLM fine-tuning
    user_comment: Mapped[str] = mapped_column(
        Text,
        default="",
        nullable=False,
    )

    ready_for_training: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )

    # Artifacts and extracted telemetry
    result_video_path: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    telemetry_json_path: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    summary_json: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB,
        nullable=True,
    )

    telemetry_json: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB,
        nullable=True,
    )

    jobs: Mapped[list["AnalysisJob"]] = relationship(
        back_populates="video",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        CheckConstraint(
            "source_type IN ('upload', 'url')",
            name="ck_videos_source_type",
        ),
        Index("ix_videos_created_at", "created_at"),
        Index("ix_videos_ready_for_training", "ready_for_training"),
    )


class AnalysisJob(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )

    video_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("videos.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        onupdate=utcnow,
        nullable=False,
    )

    config_name: Mapped[str] = mapped_column(
        String(128),
        default="camera_calibration.yaml",
        nullable=False,
    )

    offline_mode: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(24),
        default="queued",
        nullable=False,
        index=True,
    )

    rq_job_id: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    video: Mapped[VideoRecord] = relationship(
        back_populates="jobs",
    )

    progress_percent: Mapped[int] = mapped_column(
        default=0,
        nullable=False,
    )

    current_fps: Mapped[float | None] = mapped_column(
        nullable=True,
    )

    avg_latency_ms: Mapped[float | None] = mapped_column(
        nullable=True,
    )

    processed_frames: Mapped[int | None] = mapped_column(
        nullable=True,
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'processing', 'completed', 'failed', 'cancelled')",
            name="ck_jobs_status",
        ),
        Index("ix_jobs_video_status", "video_id", "status"),
        Index("ix_jobs_created_at", "created_at"),
    )
