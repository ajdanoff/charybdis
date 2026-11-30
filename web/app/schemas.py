from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

VideoSourceType = Literal["upload", "url"]
JobStatus = Literal[
    "queued",
    "processing",
    "completed",
    "failed",
    "cancelled",
]


class VideoUploadResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    created_at: datetime
    source_type: VideoSourceType
    original_filename: str
    user_comment: str
    ready_for_training: bool


class JobCreateRequest(BaseModel):
    video_id: UUID = Field(
        ...,
        description="UUID загруженного видео из POST /videos/upload",
    )

    config_name: str = Field(
        default="camera_calibration.yaml",
        description="Имя YAML-профиля калибровки камеры",
    )

    offline_mode: bool = Field(
        default=True,
        description="Offline-режим: обработка без пропуска кадров",
    )

    @field_validator("config_name")
    @classmethod
    def validate_config_name(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("config_name must not be empty")

        if "/" in value or "\\" in value or ".." in value:
            raise ValueError("config_name must be a file name, not a path")

        if not value.endswith((".yaml", ".yml")):
            raise ValueError("config_name must be a YAML file")

        return value


class JobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    video_id: UUID
    created_at: datetime
    updated_at: datetime
    config_name: str
    offline_mode: bool
    status: JobStatus
    rq_job_id: str | None = None
    error_message: str | None = None


class TelemetrySummaryResponse(BaseModel):
    video_id: UUID
    camera_name: str
    mode: Literal["offline", "realtime"]
    user_comment: str
    ready_for_training: bool
    summary: dict[str, Any]


class TelemetryTrackSampleResponse(BaseModel):
    frame_id: int
    timestamp_ms: int
    world_x_m: float
    world_y_m: float
    speed_kmh: float


class TelemetryTrackResponse(BaseModel):
    track_id: int
    class_id: int
    samples: list[TelemetryTrackSampleResponse]


class TelemetryResponse(BaseModel):
    schema_version: int
    camera_name: str
    mode: Literal["offline", "realtime"]
    processed_frames: int
    dropped_frames: int
    unique_tracks: int
    avg_speed_kmh: float
    max_speed_kmh: float
    avg_latency_ms: float
    p95_latency_ms: float
    tracks: list[TelemetryTrackResponse]


class JobProgressResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    status: JobStatus
    progress_percent: int = Field(ge=0, le=100)
    current_fps: float | None = None
    avg_latency_ms: float | None = None
    processed_frames: int | None = None
    error_message: str | None = None
