from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import settings
from .database import get_db
from .models import AnalysisJob, VideoRecord
from .p2p.api.routes import router as p2p_router
from .queue import enqueue_analysis_job
from .schemas import (
    JobCreateRequest,
    JobProgressResponse,
    JobResponse,
    TelemetryResponse,
    TelemetrySummaryResponse,
    VideoUploadResponse,
)

DbSession = Annotated[Session, Depends(get_db)]


ALLOWED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".mts",
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.ensure_storage_dirs()
    yield


app = FastAPI(
    title="Traffic Homography Analytics API",
    version="0.2.0",
    lifespan=lifespan,
)

app.include_router(p2p_router)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

if not STATIC_DIR.is_dir():
    STATIC_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/videos/upload",
    response_model=VideoUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_video(
    file: Annotated[UploadFile | None, File()] = None,
    stream_url: Annotated[str, Form()] = "",
    user_comment: Annotated[str, Form()] = "",
    db: DbSession = None,
) -> VideoRecord:
    clean_comment = user_comment.strip()

    video = VideoRecord(
        source_type="upload",
        original_filename="",
        input_path="",
        user_comment=clean_comment,
        ready_for_training=bool(clean_comment),
    )

    if file is not None and file.filename:
        original_filename = Path(file.filename).name
        suffix = Path(original_filename).suffix.lower()

        if suffix not in ALLOWED_VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "Unsupported video format. "
                    f"Allowed extensions: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}."
                ),
            )

        destination = settings.uploads_dir / f"{video.id}{suffix}"

        uploaded_bytes = 0
        max_bytes = settings.max_upload_size_bytes

        with destination.open("wb") as output_file:
            while chunk := await file.read(1024 * 1024):
                uploaded_bytes += len(chunk)

                if uploaded_bytes > max_bytes:
                    output_file.close()
                    destination.unlink(missing_ok=True)

                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=(
                            "Uploaded file exceeds the maximum allowed size "
                            f"of {settings.max_upload_size_mb} MB."
                        ),
                    )

                output_file.write(chunk)

        if uploaded_bytes == 0:
            destination.unlink(missing_ok=True)

            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        video.source_type = "upload"
        video.original_filename = original_filename
        video.input_path = str(destination)

    elif stream_url.strip():
        clean_url = stream_url.strip()

        if not clean_url.startswith(("rtsp://", "rtsps://", "http://", "https://")):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "stream_url must start with rtsp://, rtsps://, "
                    "http:// or https://."
                ),
            )

        video.source_type = "url"
        video.original_filename = clean_url
        video.input_path = clean_url

    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=("Provide either a video 'file' or a non-empty 'stream_url'."),
        )

    db.add(video)
    db.commit()
    db.refresh(video)

    return video


@app.post(
    "/jobs",
    response_model=JobResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_job(
    payload: JobCreateRequest,
    db: DbSession = None,
) -> AnalysisJob:
    video = db.get(VideoRecord, payload.video_id)

    if not video:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    job = AnalysisJob(
        video_id=video.id,
        config_name=payload.config_name,
        offline_mode=payload.offline_mode,
        status="queued",
    )

    db.add(job)
    db.commit()
    db.refresh(job)

    try:
        rq_job_id = enqueue_analysis_job(job.id)
    except Exception as exc:
        job.status = "failed"
        job.error_message = f"Failed to enqueue job to Redis: {exc}"
        db.commit()

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Task queue (Redis) is unavailable.",
        ) from exc

    job.rq_job_id = rq_job_id
    db.commit()
    db.refresh(job)

    return job


@app.get(
    "/jobs/{job_id}",
    response_model=JobResponse,
)
def get_job(
    job_id: str,
    db: DbSession = None,
) -> AnalysisJob:
    job = db.get(AnalysisJob, job_id)

    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found.",
        )

    return job


@app.get(
    "/jobs/{job_id}/progress",
    response_model=JobProgressResponse,
)
def get_job_progress(
    job_id: str,
    db: DbSession = None,
) -> AnalysisJob:
    job = db.get(AnalysisJob, job_id)

    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found.",
        )

    return job


@app.get(
    "/videos/{video_id}/result",
    response_class=FileResponse,
)
def get_video_result(
    video_id: UUID,
    db: DbSession = None,
) -> FileResponse:
    video = db.get(VideoRecord, video_id)

    if not video:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    if not video.result_video_path:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Result video is not ready yet.",
        )

    result_file = Path(video.result_video_path)

    if not result_file.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Result video file missing on storage.",
        )

    return FileResponse(
        path=result_file,
        media_type="video/mp4",
        filename=f"{video.id}_tracked.mp4",
    )


@app.get(
    "/videos/{video_id}/telemetry",
    response_model=TelemetryResponse,
)
def get_video_telemetry(
    video_id: UUID,
    db: DbSession = None,
) -> dict[str, Any]:
    video = db.get(VideoRecord, video_id)

    if not video:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    if not video.telemetry_json:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Telemetry data is not ready yet.",
        )

    return video.telemetry_json


@app.get(
    "/videos/{video_id}/summary",
    response_model=TelemetrySummaryResponse,
)
def get_video_summary(
    video_id: UUID,
    db: DbSession = None,
) -> TelemetrySummaryResponse:
    video = db.get(VideoRecord, video_id)

    if not video:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    if not video.summary_json or not video.telemetry_json:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Summary data is not ready yet.",
        )

    return TelemetrySummaryResponse(
        video_id=video.id,
        camera_name=video.telemetry_json.get(
            "camera_name",
            "unknown",
        ),
        mode=video.telemetry_json.get(
            "mode",
            "offline",
        ),
        user_comment=video.user_comment,
        ready_for_training=video.ready_for_training,
        summary=video.summary_json,
    )


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    index_path = STATIC_DIR / "index.html"

    if not index_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="UI is not built or index.html is missing.",
        )

    return FileResponse(index_path)


@app.get(
    "/jobs",
    response_model=list[JobResponse],
)
def list_all_jobs(
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    db: DbSession = None,
) -> list[AnalysisJob]:
    statement = select(AnalysisJob).order_by(AnalysisJob.created_at.desc()).limit(limit)

    return list(db.scalars(statement).all())


@app.get(
    "/videos",
    response_model=list[VideoUploadResponse],
)
def list_all_videos(
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    ready_only: Annotated[bool, Query()] = False,
    db: DbSession = None,
) -> list[VideoRecord]:
    statement = select(VideoRecord)
    if ready_only:
        statement = statement.where(VideoRecord.ready_for_training.is_(True))

    statement = statement.order_by(VideoRecord.created_at.desc()).limit(limit)
    return list(db.scalars(statement).all())


app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static",
)
