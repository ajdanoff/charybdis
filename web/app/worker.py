import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .config import settings
from .database import SessionLocal
from .models import AnalysisJob, VideoRecord

logger = logging.getLogger(__name__)


def _transcode_to_h264(
    raw_video: Path,
    web_video: Path,
) -> None:
    """Convert OpenCV mp4v output to browser-compatible H.264 MP4."""

    if not shutil.which("ffmpeg"):
        raw_video.replace(web_video)
        return

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_video),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-movflags",
        "+faststart",
        str(web_video),
    ]

    process = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )

    if process.returncode == 0 and web_video.exists() and web_video.stat().st_size > 0:
        raw_video.unlink(missing_ok=True)
        return

    logger.warning(
        "FFmpeg transcode failed (code=%s), falling back to raw MP4: %s",
        process.returncode,
        (process.stderr or "")[-300:],
    )

    raw_video.replace(web_video)


def _extract_summary(telemetry: dict[str, Any]) -> dict[str, Any]:
    return {
        "total_frames_processed": telemetry.get(
            "processed_frames",
            0,
        ),
        "dropped_frames": telemetry.get(
            "dropped_frames",
            0,
        ),
        "unique_tracks": telemetry.get(
            "unique_tracks",
            0,
        ),
        "avg_speed_kmh": telemetry.get(
            "avg_speed_kmh",
            0.0,
        ),
        "max_speed_kmh": telemetry.get(
            "max_speed_kmh",
            0.0,
        ),
        "avg_latency_ms": telemetry.get(
            "avg_latency_ms",
            0.0,
        ),
        "p95_latency_ms": telemetry.get(
            "p95_latency_ms",
            0.0,
        ),
    }


def _parse_telemetry(
    telemetry_path: Path,
) -> dict[str, Any]:
    if not telemetry_path.exists():
        raise FileNotFoundError(f"Telemetry JSON not produced: {telemetry_path}")

    with telemetry_path.open(
        "r",
        encoding="utf-8",
    ) as telemetry_file:
        telemetry: dict[str, Any] = json.load(telemetry_file)

    required_fields = (
        "schema_version",
        "camera_name",
        "mode",
        "processed_frames",
        "dropped_frames",
        "unique_tracks",
        "tracks",
    )

    missing_fields = [field for field in required_fields if field not in telemetry]

    if missing_fields:
        raise ValueError(
            "Invalid telemetry JSON schema; missing fields: "
            + ", ".join(missing_fields)
        )

    if not isinstance(telemetry["tracks"], list):
        raise ValueError(  # noqa: TRY004
            "Invalid telemetry JSON schema: 'tracks' must be an array"
        )

    telemetry["summary"] = _extract_summary(telemetry)

    return telemetry


def process_video_job(job_id: str) -> dict[str, Any]:
    """RQ background task executing the C++ traffic_tracker pipeline."""

    db = SessionLocal()

    try:
        job = db.get(AnalysisJob, job_id)

        if not job:
            raise ValueError(f"AnalysisJob '{job_id}' not found in database.")

        video = db.get(VideoRecord, job.video_id)

        if not video:
            raise ValueError(f"VideoRecord '{job.video_id}' not found in database.")

        job.status = "processing"
        job.error_message = None
        db.commit()

        settings.ensure_storage_dirs()

        raw_video_path = settings.outputs_dir / f"{job.id}_raw.mp4"
        final_video_path = settings.outputs_dir / f"{job.id}_tracked.mp4"
        telemetry_path = settings.telemetry_dir / f"{job.id}_telemetry.json"

        config_path = settings.configs_dir / job.config_name

        if not config_path.is_file():
            raise FileNotFoundError(f"Camera config not found: {config_path}")

        model_path = Path(settings.yolo_model_path)

        if not model_path.is_file():
            raise FileNotFoundError(f"YOLO ONNX model not found: {model_path}")

        command = [
            str(settings.cpp_binary),
            video.input_path,
            str(model_path),
            str(raw_video_path),
            "--config",
            str(config_path),
            "--telemetry-json",
            str(telemetry_path),
        ]

        if job.offline_mode:
            command.append("--offline")

        logger.info(
            "Executing C++ pipeline for job %s",
            job.id,
        )

        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=settings.job_timeout_seconds,
            check=False,
        )

        if process.returncode != 0 or not raw_video_path.exists():
            error_output = (process.stderr or process.stdout or "Unknown C++ error")[
                -800:
            ]

            raise RuntimeError(
                f"traffic_tracker exited with code "
                f"{process.returncode}: {error_output}"
            )

        _transcode_to_h264(
            raw_video_path,
            final_video_path,
        )

        telemetry_data = _parse_telemetry(telemetry_path)

        video.result_video_path = str(final_video_path)
        video.telemetry_json_path = str(telemetry_path)
        video.summary_json = telemetry_data["summary"]
        video.telemetry_json = telemetry_data

        job.status = "completed"
        job.progress_percent = 100
        job.processed_frames = telemetry_data["processed_frames"]
        job.avg_latency_ms = telemetry_data["avg_latency_ms"]

        db.commit()

        logger.info(
            "Job %s completed successfully.",
            job.id,
        )

        return {
            "job_id": job.id,
            "video_id": str(video.id),
            "status": job.status,
            "summary": telemetry_data["summary"],
        }

    except Exception as exc:
        logger.exception(
            "Job %s failed: %s",
            job_id,
            exc,  # noqa: TRY401
        )

        db.rollback()

        failed_job = db.get(AnalysisJob, job_id)

        if failed_job:
            failed_job.status = "failed"
            failed_job.error_message = str(exc)[:1000]
            db.commit()

        raise

    finally:
        db.close()
