from pathlib import Path

from pydantic import PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TRAFFIC_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = (
        "postgresql+psycopg://traffic:traffic@postgres:5432/traffic_analytics"
    )

    redis_url: str = "redis://redis:6379/0"
    rq_queue_name: str = "traffic_cv"

    storage_dir: Path = Path("/app/data")
    configs_dir: Path = Path("/app/configs")

    cpp_binary: str = "/usr/local/bin/traffic_tracker"
    yolo_model_path: str = "/app/models/yolov8n.onnx"

    max_upload_size_mb: PositiveInt = 500
    job_timeout_seconds: PositiveInt = 3600
    worker_concurrency: PositiveInt = 1

    database_echo: bool = False

    database_pool_size: PositiveInt = 5
    database_max_overflow: PositiveInt = 10
    database_pool_timeout_seconds: PositiveInt = 30
    database_pool_recycle_seconds: PositiveInt = 1800

    job_result_ttl_seconds: PositiveInt = 86400
    job_failure_ttl_seconds: PositiveInt = 604800

    jwt_secret_key: str = "change-me-in-local-development-only"

    jwt_algorithm: str = "HS256"

    jwt_issuer: str = "traffic-homography-tracker"
    jwt_audience: str = "traffic-p2p"

    access_token_expire_minutes: int = 30

    refresh_token_expire_minutes: int = 60 * 24 * 7

    node_enrollment_token_expire_minutes: int = 15

    p2p_dht_backend: str = "memory"
    p2p_kubo_rpc_url: str = "http://127.0.0.1:5001/api/v0"

    ipfs_kubo_rpc_url: str = "http://127.0.0.1:5001/api/v0"
    ipfs_timeout_seconds: int = 300

    @property
    def uploads_dir(self) -> Path:
        return self.storage_dir / "uploads"

    @property
    def outputs_dir(self) -> Path:
        return self.storage_dir / "outputs"

    @property
    def telemetry_dir(self) -> Path:
        return self.storage_dir / "telemetry"

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_storage_dirs(self) -> None:
        for directory in (
            self.uploads_dir,
            self.outputs_dir,
            self.telemetry_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
