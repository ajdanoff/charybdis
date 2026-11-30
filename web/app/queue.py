from redis import Redis
from rq import Queue

from .config import settings


def get_redis_connection() -> Redis:
    return Redis.from_url(settings.redis_url)


def get_analysis_queue() -> Queue:
    return Queue(
        name=settings.rq_queue_name,
        connection=get_redis_connection(),
    )


def enqueue_analysis_job(job_id: str) -> str:
    queue = get_analysis_queue()

    rq_job = queue.enqueue(
        "web.app.worker.process_video_job",
        job_id,
        job_timeout=settings.job_timeout_seconds,
        result_ttl=86400,
        failure_ttl=604800,
    )

    return rq_job.id
