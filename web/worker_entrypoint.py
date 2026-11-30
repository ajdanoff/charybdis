import logging

from redis import Redis
from rq import Worker

from web.app.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)


def main() -> None:
    settings.ensure_storage_dirs()

    redis_connection = Redis.from_url(settings.redis_url)

    worker = Worker(
        [settings.rq_queue_name],
        connection=redis_connection,
    )

    logger.info(
        "Starting RQ worker for queue '%s'",
        settings.rq_queue_name,
    )

    worker.work(
        with_scheduler=False,
    )


if __name__ == "__main__":
    main()
