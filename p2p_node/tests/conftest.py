"""Shared pytest fixtures for P2P worker tests."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest_asyncio
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from web.app.database import Base
from web.app.models import VideoRecord  # noqa: F401
from web.app.p2p.models.registry import (  # noqa: F401
    DatasetShard,
    P2PNode,
    TrainingRound,
    UserAccount,
)

# Import model modules so that SQLAlchemy registers every table
# on Base.metadata before create_all() is called.


@pytest_asyncio.fixture
async def async_session_factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Provide an isolated in-memory SQLite database for every test."""

    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )

    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all,
        )

    factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    try:
        yield factory
    finally:
        await engine.dispose()
