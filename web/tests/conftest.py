import os
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from web.app import models  # noqa: F401
from web.app.database import Base, get_async_session, get_db
from web.app.main import app

SYNC_TEST_DATABASE_URL = "sqlite+pysqlite:///:memory:"

ASYNC_TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"

TEST_DATABASE_URL = os.getenv(
    "TEST_DATABASE_URL",
    "sqlite+aiosqlite:///:memory:",
)


@pytest_asyncio.fixture(scope="function")
async def async_engine() -> AsyncGenerator[
    object,
    None,
]:
    engine = create_async_engine(
        ASYNC_TEST_DATABASE_URL,
        echo=False,
        poolclass=StaticPool,
    )

    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all,
        )

    yield engine

    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.drop_all,
        )

    await engine.dispose()


@pytest_asyncio.fixture
async def async_session_factory(
    async_engine,
) -> AsyncGenerator[
    async_sessionmaker[AsyncSession],
    None,
]:
    session_factory = async_sessionmaker(
        bind=async_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    yield session_factory

    await async_engine.dispose()


from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles


@compiles(JSONB, "sqlite")
def compile_jsonb_sqlite(type_, compiler, **kw):
    return "JSON"


@pytest.fixture
def db_engine():
    engine = create_engine(
        SYNC_TEST_DATABASE_URL,
        connect_args={
            "check_same_thread": False,
        },
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    yield engine

    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def db_session(db_engine):
    TestingSessionLocal = sessionmaker(
        bind=db_engine,
        autoflush=False,
        autocommit=False,
    )

    session = TestingSessionLocal()

    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client(db_session, async_session_factory):
    def override_get_db():
        try:
            yield db_session
        finally:
            db_session.rollback()

    async def override_get_async_session():
        async with async_session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_async_session] = override_get_async_session

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture
def auth_headers(client):
    register_response = client.post(
        "/auth/register",
        json={
            "email": "node-owner@example.com",
            "username": "node_owner",
            "password": "StrongPassword123",
        },
    )

    assert register_response.status_code == 201

    payload = register_response.json()

    return {"Authorization": (f"Bearer {payload['access_token']}")}, payload
