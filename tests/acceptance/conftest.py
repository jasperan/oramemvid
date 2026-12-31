"""Fixtures for the acceptance suite.

With ORAMEMVID_ORACLE_ADMIN_USER and ORAMEMVID_ORACLE_ADMIN_PASSWORD set, the suite runs in
throwaway schemas that are dropped afterwards. Without them it runs in the configured schema
under unique URIs, and the tests that damage or migrate a schema skip.
"""

import uuid
import warnings
from contextlib import contextmanager
from dataclasses import dataclass

import oracledb
import pytest

from oramemvid.config import Settings
from oramemvid.db import init_schema

from .support import WordEmbedding

_CALL_TIMEOUT_MS = 60_000


@dataclass
class Schema:
    settings: Settings
    pool: oracledb.ConnectionPool

    @contextmanager
    def connect(self):
        conn = self.pool.acquire()
        conn.call_timeout = _CALL_TIMEOUT_MS
        try:
            yield conn
        finally:
            conn.rollback()
            conn.call_timeout = 0
            self.pool.release(conn)

    @contextmanager
    def new_session(self):
        """A session outside the pool, with no statements prepared before."""
        conn = oracledb.connect(
            user=self.settings.oracle_user, password=self.settings.oracle_password,
            dsn=self.settings.oracle_dsn,
        )
        conn.call_timeout = _CALL_TIMEOUT_MS
        try:
            yield conn
        finally:
            conn.rollback()
            conn.close()


def _connect_or_skip(settings: Settings, user: str, password: str) -> oracledb.Connection:
    try:
        return oracledb.connect(user=user, password=password, dsn=settings.oracle_dsn)
    except oracledb.Error as exc:
        pytest.skip(f"Oracle DB unavailable: {exc}")


def _open(settings: Settings) -> Schema:
    pool = oracledb.create_pool(
        user=settings.oracle_user, password=settings.oracle_password, dsn=settings.oracle_dsn,
        min=1, max=20,
    )
    return Schema(settings, pool)


@contextmanager
def throwaway_schema(settings: Settings, **overrides):
    """A new, empty user with the grants docker/startup gives the oramemvid user."""
    if not (settings.oracle_admin_user and settings.oracle_admin_password):
        pytest.skip("needs ORAMEMVID_ORACLE_ADMIN_USER and ORAMEMVID_ORACLE_ADMIN_PASSWORD")
    user = f"OMV_ACC_{uuid.uuid4().hex[:10]}".upper()
    password = f"Omv_{uuid.uuid4().hex[:16]}"
    admin = _connect_or_skip(settings, settings.oracle_admin_user, settings.oracle_admin_password)
    cursor = admin.cursor()
    cursor.execute(
        f"CREATE USER {user} IDENTIFIED BY {password} DEFAULT TABLESPACE users QUOTA UNLIMITED ON users"
    )
    cursor.execute(f"GRANT DB_DEVELOPER_ROLE, CREATE MINING MODEL TO {user}")
    schema = _open(settings.model_copy(update={
        "oracle_user": user, "oracle_password": password,
        "embedding_provider": "ollama", **overrides,
    }))
    try:
        yield schema
    finally:
        schema.pool.close(force=True)
        try:
            cursor.execute(f"DROP USER {user} CASCADE")
        except oracledb.DatabaseError as exc:
            warnings.warn(f"could not drop throwaway schema {user}: {exc}", stacklevel=2)
        admin.close()


@pytest.fixture(scope="session")
def schema(settings):
    if not (settings.oracle_admin_user and settings.oracle_admin_password):
        _connect_or_skip(settings, settings.oracle_user, settings.oracle_password).close()
        schema = _open(settings.model_copy(update={"embedding_provider": "ollama"}))
        with schema.connect() as conn:
            init_schema(conn, schema.settings)
        yield schema
        schema.pool.close(force=True)
        return
    with throwaway_schema(settings) as schema:
        with schema.connect() as conn:
            init_schema(conn, schema.settings)
        yield schema


@pytest.fixture
def empty_schema(settings):
    with throwaway_schema(settings) as schema:
        yield schema


@pytest.fixture
def private_schema(empty_schema):
    with empty_schema.connect() as conn:
        init_schema(conn, empty_schema.settings)
    return empty_schema


@pytest.fixture
def conn(schema):
    with schema.connect() as conn:
        yield conn


@pytest.fixture
def provider():
    return WordEmbedding()


@pytest.fixture
def ns():
    """A word no other test uses. It works as a URI prefix, an entity and a search token."""
    return f"ns{uuid.uuid4().hex[:10]}"
