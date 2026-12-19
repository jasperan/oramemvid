import socket

import pytest
import oracledb
from oramemvid.config import Settings

_schema_initialized = False
_ORACLE_FIXTURES = {"db_conn", "db_pool"}


class OfflineTestNetworkError(AssertionError):
    """An offline test tried to open a network connection."""


@pytest.fixture(autouse=True)
def _offline_tests_cannot_open_sockets(request, monkeypatch):
    """Only Oracle-backed tests may reach a live service; every other test must stay offline.

    A test is Oracle-backed when it carries the `oracle` marker or requests `db_conn`/`db_pool`.
    """
    if request.node.get_closest_marker("oracle") is not None:
        return
    if _ORACLE_FIXTURES & set(request.fixturenames):
        return

    def refuse(*_args, **_kwargs):
        raise OfflineTestNetworkError(
            "offline test opened a network connection: mock the client, "
            "or mark the test `oracle` if it needs a live service"
        )

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


def _acquire_or_skip(db_pool):
    try:
        return db_pool.acquire()
    except oracledb.Error as exc:
        pytest.skip(f"Oracle DB unavailable: {exc}")


@pytest.fixture(scope="session")
def settings():
    return Settings()


@pytest.fixture(scope="session")
def db_pool(settings):
    try:
        pool = oracledb.create_pool(
            user=settings.oracle_user,
            password=settings.oracle_password,
            dsn=settings.oracle_dsn,
            min=1,
            max=5,
        )
    except oracledb.Error as exc:
        pytest.skip(f"Oracle DB unavailable: {exc}")
    yield pool
    pool.close()


@pytest.fixture
def db_conn(db_pool):
    conn = _acquire_or_skip(db_pool)
    yield conn
    conn.rollback()
    db_pool.release(conn)


@pytest.fixture(autouse=True)
def init_schema_for_oracle_tests(request):
    global _schema_initialized
    needs_oracle = (
        "db_pool" in request.fixturenames
        or "db_conn" in request.fixturenames
        or request.node.get_closest_marker("oracle") is not None
    )
    if not needs_oracle or _schema_initialized:
        return

    from oramemvid.db import OnnxModelLoadError, init_schema

    db_pool = request.getfixturevalue("db_pool")
    settings = request.getfixturevalue("settings")
    conn = _acquire_or_skip(db_pool)
    try:
        init_schema(conn, settings)
    except OnnxModelLoadError as exc:
        pytest.skip(f"Oracle ONNX bootstrap unavailable: {exc}")
    finally:
        db_pool.release(conn)
    _schema_initialized = True
