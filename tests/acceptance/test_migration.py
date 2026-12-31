"""A version 1 database, built with its own DDL, opened by the current code."""

import array
import hashlib
import os
import subprocess
import sys
import time
from datetime import datetime

import oracledb
import pytest

from oramemvid.db import init_schema
from oramemvid.frames import get_frame, list_frames
from oramemvid.ingest import ingest_text
from oramemvid.memory_cards import get_memory_card, list_memory_cards
from oramemvid.timeline import get_timeline, verify

from .support import (
    MODES, WordEmbedding, doc_uri, expected, found, head, search, stored, word_vector,
)

pytestmark = pytest.mark.oracle

V1_DDL = [
    """CREATE TABLE schema_version (
        version NUMBER PRIMARY KEY, applied_at TIMESTAMP DEFAULT SYSTIMESTAMP)""",
    """CREATE TABLE documents (
        doc_id NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        filename VARCHAR2(1000) NOT NULL, doc_type VARCHAR2(20) NOT NULL,
        file_hash VARCHAR2(64) NOT NULL, total_frames NUMBER DEFAULT 0,
        ingested_at TIMESTAMP DEFAULT SYSTIMESTAMP,
        CONSTRAINT documents_hash_uk UNIQUE (file_hash))""",
    """CREATE TABLE frames (
        frame_id NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        uri VARCHAR2(1000) NOT NULL, title VARCHAR2(500), content CLOB NOT NULL,
        content_hash VARCHAR2(64) NOT NULL, encoding VARCHAR2(20) DEFAULT 'raw',
        doc_id NUMBER REFERENCES documents(doc_id), tags JSON,
        embedding VECTOR(384, FLOAT32), created_at TIMESTAMP DEFAULT SYSTIMESTAMP,
        CONSTRAINT frames_hash_uk UNIQUE (content_hash))""",
    """CREATE TABLE memory_cards (
        card_id NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        entity VARCHAR2(500) NOT NULL, slot VARCHAR2(500) NOT NULL, card_value CLOB NOT NULL,
        kind VARCHAR2(50) NOT NULL, source_frame_id NUMBER REFERENCES frames(frame_id),
        confidence NUMBER(3,2) DEFAULT 1.0, created_at TIMESTAMP DEFAULT SYSTIMESTAMP,
        expires_at TIMESTAMP,
        CONSTRAINT memory_cards_kind_ck CHECK (
            kind IN ('Fact','Preference','Event','Profile','Relationship','Goal')))""",
    """CREATE INDEX frames_content_idx ON frames(content)
        INDEXTYPE IS CTXSYS.CONTEXT PARAMETERS ('SYNC (ON COMMIT)')""",
    """CREATE VECTOR INDEX frames_vec_idx ON frames(embedding) ORGANIZATION INMEMORY NEIGHBOR GRAPH""",
    "INSERT INTO schema_version (version) VALUES (1)",
]

FRAMES = [
    ("file://notes.txt/chunk/0", "notes.txt (chunk 0)", "alpha part of the notes", 1, None, datetime(2026, 1, 2, 3, 4, 5, 678901)),
    ("file://notes.txt/chunk/1", "notes.txt (chunk 1)", "beta part of the notes", 1, None, datetime(2026, 1, 2, 3, 4, 5, 700000)),
    ("v1://deleted", "to be deleted", "removed before the move", None, None, datetime(2026, 2, 1)),
    ("v1://fact", "", "gamma fact 東京", None, '{"team": "red", "area": "é"}', datetime(2026, 3, 1, 12)),
    ("v1://long", None, "delta " * 9000, None, None, datetime(2026, 2, 15)),
]


@pytest.fixture
def v1(empty_schema):
    with empty_schema.connect() as conn:
        cursor = conn.cursor()
        for statement in V1_DDL:
            cursor.execute(statement)
        cursor.execute(
            "INSERT INTO documents (filename, doc_type, file_hash, total_frames, ingested_at) "
            "VALUES ('notes.txt', 'txt', :hash, 2, TIMESTAMP '2026-01-02 03:04:05')", {"hash": "a" * 64},
        )
        for uri, title, content, doc_id, tags, created_at in FRAMES:
            cursor.setinputsizes(content=oracledb.DB_TYPE_CLOB, created_at=oracledb.DB_TYPE_TIMESTAMP)
            cursor.execute(
                "INSERT INTO frames (uri, title, content, content_hash, doc_id, tags, embedding, created_at) "
                "VALUES (:uri, :title, :content, :hash, :doc_id, :tags, :embedding, :created_at)",
                {
                    "uri": uri, "title": title, "content": content,
                    "hash": hashlib.sha256(content.encode()).hexdigest(), "doc_id": doc_id, "tags": tags,
                    "embedding": array.array("f", word_vector(content)), "created_at": created_at,
                },
            )
        cursor.execute("DELETE FROM frames WHERE uri = 'v1://deleted'")
        cursor.executemany(
            "INSERT INTO memory_cards (entity, slot, card_value, kind, source_frame_id, confidence, "
            "created_at, expires_at) VALUES (:1, :2, :3, :4, :5, :6, :7, :8)",
            [
                ("ada", "city", "Lisbon", "Fact", 4, 0.9, datetime(2026, 3, 1, 12, 1), None),
                ("ada", "desk", "12", "Fact", None, 0.5, datetime(2026, 3, 2), datetime(2026, 4, 1)),
                ("ada", "goal", "sail", "Goal", 1, None, datetime(2026, 3, 3), datetime(2099, 1, 1)),
            ],
        )
        conn.commit()
    return empty_schema


def _check(conn):
    kept = {n: row for n, row in enumerate(FRAMES, start=1) if row[0] != "v1://deleted"}
    listed = list_frames(conn, limit=100)
    assert [f["frame_id"] for f in sorted(listed, key=lambda f: f["frame_id"])] == sorted(kept)
    for frame_id, (uri, title, content, doc_id, tags, created_at) in kept.items():
        frame = get_frame(conn, frame_id)
        assert (frame["uri"], frame["title"] or None) == (uri, title or None)
        assert frame["content"] == content
        assert frame["content_hash"] == hashlib.sha256(content.encode()).hexdigest()
        assert frame["doc_id"] == doc_id
        assert frame["tags"] == ({"team": "red", "area": "é"} if tags else None)
        assert datetime.fromisoformat(frame["created_at"]).replace(tzinfo=None) == created_at
        assert frame["status"] == "current"
    assert get_frame(conn, 3) is None
    assert [(c["card_id"], c["value"]) for c in list_memory_cards(conn, entity="ada")] == [
        (1, "Lisbon"), (2, "12"), (3, "sail"),
    ]
    assert [c["value"] for c in list_memory_cards(conn, entity="ada", include_expired=False)] == ["Lisbon", "sail"]
    card = get_memory_card(conn, 2)
    assert (card["confidence"], card["source_frame_id"]) == (0.5, None)
    assert card["created_at"].startswith("2026-03-02T00:00:00")
    assert card["expires_at"].startswith("2026-04-01T00:00:00")
    assert get_memory_card(conn, 1)["source_frame_id"] == 4
    row = conn.cursor().execute("SELECT filename, file_hash, total_frames, ingested_at FROM documents").fetchone()
    assert row == ("notes.txt", "a" * 64, 2, datetime(2026, 1, 2, 3, 4, 5))
    result = verify(conn)
    assert result["ok"], result
    assert result["frames_checked"] == len(kept)


def test_v1_data_survives_the_move_and_a_rerun(v1):
    provider = WordEmbedding()
    with v1.connect() as conn:
        init_schema(conn, v1.settings)
        _check(conn)
        timeline = get_timeline(conn, limit=1000)
        assert timeline
        init_schema(conn, v1.settings)
        assert get_timeline(conn, limit=1000) == timeline
        _check(conn)
        for mode in MODES:
            assert search(conn, mode, "gamma", provider, top_k=1)[0]["frame_id"] == 4

        moved = head(conn)
        before = stored(conn, "")
        created = ingest_text(conn, "gamma fact revised", "v1://fact", provider)
        assert created["superseded"] == 1
        assert created["frame_ids"][0] > 5
        assert get_frame(conn, 4)["status"] == "superseded"
        assert stored(conn, "v1://fact") == expected({"v1://fact": ["gamma fact revised"]})
        assert stored(conn, "", moved) == before
        for mode in MODES:
            rows = found(conn, mode, "gamma", provider, "v1://fact", as_of=moved)
            assert set(rows) == {("v1://fact", "gamma fact 東京")}
        ingest_text(conn, "the notes are one chunk now", "file://notes.txt", provider)
        assert sum(doc_uri(uri) == "file://notes.txt" for uri, _ in stored(conn, "")) == 1
        assert verify(conn)["ok"]


def test_two_processes_may_start_at_once(v1):
    from .support import run_threads

    def start():
        with v1.connect() as conn:
            init_schema(conn, v1.settings)

    run_threads(start, start, start, timeout=180)
    with v1.connect() as conn:
        _check(conn)


@pytest.mark.parametrize("delay", [0.05, 0.3, 0.7, 1.2, 2.0, 3.0])
def test_a_migration_killed_half_way_can_be_run_again(v1, delay):
    """The whole process dies without a chance to clean up, at several points of the move."""
    script = (
        "import sys, oramemvid.db as db; from oramemvid.config import Settings; s = Settings(); "
        "import oracledb; c = oracledb.connect(user=s.oracle_user, password=s.oracle_password, dsn=s.oracle_dsn); "
        "print('ready', flush=True); db.init_schema(c, s); print('done', flush=True)"
    )
    env = dict(
        os.environ,
        ORAMEMVID_ORACLE_DSN=v1.settings.oracle_dsn, ORAMEMVID_ORACLE_USER=v1.settings.oracle_user,
        ORAMEMVID_ORACLE_PASSWORD=v1.settings.oracle_password, ORAMEMVID_EMBEDDING_PROVIDER="ollama",
    )
    process = subprocess.Popen([sys.executable, "-c", script], env=env, stdout=subprocess.PIPE, text=True)
    assert process.stdout.readline() == "ready\n"
    time.sleep(delay)
    process.kill()
    process.wait(10)
    with v1.connect() as conn:
        init_schema(conn, v1.settings)
        _check(conn)
        init_schema(conn, v1.settings)
        _check(conn)


def test_v1_versions_of_one_uri_keep_their_ids_and_can_be_superseded(v1):
    """Version 1 kept every text ever put at a URI. Which of them is current is not in the contract."""
    provider = WordEmbedding()
    with v1.connect() as conn:
        cursor = conn.cursor()
        texts = ["first draft", "second draft", "third draft"]
        for minute, text in enumerate(texts):
            cursor.setinputsizes(created_at=oracledb.DB_TYPE_TIMESTAMP)
            cursor.execute(
                "INSERT INTO frames (uri, content, content_hash, embedding, created_at) "
                "VALUES ('v1://draft', :content, :hash, :embedding, :created_at)",
                {
                    "content": text, "hash": hashlib.sha256(text.encode()).hexdigest(),
                    "embedding": array.array("f", word_vector(text)), "created_at": datetime(2026, 5, 1, 9, minute),
                },
            )
        conn.commit()
        init_schema(conn, v1.settings)
        assert [get_frame(conn, frame_id)["content"] for frame_id in (6, 7, 8)] == texts
        assert expected({"v1://draft": ["third draft"]}) <= stored(conn, "v1://draft")
        assert verify(conn)["ok"]
        ingest_text(conn, "fourth draft", "v1://draft", provider)
        assert stored(conn, "v1://draft") == expected({"v1://draft": ["fourth draft"]})
        assert verify(conn)["ok"]


def test_an_empty_database_starts_with_an_empty_sound_timeline(private_schema):
    with private_schema.connect() as conn:
        result = verify(conn)
        assert result["ok"], result
        assert (result["frames_checked"], result["payloads_checked"]) == (0, 0)
        assert list_frames(conn) == []
        assert all(not c["frames"] for c in get_timeline(conn))
