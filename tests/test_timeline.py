"""The append-only timeline on a real database: order, rewind, rollback, tampering and purge.

Tests that damage a schema or migrate one need ORAMEMVID_ORACLE_ADMIN_USER and
ORAMEMVID_ORACLE_ADMIN_PASSWORD, and run in a schema of their own.
"""

import array
import hashlib
import re
import threading
import uuid
from datetime import datetime, timedelta

import oracledb
import pytest

from oramemvid import schema
from oramemvid.db import init_schema
from oramemvid.embeddings import EmbeddingProvider
from oramemvid.entity_profile import get_entity_profile
from oramemvid.frames import (
    count_frames,
    create_frame,
    delete_frame,
    get_frame,
    list_frames,
)
from oramemvid.ingest import ingest_file, ingest_text
from oramemvid.memory_cards import (
    create_cards_from_llm,
    create_memory_card,
    list_memory_cards,
)
from oramemvid.search import search_hybrid, search_text, search_vector
from oramemvid.timeline import (
    diff,
    get_history,
    get_timeline,
    purge_frame,
    resolve_as_of,
    verify,
)

pytestmark = pytest.mark.oracle


class WordEmbedding(EmbeddingProvider):
    """Texts that share words are close."""

    is_in_database = False

    def embed(self, text):
        values = [0.01] + [0.0] * 383
        for word in re.findall(r"\w+", text.lower()):
            values[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 383 + 1] += 1.0
        return values


class CityLLM:
    """Reads "X lives in Y" as a card."""

    def extract_memories(self, content):
        return [
            {"entity": who, "slot": "city", "value": city}
            for who, city in re.findall(r"(\w+) lives in (\w+)", content)
        ]


@pytest.fixture
def provider():
    return WordEmbedding()


@pytest.fixture
def ns():
    return f"ns{uuid.uuid4().hex[:10]}"


@pytest.fixture
def own_schema(settings, db_pool):
    """Connections to a new, empty schema."""
    if not (settings.oracle_admin_user and settings.oracle_admin_password):
        pytest.skip("needs ORAMEMVID_ORACLE_ADMIN_USER and ORAMEMVID_ORACLE_ADMIN_PASSWORD")
    user, password = f"OMV_T_{uuid.uuid4().hex[:10]}".upper(), f"Omv_{uuid.uuid4().hex[:16]}"
    admin = oracledb.connect(
        user=settings.oracle_admin_user, password=settings.oracle_admin_password, dsn=settings.oracle_dsn,
    )
    cursor = admin.cursor()
    cursor.execute(
        f"CREATE USER {user} IDENTIFIED BY {password} DEFAULT TABLESPACE users QUOTA UNLIMITED ON users"
    )
    cursor.execute(f"GRANT DB_DEVELOPER_ROLE, CREATE MINING MODEL TO {user}")
    opened = []

    def connect():
        opened.append(oracledb.connect(user=user, password=password, dsn=settings.oracle_dsn))
        return opened[-1]

    connect.settings = settings.model_copy(update={"embedding_provider": "ollama"})
    yield connect
    for conn in opened:
        if conn.is_healthy():
            conn.close()
    cursor.execute(f"DROP USER {user} CASCADE")
    admin.close()


def _head(conn):
    newest = get_timeline(conn, limit=1, reverse=True)
    return newest[0]["commit_seq"] if newest else 0


def _uris(conn, ns, as_of=None):
    return {f["uri"] for f in list_frames(conn, limit=100_000, as_of=as_of) if f["uri"].startswith(ns)}


# --- Versions and rewind ---


def test_a_replaced_fact_is_found_in_the_earlier_view_only(db_conn, provider, ns):
    old = ingest_text(db_conn, f"{ns} lives in Lisbon", f"{ns}://ada", provider, llm=CityLLM())
    new = ingest_text(db_conn, f"{ns} lives in Porto", f"{ns}://ada", provider, llm=CityLLM())
    assert (new["commit_seq"], new["superseded"]) == (old["commit_seq"] + 1, 1)
    committed_at = get_history(db_conn, f"{ns}://ada")[0]["committed_at"]

    for as_of, city in ((None, "Porto"), (old["commit_seq"], "Lisbon"), (committed_at, "Lisbon")):
        for hits in (
            search_text(db_conn, ns, as_of=as_of),
            search_vector(db_conn, ns, provider, top_k=1, as_of=as_of),
            search_hybrid(db_conn, ns, provider, top_k=1, as_of=as_of),
        ):
            assert [hit["content"] for hit in hits] == [f"{ns} lives in {city}"]
        profile = get_entity_profile(db_conn, ns, as_of=as_of)
        assert [v["value"] for slot in profile["slots"] for v in slot["values"]] == [city]


def test_superseded_versions_do_not_crowd_out_current_frames(db_conn, provider, ns):
    ingest_text(db_conn, f"{ns} harbour and a good deal more text besides", f"{ns}://kept", provider)
    early = _head(db_conn)
    for n in range(40):
        ingest_text(db_conn, f"{ns} harbour {n}", f"{ns}://busy", provider)
    delete_frame(db_conn, get_history(db_conn, f"{ns}://busy")[-1]["frame_ids"][0])
    for search in (search_vector, search_hybrid):
        for as_of in (None, early):
            hits = search(db_conn, f"{ns} harbour", provider, top_k=1, as_of=as_of)
            assert [hit["uri"] for hit in hits] == [f"{ns}://kept"]


def test_a_shrinking_document_closes_its_surplus_chunks(db_conn, provider, ns):
    def put(text):
        return ingest_text(db_conn, text, f"{ns}://doc", provider, chunk_size=2, chunk_overlap=0)

    long = put(f"{ns} a b c d e")
    short = put(f"{ns} a")
    commit = get_timeline(db_conn, since=short["commit_seq"], until=short["commit_seq"])[0]
    assert [frame["op"] for frame in commit["frames"]] == ["put", "tombstone", "tombstone"]
    assert _uris(db_conn, ns) == {f"{ns}://doc"}
    assert len(_uris(db_conn, ns, long["commit_seq"])) == 3
    assert [v["frame_ids"] for v in get_history(db_conn, f"{ns}://doc")] == [long["frame_ids"], short["frame_ids"]]


def test_one_chunk_can_be_replaced_by_its_uri(db_conn, provider, ns):
    ingest_text(db_conn, f"{ns} a b c", f"{ns}://doc", provider, chunk_size=2, chunk_overlap=0)
    before = _head(db_conn)
    create_frame(db_conn, f"{ns}://doc/chunk/1", "b changed", provider)
    assert _uris(db_conn, ns) == {f"{ns}://doc/chunk/0", f"{ns}://doc/chunk/1"}
    assert [s["uri"] for s in diff(db_conn, before, _head(db_conn))["superseded"]] == [f"{ns}://doc"]

    whole = ingest_text(db_conn, f"{ns} now whole", f"{ns}://doc", provider)
    assert whole["superseded"] == 2
    assert _uris(db_conn, ns) == {f"{ns}://doc"}


def test_a_deleted_file_can_be_ingested_again(db_conn, provider, ns, tmp_path):
    path = tmp_path / f"{ns}.txt"
    path.write_text(f"{ns} notes", encoding="utf-8")
    first = ingest_file(db_conn, str(path), provider)
    assert ingest_file(db_conn, str(path), provider)["skipped"]
    delete_frame(db_conn, first["frame_ids"][0])
    again = ingest_file(db_conn, str(path), provider)
    assert not again["skipped"]
    assert again["doc_id"] != first["doc_id"]


def test_cards_follow_the_text_they_came_from(db_conn, provider, ns):
    one, two = f"{ns} lives in Lisbon", "nothing else"
    put = lambda *words: ingest_text(  # noqa: E731
        db_conn, " ".join(words), f"{ns}://doc", provider, llm=CityLLM(), chunk_size=4, chunk_overlap=0,
    )
    put(one, two)
    put(one, "something else")
    assert [card["value"] for card in list_memory_cards(db_conn, entity=ns)] == ["Lisbon"]
    put(two)
    assert list_memory_cards(db_conn, entity=ns) == []
    put(one, two)
    assert [card["value"] for card in list_memory_cards(db_conn, entity=ns)] == ["Lisbon"]


def test_a_card_cannot_rest_on_a_frame_that_is_gone(db_conn, provider, ns):
    frame_id = create_frame(db_conn, f"{ns}://a", f"{ns} lives in Lisbon", provider)
    delete_frame(db_conn, frame_id)
    seq = _head(db_conn)
    with pytest.raises(ValueError, match="not current"):
        create_memory_card(db_conn, ns, "city", "Lisbon", "Fact", source_frame_id=frame_id)
    with pytest.raises(ValueError, match="not current"):
        create_cards_from_llm(db_conn, CityLLM(), f"{ns} lives in Lisbon", frame_id)
    assert _head(db_conn) == seq


def test_as_of_accepts_numbers_times_and_nothing_else(db_conn, provider, ns):
    seq = ingest_text(db_conn, ns, f"{ns}://a", provider)["commit_seq"]
    at = datetime.fromisoformat(get_history(db_conn, f"{ns}://a")[0]["committed_at"])
    assert resolve_as_of(db_conn, None) is None
    assert resolve_as_of(db_conn, seq) == resolve_as_of(db_conn, str(seq)) == seq
    assert resolve_as_of(db_conn, at.isoformat()) == resolve_as_of(db_conn, f"{at.isoformat()}Z") == seq
    assert resolve_as_of(db_conn, (at - timedelta(microseconds=1)).isoformat()) == seq - 1
    assert resolve_as_of(db_conn, at.date().isoformat()) == _head(db_conn)
    assert resolve_as_of(db_conn, "1999-01-01") == resolve_as_of(db_conn, 0) == 0
    for bad in (-1, seq + 10**6, "", "yesterday", "-1", "1.5", 1.5, True, "9999-12-31T23:59:59-10:00"):
        with pytest.raises(ValueError, match=re.escape(str(bad))):
            resolve_as_of(db_conn, bad)


# --- Writers ---


def test_two_writers_get_distinct_commits_in_real_order(db_pool, db_conn, provider, ns):
    since, results = _head(db_conn), {}

    def write(name):
        with db_pool.acquire() as conn:
            results[name] = [
                ingest_text(conn, f"{ns} {name} {n}", f"{ns}://{name}/{n}", provider)["commit_seq"]
                for n in range(15)
            ]

    threads = [threading.Thread(target=write, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert results["a"] == sorted(results["a"]) and results["b"] == sorted(results["b"])
    assert sorted(results["a"] + results["b"]) == list(range(since + 1, since + 31))
    times = [c["committed_at"] for c in get_timeline(db_conn, since=since + 1, limit=100)]
    assert times == sorted(set(times))
    assert verify(db_conn)["ok"]


def test_a_failed_ingest_leaves_nothing_and_frees_the_lock(db_pool, db_conn, provider, ns, monkeypatch):
    class Broken(WordEmbedding):
        def embed(self, text):
            if "second" in text:
                raise RuntimeError("embedding failed")
            return super().embed(text)

    ingest_text(db_conn, f"{ns} stays", f"{ns}://doc", provider)
    seq, frames = _head(db_conn), count_frames(db_conn)
    with pytest.raises(RuntimeError, match="embedding failed"):
        ingest_text(db_conn, f"{ns} first {ns} second", f"{ns}://doc", Broken(), chunk_size=2, chunk_overlap=0)
    # This one fails in the database, after the head is locked and the payloads are stored.
    with pytest.raises(oracledb.DatabaseError):
        ingest_text(db_conn, f"{ns} other", f"{ns}://doc", provider, title="x" * 501)

    with db_pool.acquire() as other:
        other.call_timeout = 10_000
        assert (_head(other), count_frames(other)) == (seq, frames)
        cursor = other.cursor()
        cursor.execute(
            "SELECT COUNT(*) FROM payloads WHERE content_hash = :h",
            {"h": hashlib.sha256(f"{ns} other".encode()).hexdigest()},
        )
        assert cursor.fetchone()[0] == 0
        assert ingest_text(other, f"{ns} next", f"{ns}://doc", provider)["commit_seq"] == seq + 1
        other.call_timeout = 0
    assert verify(db_conn)["ok"]


# --- Integrity ---


def _populate(conn, provider):
    ingest_text(conn, "ada lives in Lisbon", "t://ada", provider, llm=CityLLM())
    ingest_text(conn, "ada lives in Porto", "t://ada", provider, llm=CityLLM())
    delete_frame(conn, create_frame(conn, "t://gone", "soon gone", provider, tags={"team": "red"}))
    create_memory_card(conn, "bob", "city", "Seville", "Fact", confidence=0.876)


def test_the_database_refuses_to_change_history(own_schema, provider):
    conn = own_schema()
    init_schema(conn, own_schema.settings)
    _populate(conn, provider)
    cursor = conn.cursor()
    for statement in (
        "UPDATE frames SET title = 'x'", "DELETE FROM frames", "TRUNCATE TABLE frames",
        "UPDATE commits SET kind = 'x'", "DELETE FROM commits",
        "UPDATE payloads SET content = 'x'", "DELETE FROM payloads",
        "UPDATE payloads SET content = NULL",
        "UPDATE memory_cards SET card_value = 'x'", "UPDATE memory_cards SET entity = 'x', card_value = NULL",
        "DELETE FROM memory_cards",
    ):
        with pytest.raises(oracledb.DatabaseError, match="ORA-05715|ORA-20100"):
            cursor.execute(statement)
    assert verify(conn)["ok"]


def test_verify_finds_tampering(own_schema, provider, monkeypatch):
    """Commits and frames are ordinary tables here: Oracle does not let even the owner forge real ones."""
    create = schema.run_ddl
    monkeypatch.setattr(schema, "run_ddl", lambda cursor, statement: create(
        cursor, statement.replace("IMMUTABLE TABLE", "TABLE").replace(f"{schema._APPEND_ONLY} VERSION v2", ""),
    ))
    conn = own_schema()
    init_schema(conn, own_schema.settings)
    _populate(conn, provider)
    cursor = conn.cursor()
    for table in ("payloads", "memory_cards"):
        cursor.execute(f"ALTER TABLE {table} DISABLE ALL TRIGGERS")
    # The disabled triggers above also changed how the driver sees the tables, which must not matter.
    assert verify(conn)["ok"]
    seq = _head(conn)

    for statement, where in (
        ("UPDATE payloads SET content = 'ada lives in Paris' WHERE payload_id = 1", {"frame_id": 1}),
        ("UPDATE payloads SET content = NULL WHERE payload_id = 1", {"frame_id": 1}),
        (f"UPDATE payloads SET content = NULL, purge_seq = {seq} WHERE payload_id = 1", {"payload_id": 1}),
        ("UPDATE frames SET uri = 't://eve' WHERE frame_id = 2", {"commit_seq": 2, "frame_id": 2}),
        ("UPDATE frames SET supersedes = NULL WHERE frame_id = 2", {"commit_seq": 2, "frame_id": 2}),
        ("UPDATE memory_cards SET card_value = 'Paris' WHERE card_id = 2", {"commit_seq": 2, "card_id": 2}),
        ("UPDATE memory_cards SET card_value = NULL WHERE card_id = 2", {"commit_seq": 2, "card_id": 2}),
        ("UPDATE commits SET committed_at = committed_at - 1 WHERE commit_seq = 3", {"commit_seq": 3}),
        ("UPDATE commits SET checksum = prev_checksum WHERE commit_seq = 3", {"commit_seq": 3}),
        (f"DELETE FROM memory_cards WHERE commit_seq = {seq}", {"commit_seq": seq}),
    ):
        cursor.execute(statement)
        assert cursor.rowcount == 1, statement
        result = verify(conn)
        conn.rollback()
        assert not result["ok"], statement
        assert where.items() <= result["first_error"].items(), (statement, result["first_error"])
    assert verify(conn)["ok"]


def test_purge_erases_text_vector_card_values_and_index_words(own_schema, provider):
    conn = own_schema()
    init_schema(conn, own_schema.settings)
    text = "mallory lives in xanadu"
    first = ingest_text(conn, text, "t://a", provider, llm=CityLLM())
    second = ingest_text(conn, text, "t://b", provider)
    ingest_text(conn, "someone else", "t://c", provider)
    before = get_frame(conn, first["frame_ids"][0])

    assert purge_frame(conn, first["frame_ids"][0])
    assert not purge_frame(conn, first["frame_ids"][0])

    after = get_frame(conn, first["frame_ids"][0])
    assert (after["status"], after["content"]) == ("purged", None)
    assert {k: after[k] for k in ("uri", "checksum", "content_hash")} == {
        k: before[k] for k in ("uri", "checksum", "content_hash")
    }
    assert get_frame(conn, second["frame_ids"][0])["status"] == "purged"
    assert _uris(conn, "t://") == {"t://c"}
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM payloads WHERE content IS NULL AND embedding IS NULL")
    assert cursor.fetchone()[0] == 1
    cursor.execute("SELECT COUNT(*) FROM dr$payloads_content_idx$i WHERE token_text = 'XANADU'")
    assert cursor.fetchone()[0] == 0
    assert [c["value"] for c in list_memory_cards(conn, entity="mallory", as_of=first["commit_seq"])] == [None]
    assert search_text(conn, "xanadu", as_of=first["commit_seq"]) == []
    result = verify(conn)
    assert (result["ok"], result["purged"]) == (True, 1)

    again = ingest_text(conn, text, "t://a", provider)
    assert get_frame(conn, again["frame_ids"][0])["content"] == text
    assert get_frame(conn, first["frame_ids"][0])["status"] == "purged"
    assert verify(conn)["ok"]


# --- Migration ---

V1_FRAMES = [
    ("file://notes.txt/chunk/0", "alpha notes", 1, datetime(2026, 1, 2, 3, 4, 5, 600000)),
    ("file://notes.txt/chunk/1", "beta notes", 1, datetime(2026, 1, 2, 3, 4, 5, 700000)),
    ("v1://later", "a later fact", None, datetime(2026, 3, 1)),
    ("v1://earlier", "an earlier fact", None, datetime(2026, 2, 1)),
    ("v1://deleted", "removed before the move", None, datetime(2026, 3, 2)),
]


def _build_v1(conn, provider):
    from oramemvid import db

    cursor = conn.cursor()
    cursor.execute(
        "CREATE TABLE schema_version (version NUMBER PRIMARY KEY, applied_at TIMESTAMP DEFAULT SYSTIMESTAMP)"
    )
    cursor.execute("INSERT INTO schema_version (version) VALUES (1)")
    db._apply_v1(cursor, "USERS")
    cursor.execute(
        "INSERT INTO documents (filename, doc_type, file_hash, total_frames) VALUES ('notes.txt', 'txt', 'h', 2)"
    )
    for uri, content, doc_id, created_at in V1_FRAMES:
        cursor.setinputsizes(created_at=oracledb.DB_TYPE_TIMESTAMP)
        cursor.execute(
            "INSERT INTO frames (uri, content, content_hash, doc_id, tags, embedding, created_at) "
            "VALUES (:uri, :content, :hash, :doc_id, :tags, :embedding, :created_at)",
            {
                "uri": uri, "content": content, "hash": hashlib.sha256(content.encode()).hexdigest(),
                "doc_id": doc_id, "tags": '{"team": "red", "n": 1.50}',
                "embedding": array.array("f", provider.embed(content)), "created_at": created_at,
            },
        )
    cursor.execute("DELETE FROM frames WHERE uri = 'v1://deleted'")
    cursor.execute(
        "INSERT INTO memory_cards (entity, slot, card_value, kind, source_frame_id, confidence, created_at) "
        "VALUES ('ada', 'city', 'Lisbon', 'Fact', 1, 0.9, TIMESTAMP '2026-01-02 03:04:05.650')"
    )
    conn.commit()


def _check_migrated(conn, provider):
    frames = list_frames(conn)
    assert [(f["frame_id"], f["uri"], f["created_at"]) for f in frames] == [
        (n, uri, created_at.isoformat()) for n, (uri, _, _, created_at) in enumerate(V1_FRAMES[:4], start=1)
    ]
    frame = get_frame(conn, 1)
    assert (frame["content"], frame["doc_id"], frame["tags"]) == ("alpha notes", 1, {"team": "red", "n": 1.5})
    commits = get_timeline(conn)
    assert [[f["frame_id"] for f in c["frames"]] for c in commits] == [[1, 2], [4], [3]]
    assert [card["preview"] for card in commits[0]["cards"]] == ["Lisbon"]
    assert _uris(conn, "v1://", "2026-02-15") == {"v1://earlier"}
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM user_tables WHERE table_name LIKE '%\\_V1' ESCAPE '\\'")
    assert cursor.fetchone()[0] == 0
    assert verify(conn)["ok"]
    new = ingest_text(conn, "notes as one chunk", "file://notes.txt", provider)
    assert new["superseded"] == 2
    assert new["frame_ids"][0] > 5, "the id of a deleted version 1 frame is not used again"
    assert verify(conn)["ok"]


def test_v1_moves_to_the_timeline_with_its_dates(own_schema, provider):
    conn = own_schema()
    _build_v1(conn, provider)
    init_schema(conn, own_schema.settings)
    init_schema(conn, own_schema.settings)
    _check_migrated(conn, provider)


@pytest.mark.parametrize("step", ["_copy_v1", "_verify_copy", "_create_guards"])
def test_a_failed_migration_gives_version_1_back(own_schema, provider, monkeypatch, step):
    conn = own_schema()
    _build_v1(conn, provider)

    def fail(*_args):
        raise schema.MigrationError("stopped")

    with monkeypatch.context() as patch:
        patch.setattr(schema, step, fail)
        with pytest.raises(schema.MigrationError):
            init_schema(conn, own_schema.settings)
    cursor = conn.cursor()
    cursor.execute("SELECT DBMS_LOB.SUBSTR(content, 100) FROM frames ORDER BY frame_id")
    assert [row[0] for row in cursor.fetchall()] == [content for _, content, *_ in V1_FRAMES[:4]]
    cursor.execute("SELECT MAX(version) FROM schema_version")
    assert cursor.fetchone()[0] == 1

    init_schema(conn, own_schema.settings)
    _check_migrated(conn, provider)


def test_a_migration_cut_off_by_a_crash_starts_over(own_schema, provider, monkeypatch):
    conn = own_schema()
    _build_v1(conn, provider)

    def die(*_args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(schema, "_verify_copy", die)
        with pytest.raises(KeyboardInterrupt):
            init_schema(conn, own_schema.settings)
    conn.close()

    conn = own_schema()
    init_schema(conn, own_schema.settings)
    _check_migrated(conn, provider)


def test_a_copy_that_differs_from_v1_is_rejected(own_schema, provider, monkeypatch):
    conn = own_schema()
    _build_v1(conn, provider)
    copy = schema._copy_v1

    def lossy_copy(conn):
        copy(conn)
        conn.cursor().execute("UPDATE payloads SET content = 'garbled' WHERE payload_id = 1")

    monkeypatch.setattr(schema, "_copy_v1", lossy_copy)
    with pytest.raises(schema.MigrationError, match="1 frames did not survive"):
        init_schema(conn, own_schema.settings)
