"""Schema version 2: the append-only timeline, and the move from version 1."""

import logging
import re
from datetime import datetime, timedelta

import oracledb

from oramemvid.ledger import (
    GENESIS_CHECKSUM,
    Head,
    open_cursor,
    seal_commit,
    sha256_text,
    store_commits,
)

logger = logging.getLogger(__name__)

_APPEND_ONLY = "NO DROP UNTIL 0 DAYS IDLE NO DELETE LOCKED"
_CHUNK_SUFFIX_RE = re.compile(r"^(.+)/chunk/(\d{1,9})$", re.DOTALL)
_CARD_HEADER = (
    "card_id", "commit_seq", "entity", "slot", "kind", "value_hash", "source_frame_id",
    "confidence", "expires_at", "supersedes", "op", "created_at", "checksum",
)


class MigrationError(RuntimeError):
    """Raised when copied data does not match version 1. Version 1 is left in place."""


def run_ddl(cursor: oracledb.Cursor, statement: str) -> None:
    """Run DDL in its own transaction, so that locks held by the caller survive it."""
    cursor.execute(
        f"DECLARE PRAGMA AUTONOMOUS_TRANSACTION; BEGIN EXECUTE IMMEDIATE q'~{statement}~'; END;"
    )


def table_exists(cursor: oracledb.Cursor, table_name: str) -> bool:
    cursor.execute(
        "SELECT COUNT(*) FROM user_tables WHERE table_name = :name", {"name": table_name.upper()},
    )
    return cursor.fetchone()[0] > 0


def _create_payloads(cursor: oracledb.Cursor, ts: str, dims: int, compress: bool) -> None:
    ddl = f"""
        CREATE TABLE payloads (
            payload_id    NUMBER PRIMARY KEY,
            content_hash  VARCHAR2(64) NOT NULL,
            content       CLOB,
            embedding     VECTOR({dims}, FLOAT32),
            embedding_parts NUMBER DEFAULT 1 NOT NULL,
            purge_seq     NUMBER REFERENCES commits(commit_seq),
            live_hash     VARCHAR2(64) GENERATED ALWAYS AS
                (CASE WHEN purge_seq IS NULL THEN content_hash END) VIRTUAL,
            CONSTRAINT payloads_live_hash_uk UNIQUE (live_hash)
        ) TABLESPACE {ts} LOB (content) STORE AS SECUREFILE"""
    if compress:
        try:
            run_ddl(cursor, f"{ddl} (COMPRESS MEDIUM)")
            return
        except oracledb.DatabaseError as exc:
            logger.warning("Payload compression is unavailable, storing text as it is: %s", exc)
    run_ddl(cursor, ddl)


def _create_tables(cursor: oracledb.Cursor, ts: str, dims: int, compress: bool) -> None:
    run_ddl(cursor, f"""
        CREATE IMMUTABLE TABLE commits (
            commit_seq     NUMBER PRIMARY KEY,
            committed_at   TIMESTAMP NOT NULL UNIQUE,
            kind           VARCHAR2(20) NOT NULL,
            frame_count    NUMBER NOT NULL,
            card_count     NUMBER NOT NULL,
            subject        VARCHAR2(64),
            prev_checksum  VARCHAR2(64) NOT NULL,
            checksum       VARCHAR2(64) NOT NULL
        ) {_APPEND_ONLY} VERSION v2 TABLESPACE {ts}
    """)
    run_ddl(cursor, f"""
        CREATE TABLE timeline_head (
            id            NUMBER DEFAULT 1 PRIMARY KEY CHECK (id = 1),
            commit_seq    NUMBER NOT NULL,
            checksum      VARCHAR2(64) NOT NULL,
            committed_at  TIMESTAMP
        ) TABLESPACE {ts}
    """)
    _create_payloads(cursor, ts, dims, compress)
    run_ddl(cursor, f"""
        CREATE IMMUTABLE TABLE frames (
            frame_id      NUMBER PRIMARY KEY,
            commit_seq    NUMBER NOT NULL REFERENCES commits(commit_seq),
            uri           VARCHAR2(1000) NOT NULL,
            title         VARCHAR2(500),
            tags          CLOB,
            source_uri    VARCHAR2(1000) NOT NULL,
            chunk_index   NUMBER NOT NULL,
            doc_id        NUMBER REFERENCES documents(doc_id),
            payload_id    NUMBER REFERENCES payloads(payload_id),
            content_hash  VARCHAR2(64),
            supersedes    NUMBER UNIQUE REFERENCES frames(frame_id),
            op            VARCHAR2(10) NOT NULL CHECK (op IN ('put', 'tombstone')),
            created_at    TIMESTAMP,
            checksum      VARCHAR2(64) NOT NULL,
            CHECK ((op = 'put' AND payload_id IS NOT NULL AND content_hash IS NOT NULL)
                OR (op = 'tombstone' AND payload_id IS NULL AND supersedes IS NOT NULL))
        ) {_APPEND_ONLY} VERSION v2 TABLESPACE {ts}
    """)
    run_ddl(cursor, f"""
        CREATE TABLE memory_cards (
            card_id          NUMBER PRIMARY KEY,
            commit_seq       NUMBER NOT NULL REFERENCES commits(commit_seq),
            entity           VARCHAR2(500) NOT NULL,
            slot             VARCHAR2(500) NOT NULL,
            card_value       CLOB,
            value_hash       VARCHAR2(64),
            kind             VARCHAR2(50) NOT NULL CHECK (
                kind IN ('Fact','Preference','Event','Profile','Relationship','Goal')
            ),
            source_frame_id  NUMBER REFERENCES frames(frame_id),
            confidence       NUMBER(3,2),
            expires_at       TIMESTAMP,
            supersedes       NUMBER UNIQUE REFERENCES memory_cards(card_id),
            op               VARCHAR2(10) NOT NULL CHECK (op IN ('put', 'tombstone')),
            created_at       TIMESTAMP,
            checksum         VARCHAR2(64) NOT NULL
        ) TABLESPACE {ts}
    """)
    for name, columns in {
        "frames_commit_ix": "frames(commit_seq)",
        "frames_source_uri_ix": "frames(source_uri)",
        "frames_uri_ix": "frames(uri)",
        "frames_payload_ix": "frames(payload_id)",
        "frames_doc_ix": "frames(doc_id)",
        "memory_cards_commit_ix": "memory_cards(commit_seq)",
        "memory_cards_entity_ix": "memory_cards(entity)",
        "memory_cards_source_ix": "memory_cards(source_frame_id)",
    }.items():
        run_ddl(cursor, f"CREATE INDEX {name} ON {columns} TABLESPACE {ts}")


def _create_guards(cursor: oracledb.Cursor) -> None:
    """Payloads and cards cannot be immutable tables: one has a vector, and both can be purged.

    The triggers let an erasure through and nothing else.
    """
    run_ddl(cursor, """
        CREATE OR REPLACE TRIGGER payloads_append_only
        BEFORE UPDATE OR DELETE ON payloads FOR EACH ROW
        BEGIN
            IF DELETING OR UPDATING('PAYLOAD_ID') OR UPDATING('CONTENT_HASH')
               OR UPDATING('EMBEDDING_PARTS') OR :OLD.purge_seq IS NOT NULL OR :NEW.purge_seq IS NULL
               OR :NEW.content IS NOT NULL OR :NEW.embedding IS NOT NULL THEN
                RAISE_APPLICATION_ERROR(-20100, 'payloads are append-only: use purge_frame to erase one');
            END IF;
        END;
    """)
    header = " OR ".join(f"UPDATING('{name.upper()}')" for name in _CARD_HEADER)
    run_ddl(cursor, f"""
        CREATE OR REPLACE TRIGGER memory_cards_append_only
        BEFORE UPDATE OR DELETE ON memory_cards FOR EACH ROW
        BEGIN
            IF DELETING OR {header}
               OR :OLD.card_value IS NULL OR :NEW.card_value IS NOT NULL THEN
                RAISE_APPLICATION_ERROR(-20100, 'memory cards are append-only');
            END IF;
        END;
    """)


def split_chunk_uri(uri: str) -> tuple[str, int]:
    """``doc/chunk/3`` is chunk 3 of ``doc``; any other URI is a document of one chunk."""
    match = _CHUNK_SUFFIX_RE.match(uri)
    return (match[1], int(match[2])) if match else (uri, 0)


def _read_v1_frames(cursor: oracledb.Cursor) -> list[dict]:
    cursor.execute("""
        SELECT frame_id, uri, title, JSON_SERIALIZE(tags RETURNING CLOB), doc_id, content_hash, created_at
        FROM frames_v1 ORDER BY frame_id
    """)
    frames = []
    for frame_id, uri, title, tags, doc_id, content_hash, created_at in cursor:
        source_uri, chunk_index = split_chunk_uri(uri)
        frames.append({
            "frame_id": int(frame_id), "uri": uri, "title": title, "tags": tags,
            "source_uri": source_uri, "chunk_index": chunk_index,
            "doc_id": int(doc_id) if doc_id is not None else None,
            "payload_id": int(frame_id), "content_hash": content_hash, "supersedes": None,
            "op": "put", "created_at": created_at,
        })
    return frames


def _read_v1_cards(cursor: oracledb.Cursor) -> list[dict]:
    cursor.execute("""
        SELECT card_id, entity, slot, card_value, kind, source_frame_id, confidence, expires_at, created_at
        FROM memory_cards_v1 ORDER BY card_id
    """)
    return [
        {
            "card_id": int(card_id), "entity": entity, "slot": slot, "card_value": value,
            "value_hash": sha256_text(value), "kind": kind,
            "source_frame_id": int(source) if source is not None else None,
            "confidence": confidence, "expires_at": expires_at, "supersedes": None, "op": "put",
            "created_at": created_at,
        }
        for card_id, entity, slot, value, kind, source, confidence, expires_at, created_at in cursor
    ]


def _v1_writes(frames: list[dict], cards: list[dict]) -> list[tuple[list[dict], list[dict]]]:
    """Group version 1 rows into the writes that made them, oldest first.

    The chunks of one file, or of one text ingested in one go, belong together. A card belongs to
    its frame's write when it is no younger than the last chunk; otherwise it was a write of its own.
    """
    writes: list[tuple[list[dict], list[dict]]] = []
    by_document: dict[int, list[dict]] = {}
    previous = None
    for frame in frames:
        chunks = by_document.get(frame["doc_id"]) if frame["doc_id"] is not None else None
        if chunks is None and (
            previous and frame["doc_id"] is None and previous[-1]["doc_id"] is None
            and frame["source_uri"] == previous[-1]["source_uri"]
            and frame["chunk_index"] > previous[-1]["chunk_index"]
        ):
            chunks = previous
        if chunks is None:
            chunks = []
            writes.append((chunks, []))
            if frame["doc_id"] is not None:
                by_document[frame["doc_id"]] = chunks
        chunks.append(frame)
        previous = chunks

    def written_at(write):
        return max((row["created_at"] for row in (*write[0], *write[1]) if row["created_at"]), default=None)

    home = {frame["frame_id"]: write for write in writes for frame in write[0]}
    ends = {id(write): written_at(write) for write in writes}
    for card in cards:
        write = home.get(card["source_frame_id"])
        if write and card["created_at"] and ends[id(write)] and card["created_at"] <= ends[id(write)]:
            write[1].append(card)
        else:
            writes.append(([], [card]))

    undated = [write for write in writes if written_at(write) is None]
    dated = [write for write in writes if written_at(write) is not None]
    return undated + sorted(dated, key=written_at)


def _copy_v1(conn: oracledb.Connection) -> None:
    cursor = open_cursor(conn)
    cursor.execute("""
        INSERT INTO payloads (payload_id, content_hash, content, embedding)
        SELECT frame_id, content_hash, content, embedding FROM frames_v1
    """)
    frames, cards = _read_v1_frames(cursor), _read_v1_cards(cursor)
    cursor.execute(
        "INSERT INTO timeline_head (commit_seq, checksum) VALUES (0, :checksum)",
        {"checksum": GENESIS_CHECKSUM},
    )
    head = Head(0, GENESIS_CHECKSUM, None)
    commits = []
    last_at = datetime(1970, 1, 1)
    for write_frames, write_cards in _v1_writes(frames, cards):
        dates = [row["created_at"] for row in (*write_frames, *write_cards) if row["created_at"]]
        last_at = max(max(dates, default=last_at), last_at + timedelta(microseconds=1))
        commit = seal_commit(head, "migrate", write_frames, write_cards, at=last_at)
        commits.append(commit)
        head = Head(commit["commit_seq"], commit["checksum"], None)
    if commits:
        store_commits(cursor, commits, frames, cards)


def _verify_copy(cursor: oracledb.Cursor) -> None:
    checks = {
        "frames": """
            SELECT COUNT(*) FROM frames_v1 o
            LEFT JOIN frames f ON f.frame_id = o.frame_id
            LEFT JOIN payloads p ON p.payload_id = f.payload_id
            WHERE p.payload_id IS NULL OR f.uri <> o.uri OR p.content_hash <> o.content_hash
               OR DBMS_LOB.COMPARE(p.content, o.content) <> 0
               OR DECODE(f.title, o.title, 0, 1) = 1 OR DECODE(f.doc_id, o.doc_id, 0, 1) = 1
               OR DECODE(f.created_at, o.created_at, 0, 1) = 1
               OR NVL2(f.tags, 1, 0) <> NVL2(JSON_SERIALIZE(o.tags RETURNING CLOB), 1, 0)
               OR NVL2(p.embedding, 1, 0) <> NVL2(o.embedding, 1, 0)
               OR VECTOR_DISTANCE(p.embedding, o.embedding, EUCLIDEAN) <> 0
        """,
        "memory cards": """
            SELECT COUNT(*) FROM memory_cards_v1 o
            LEFT JOIN memory_cards c ON c.card_id = o.card_id
            WHERE c.card_id IS NULL OR c.entity <> o.entity OR c.slot <> o.slot OR c.kind <> o.kind
               OR DBMS_LOB.COMPARE(c.card_value, o.card_value) <> 0
               OR DECODE(c.source_frame_id, o.source_frame_id, 0, 1) = 1
               OR DECODE(c.confidence, o.confidence, 0, 1) = 1
               OR DECODE(c.created_at, o.created_at, 0, 1) = 1
               OR DECODE(c.expires_at, o.expires_at, 0, 1) = 1
        """,
    }
    for what, query in checks.items():
        cursor.execute(query)
        wrong = cursor.fetchone()[0]
        if wrong:
            raise MigrationError(f"{wrong} {what} did not survive the copy to schema version 2")


def _drop_v2_tables(cursor: oracledb.Cursor) -> None:
    for table in ("memory_cards", "frames", "payloads", "timeline_head", "commits"):
        if table in ("memory_cards", "frames") and not table_exists(cursor, f"{table}_v1"):
            continue
        if table_exists(cursor, table):
            run_ddl(cursor, f"DROP TABLE {table} CASCADE CONSTRAINTS PURGE")
    for sequence in ("frames_seq", "payloads_seq", "memory_cards_seq"):
        cursor.execute(
            "SELECT COUNT(*) FROM user_sequences WHERE sequence_name = :name", {"name": sequence.upper()},
        )
        if cursor.fetchone()[0]:
            run_ddl(cursor, f"DROP SEQUENCE {sequence}")


def _next_v1_id(cursor: oracledb.Cursor, table: str) -> int:
    """An id never handed out before, also when the newest rows were deleted."""
    cursor.execute(
        "SELECT s.last_number FROM user_tab_identity_cols i "
        "JOIN user_sequences s ON s.sequence_name = i.sequence_name WHERE i.table_name = :name",
        {"name": table},
    )
    return int(cursor.fetchone()[0])


def migrate_to_v2(conn: oracledb.Connection, ts: str, dims: int, compress: bool) -> None:
    """Copy version 1 into the timeline. The caller holds the schema lock and commits.

    Nothing is visible to others before that commit: the copy is one transaction and the version 1
    tables are only renamed. If anything fails they get their names back; if the process dies, the
    next start finds them and begins again. ``drop_v1`` removes them afterwards.
    """
    cursor = open_cursor(conn)
    cursor.execute("ALTER SESSION SET ddl_lock_timeout = 30")
    cursor.execute("SAVEPOINT before_v2")
    try:
        _drop_v2_tables(cursor)
        for table in ("frames", "memory_cards"):
            if not table_exists(cursor, f"{table}_v1"):
                run_ddl(cursor, f"ALTER TABLE {table} RENAME TO {table}_v1")
        _create_tables(cursor, ts, dims, compress)
        for table, sequences in (
            ("FRAMES_V1", ("frames_seq", "payloads_seq")), ("MEMORY_CARDS_V1", ("memory_cards_seq",)),
        ):
            next_id = _next_v1_id(cursor, table)
            for sequence in sequences:
                run_ddl(cursor, f"CREATE SEQUENCE {sequence} START WITH {next_id}")
        _copy_v1(conn)
        _verify_copy(cursor)
        _create_guards(cursor)
    except Exception:
        cursor.execute("ROLLBACK TO before_v2")
        _drop_v2_tables(cursor)
        for table in ("frames", "memory_cards"):
            if table_exists(cursor, f"{table}_v1"):
                run_ddl(cursor, f"ALTER TABLE {table}_v1 RENAME TO {table}")
        raise


def v1_leftovers(cursor: oracledb.Cursor) -> bool:
    return table_exists(cursor, "frames_v1") or table_exists(cursor, "memory_cards_v1")


def drop_v1(cursor: oracledb.Cursor) -> None:
    """Remove the version 1 tables once version 2 is committed.

    They cannot stay: a purge would leave the text behind in them. The unique file hash goes too,
    because a file may return to an earlier content.
    """
    cursor.execute(
        "SELECT COUNT(*) FROM user_constraints WHERE constraint_name = 'DOCUMENTS_HASH_UK'"
    )
    if cursor.fetchone()[0]:
        run_ddl(cursor, "ALTER TABLE documents DROP CONSTRAINT documents_hash_uk")
    for table in ("memory_cards_v1", "frames_v1"):
        if table_exists(cursor, table):
            run_ddl(cursor, f"DROP TABLE {table} CASCADE CONSTRAINTS PURGE")
