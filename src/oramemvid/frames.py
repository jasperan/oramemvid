import json

import oracledb

from oramemvid.embeddings import EmbeddingProvider
from oramemvid.ledger import (
    Point,
    frame_visible,
    lock_head,
    open_cursor,
    resolve_point,
    transaction,
    write_commit,
)
from oramemvid.versions import Chunk, current_frames, put_version, tombstones


def create_frame(
    conn: oracledb.Connection,
    uri: str,
    content: str,
    provider: EmbeddingProvider,
    title: str | None = None,
    doc_id: int | None = None,
    tags: dict | None = None,
    commit: bool = True,
) -> int:
    """Store content at a URI as one frame, in one commit, replacing what is current there.

    Returns the current frame, unchanged, when it already holds this content.
    """
    chunk = Chunk(uri=uri, title=title, content=content, tags=tags)
    with transaction(conn, commit):
        written = put_version(conn, uri, [chunk], provider, doc_id=doc_id)
    return written.frame_ids[0]


_HEADER_SQL = """
    f.frame_id, f.uri, f.title, f.content_hash, f.doc_id, f.created_at, f.commit_seq, f.op,
    f.supersedes, f.checksum, p.purge_seq
"""


def _header(row, superseded_by: int | None = None, closing_op: str | None = None) -> dict:
    (frame_id, uri, title, content_hash, doc_id, created_at, commit_seq, op, supersedes, checksum,
     purge_seq) = row
    if purge_seq is not None:
        status = "purged"
    elif "tombstone" in (op, closing_op):
        status = "tombstoned"
    else:
        status = "superseded" if superseded_by is not None else "current"
    return {
        "frame_id": frame_id, "uri": uri, "title": title,
        "content_hash": content_hash, "encoding": "raw", "doc_id": doc_id,
        "created_at": created_at.isoformat() if created_at else None,
        "commit_seq": commit_seq, "op": op, "supersedes": supersedes,
        "superseded_by": superseded_by, "checksum": checksum, "status": status,
    }


def get_frame(conn: oracledb.Connection, frame_id: int) -> dict | None:
    """Return any frame ever written, with its status now. Purged frames have no content."""
    cursor = open_cursor(conn)
    cursor.execute(
        f"""
        SELECT {_HEADER_SQL}, nx.frame_id, nx.op, f.tags, p.content
        FROM frames f
        LEFT JOIN frames nx ON nx.supersedes = f.frame_id
        LEFT JOIN payloads p ON p.payload_id = f.payload_id
        WHERE f.frame_id = :id
        """,
        {"id": frame_id},
    )
    row = cursor.fetchone()
    if row is None:
        return None
    *header, superseded_by, closing_op, tags, content = row
    return {**_header(header, superseded_by, closing_op), "content": content, "tags": json.loads(tags) if tags else None}


def list_frames(
    conn: oracledb.Connection,
    limit: int = 20,
    offset: int = 0,
    doc_id: int | None = None,
    as_of: int | str | None = None,
) -> list[dict]:
    """List the frames that are current, now or at ``as_of``, without their text."""
    point = resolve_point(conn, as_of)
    binds = {**point.binds, "off": offset, "lim": limit}
    condition = frame_visible("f", point)
    if doc_id is not None:
        condition += " AND f.doc_id = :doc_id"
        binds["doc_id"] = doc_id
    cursor = open_cursor(conn)
    cursor.execute(
        f"""
        SELECT {_HEADER_SQL}
        FROM frames f
        LEFT JOIN payloads p ON p.payload_id = f.payload_id
        WHERE {condition}
        ORDER BY f.frame_id
        OFFSET :off ROWS FETCH NEXT :lim ROWS ONLY
        """,
        binds,
    )
    return [_header(row) for row in cursor.fetchall()]


def count_frames(conn: oracledb.Connection, as_of: int | str | None = None) -> int:
    point = resolve_point(conn, as_of)
    cursor = open_cursor(conn)
    cursor.execute(f"SELECT COUNT(*) FROM frames f WHERE {frame_visible('f', point)}", point.binds)
    return int(cursor.fetchone()[0])


def refresh_document_totals(cursor: oracledb.Cursor, frames: list[dict]) -> None:
    """Count again the frames of every document that lost one."""
    for doc_id in {frame["doc_id"] for frame in frames if frame["doc_id"] is not None}:
        cursor.execute(
            f"""
            UPDATE documents SET total_frames =
                (SELECT COUNT(*) FROM frames f WHERE f.doc_id = :doc_id AND {frame_visible('f', Point())})
            WHERE doc_id = :doc_id
            """,
            {"doc_id": doc_id},
        )


def delete_frame(conn: oracledb.Connection, frame_id: int) -> bool:
    """Take a current frame, and the memory cards extracted from it, out of current memory.

    This adds a tombstone; earlier views keep the frame. Returns False when it is not current.
    """
    cursor = open_cursor(conn)
    with transaction(conn):
        head = lock_head(cursor)
        closed = current_frames(cursor, "f.frame_id = :id", id=frame_id)
        if closed:
            write_commit(cursor, head, "delete", tombstones(cursor, head, closed))
            refresh_document_totals(cursor, closed)
    return bool(closed)
