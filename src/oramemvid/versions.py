"""Writing one version of the text at a URI: payloads first, then frames, in one commit."""

import array
import json
from dataclasses import dataclass, field

import oracledb

from oramemvid.embeddings import (
    EmbeddingProvider,
    TextTooLongError,
    embed_any_length,
    embed_text,
    split_in_two,
)
from oramemvid.ledger import (
    Head,
    Point,
    frame_visible,
    insert_rows,
    lock_head,
    next_ids,
    open_cursor,
    sha256_text,
    write_commit,
)
from oramemvid.llm import LLMProvider
from oramemvid.memory_cards import cards_from_llm, number_cards
from oramemvid.schema import split_chunk_uri

_LOOKUP_BATCH = 300
AT_URI = "(f.source_uri = :uri OR f.uri = :uri)"


@dataclass(frozen=True)
class Chunk:
    uri: str
    title: str | None
    content: str
    tags: dict | None = None


@dataclass
class Prepared:
    """Slow work done before the head is locked, by content hash.

    An embedding comes with the number of parts it is the mean of.
    """

    embeddings: dict[str, tuple[array.array, int]] = field(default_factory=dict)
    cards: dict[str, list[dict]] = field(default_factory=dict)


@dataclass(frozen=True)
class Written:
    commit_seq: int
    frame_ids: list[int]
    doc_id: int | None
    superseded: int
    changed: bool


def _find_payloads(
    cursor: oracledb.Cursor, hashes: list[str], *, in_one_part: bool = False,
) -> dict[str, int]:
    """Map each content hash that is stored, and not purged, to its payload_id.

    With ``in_one_part``, only texts the embedding model took as a whole.
    """
    found: dict[str, int] = {}
    unique = list(dict.fromkeys(hashes))
    for start in range(0, len(unique), _LOOKUP_BATCH):
        cursor.execute(
            f"""
            SELECT /*+ LEADING(j) USE_NL(p) */ p.live_hash, p.payload_id
            FROM JSON_TABLE(:hashes, '$[*]' COLUMNS (h VARCHAR2(64) PATH '$')) j
            JOIN payloads p ON p.live_hash = j.h
            {'WHERE p.embedding_parts = 1' if in_one_part else ''}
            """,
            {"hashes": json.dumps(unique[start:start + _LOOKUP_BATCH])},
        )
        while (row := cursor.fetchone()) is not None:
            found[row[0]] = int(row[1])
    return found


def _prepare(
    conn: oracledb.Connection, contents: dict[str, str], provider: EmbeddingProvider,
) -> Prepared:
    """Embed the contents that are not stored yet, each as one text."""
    known = _find_payloads(open_cursor(conn), list(contents))
    return Prepared(embeddings={
        content_hash: embed_any_length(conn, provider, content)
        for content_hash, content in contents.items() if content_hash not in known
    })


def fit_to_model(
    conn: oracledb.Connection, texts: list[str], provider: EmbeddingProvider,
    llm: LLMProvider | None = None, overlap: int = 0,
) -> tuple[list[str], Prepared]:
    """Cut each text in two until the embedding model takes every piece, and embed the new ones.

    The model itself is asked, so no tokenizer is needed and the same texts always give the same
    pieces. A piece that is stored was taken before and is not embedded again.
    """
    prepared = Prepared()
    pieces, unseen = texts, set(texts)
    while unseen:
        hashes = {sha256_text(text): text for text in pieces if text in unseen}
        known = _find_payloads(open_cursor(conn), list(hashes), in_one_part=True)
        halves: dict[str, list[str]] = {}
        for content_hash, text in hashes.items():
            if content_hash in known or content_hash in prepared.embeddings:
                continue
            try:
                prepared.embeddings[content_hash] = embed_text(conn, provider, text), 1
            except TextTooLongError:
                halves[text] = split_in_two(text, overlap)
            else:
                prepared.cards[content_hash] = cards_from_llm(llm, text)
        pieces = [piece for text in pieces for piece in halves.get(text, (text,))]
        unseen = {piece for pair in halves.values() for piece in pair}
    return pieces, prepared


def _store_payloads(
    conn: oracledb.Connection, contents: dict[str, str], prepared: Prepared,
    provider: EmbeddingProvider,
) -> tuple[dict[str, int], set[str]]:
    """Insert the contents that are missing. Returns payload ids by hash, and the hashes added.

    A purge may have removed a payload since ``_prepare`` saw it; only then is it embedded here.
    """
    cursor = open_cursor(conn)
    payload_ids = _find_payloads(cursor, list(contents))
    missing = [content_hash for content_hash in contents if content_hash not in payload_ids]
    rows = []
    for payload_id, content_hash in zip(next_ids(cursor, "payloads_seq", len(missing)), missing):
        content = contents[content_hash]
        embedding, parts = (
            prepared.embeddings.get(content_hash) or embed_any_length(conn, provider, content)
        )
        rows.append({
            "payload_id": payload_id, "content_hash": content_hash, "content": content,
            "embedding": embedding, "embedding_parts": parts,
        })
    insert_rows(
        cursor, "payloads",
        ("payload_id", "content_hash", "content", "embedding", "embedding_parts"), rows,
    )
    return payload_ids | {row["content_hash"]: row["payload_id"] for row in rows}, set(missing)


def current_frames(cursor: oracledb.Cursor, condition: str, **binds) -> list[dict]:
    """Frames that are current now, in reading order. For writers, with the head locked."""
    names = ("frame_id", "commit_seq", "uri", "title", "source_uri", "chunk_index", "doc_id", "content_hash")
    cursor.execute(
        f"""
        SELECT {', '.join(f'f.{name}' for name in names)} FROM frames f
        WHERE {condition} AND {frame_visible('f', Point())}
        ORDER BY f.chunk_index, f.frame_id
        """,
        binds,
    )
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def tombstones(cursor: oracledb.Cursor, head: Head, closed: list[dict]) -> list[dict]:
    """Frames that end other frames without replacing them."""
    return [
        {
            "frame_id": frame_id, "uri": frame["uri"], "title": frame["title"], "tags": None,
            "source_uri": frame["source_uri"], "chunk_index": frame["chunk_index"],
            "doc_id": frame["doc_id"], "payload_id": None, "content_hash": None,
            "supersedes": frame["frame_id"], "op": "tombstone", "created_at": head.next_at,
        }
        for frame_id, frame in zip(next_ids(cursor, "frames_seq", len(closed)), closed)
    ]


def _add_document(cursor: oracledb.Cursor, document: dict, total_frames: int) -> int:
    doc_id = cursor.var(oracledb.NUMBER)
    cursor.execute(
        """
        INSERT INTO documents (filename, doc_type, file_hash, total_frames)
        VALUES (:filename, :doc_type, :file_hash, :total_frames) RETURNING doc_id INTO :doc_id
        """,
        {**document, "total_frames": total_frames, "doc_id": doc_id},
    )
    return int(doc_id.getvalue()[0])


def put_version(
    conn: oracledb.Connection, uri: str, chunks: list[Chunk], provider: EmbeddingProvider,
    prepared: Prepared | None = None, *, doc_id: int | None = None, document: dict | None = None,
) -> Written:
    """Make ``chunks`` the current text at ``uri``, replacing what is there as a whole.

    Each chunk supersedes the one at the same position, and what is left over gets a tombstone.
    Nothing is written when the text is current already. The caller owns the transaction, which
    holds the head lock from here on.

    A single chunk at ``doc/chunk/3`` replaces only that chunk of ``doc``. With ``document``, the
    version is recorded as a new row in ``documents``.
    """
    contents = {sha256_text(chunk.content): chunk.content for chunk in chunks}
    hashes = [sha256_text(chunk.content) for chunk in chunks]
    if prepared is None:
        prepared = _prepare(conn, contents, provider)

    cursor = open_cursor(conn)
    head = lock_head(cursor)
    replaced = current_frames(cursor, AT_URI, uri=uri)
    source_uri, first = split_chunk_uri(uri) if len(chunks) == 1 else (uri, 0)
    wanted = [(source_uri, first + n, content_hash) for n, content_hash in enumerate(hashes)]
    stored = [(f["source_uri"], f["chunk_index"], f["content_hash"]) for f in replaced]
    recorded = document is None or (replaced and all(f["doc_id"] is not None for f in replaced))
    if stored == wanted and recorded:
        return Written(
            commit_seq=max((f["commit_seq"] for f in replaced), default=head.commit_seq),
            frame_ids=[f["frame_id"] for f in replaced],
            doc_id=replaced[0]["doc_id"] if replaced else None, superseded=0, changed=False,
        )

    payload_ids, added = _store_payloads(conn, contents, prepared, provider)
    if document is not None:
        doc_id = _add_document(cursor, document, len(chunks))
    by_position = {frame["chunk_index"]: frame["frame_id"] for frame in replaced}
    frames = [
        {
            "frame_id": frame_id, "uri": chunk.uri, "title": chunk.title or None,
            "tags": json.dumps(chunk.tags) if chunk.tags else None, "source_uri": source_uri,
            "chunk_index": index, "doc_id": doc_id, "payload_id": payload_ids[content_hash],
            "content_hash": content_hash, "supersedes": by_position.get(index), "op": "put",
            "created_at": head.next_at,
        }
        for frame_id, chunk, (_, index, content_hash) in zip(
            next_ids(cursor, "frames_seq", len(chunks)), chunks, wanted,
        )
    ]
    first_holder = {f["content_hash"]: f["frame_id"] for f in reversed(frames)}
    cards = [
        {**card, "source_frame_id": first_holder[content_hash]}
        for content_hash in contents if content_hash in added
        for card in prepared.cards.get(content_hash, [])
    ]
    superseded = {frame["supersedes"] for frame in frames}
    left_over = [frame for frame in replaced if frame["frame_id"] not in superseded]
    commit_seq = write_commit(
        cursor, head, "supersede" if replaced else "ingest",
        frames + tombstones(cursor, head, left_over), number_cards(cursor, head, cards),
    )
    return Written(
        commit_seq=commit_seq, frame_ids=[f["frame_id"] for f in frames], doc_id=doc_id,
        superseded=len(replaced), changed=True,
    )
