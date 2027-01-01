import re
from typing import Any

import oracledb

from oramemvid.embeddings import EmbeddingProvider, embed_any_length
from oramemvid.ledger import (
    Point,
    card_visible,
    frame_visible,
    open_cursor,
    resolve_point,
)
from oramemvid.ledger import parse_time_bound as _parse_time_bound
from oramemvid.memory_cards import VALID_KINDS

_TEXT_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_TAG_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_ORACLE_TEXT_TOKEN_LIMIT = 32
_ORACLE_TEXT_OPERATORS = {"AND", "OR", "NOT", "ACCUM", "NEAR", "WITHIN"}
_VECTOR_CANDIDATES = 2000
TEXT_SEARCH_MODES = {"auto", "oracle_text", "degraded_lob"}
_HIT_FIELDS = (
    "frame_id", "uri", "title", "content", "content_hash", "created_at", "score",
    "commit_seq", "supersedes", "checksum",
)


class SearchCapabilityError(RuntimeError):
    """Raised when a requested non-degraded search capability is unavailable."""


def _hit(row) -> dict:
    hit = dict(zip(_HIT_FIELDS, row))
    hit["created_at"] = hit["created_at"].isoformat() if hit["created_at"] else None
    return {**hit, "score": float(hit["score"]), "op": "put", "superseded_by": None, "status": "current"}


def _sanitize_text_query(query: str) -> str:
    tokens = [
        token for token in _TEXT_TOKEN_RE.findall(query)
        if token.upper() not in _ORACLE_TEXT_OPERATORS
    ]
    return " AND ".join(f"{{{token}}}" for token in tokens[:_ORACLE_TEXT_TOKEN_LIMIT])


def parse_tag_filters(tags: list[str] | None) -> dict[str, str] | None:
    """Parse ``key=value`` tag filters (comma-separated, possibly across
    multiple list items) into a dict. Returns None for empty input.

    This is the canonical tag parser for the search layer: the REST API
    translates its ValueError into HTTP 400, while the MCP server lets it
    surface as a tool error.
    """
    if not tags:
        return None
    parsed: dict[str, str] = {}
    for raw in tags:
        for item in raw.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError("Tag filters must use key=value syntax")
            key, value = item.split("=", 1)
            key, value = key.strip(), value.strip()
            if not key or not value:
                raise ValueError("Tag filters must include both key and value")
            parsed[key] = value
    return parsed or None


def _build_filters(
    *,
    time_from: str | None = None,
    time_to: str | None = None,
    tags: dict[str, Any] | None = None,
    entity: str | None = None,
    kind: str | None = None,
    frame_alias: str = "f",
    point: Point = Point(),
) -> tuple[str, dict]:
    conditions = []
    params: dict[str, Any] = {}

    if time_from:
        op, value = _parse_time_bound(time_from, is_end=False)
        conditions.append(f"{frame_alias}.created_at {op} :time_from")
        params["time_from"] = value
    if time_to:
        op, value = _parse_time_bound(time_to, is_end=True)
        conditions.append(f"{frame_alias}.created_at {op} :time_to")
        params["time_to"] = value

    for index, (key, value) in enumerate((tags or {}).items()):
        if not _TAG_KEY_RE.fullmatch(key):
            raise ValueError(f"Invalid tag key: {key!r}")
        param_name = f"tag_{index}"
        conditions.append(
            f"JSON_VALUE({frame_alias}.tags, '$.\"{key}\"') = :{param_name}"
        )
        params[param_name] = str(value)

    card_conditions = []
    if entity:
        card_conditions.append("mc.entity = :entity")
        params["entity"] = entity
    if kind:
        if kind not in VALID_KINDS:
            raise ValueError(f"Invalid kind '{kind}'. Must be one of: {VALID_KINDS}")
        card_conditions.append("mc.kind = :kind")
        params["kind"] = kind
    if card_conditions:
        conditions.append(
            "EXISTS ("
            "SELECT 1 FROM memory_cards mc JOIN frames home ON home.frame_id = mc.source_frame_id "
            f"WHERE home.payload_id = {frame_alias}.payload_id "
            f"AND {' AND '.join(card_conditions)} AND {card_visible('mc', point)}"
            ")"
        )

    if not conditions:
        return "", params
    return " AND " + " AND ".join(conditions), params


def search_text(
    conn: oracledb.Connection, query: str, top_k: int = 10,
    time_from: str | None = None, time_to: str | None = None,
    tags: dict[str, Any] | None = None,
    entity: str | None = None,
    kind: str | None = None,
    mode: str = "auto",
    as_of: int | str | None = None,
) -> list[dict]:
    if mode not in TEXT_SEARCH_MODES:
        raise ValueError(f"Invalid text search mode: {mode}")
    point = resolve_point(conn, as_of)
    cursor = open_cursor(conn)
    safe_query = _sanitize_text_query(query)
    if mode == "degraded_lob":
        safe_query = ""
    filter_sql, filter_params = _build_filters(
        time_from=time_from, time_to=time_to, tags=tags,
        entity=entity, kind=kind, point=point,
    )
    params: dict = {"top_k": top_k, **point.binds, **filter_params}

    # Try Oracle Text CONTAINS first unless the caller explicitly selected
    # the degraded CLOB-safe fallback.
    if safe_query and mode != "degraded_lob":
        try:
            cursor.execute(f"""
                SELECT f.frame_id, f.uri, f.title, p.content, f.content_hash, f.created_at,
                       SCORE(1) AS relevance, f.commit_seq, f.supersedes, f.checksum
                FROM payloads p JOIN frames f ON f.payload_id = p.payload_id
                WHERE CONTAINS(p.content, :query, 1) > 0 AND {frame_visible('f', point)} {filter_sql}
                ORDER BY relevance DESC, f.frame_id DESC
                FETCH FIRST :top_k ROWS ONLY
            """, {**params, "query": safe_query})
        except oracledb.DatabaseError as exc:
            if mode == "oracle_text":
                raise SearchCapabilityError(
                    "Oracle Text search is required but CONTAINS failed."
                ) from exc
            safe_query = ""
        else:
            return [_hit(row) for row in cursor.fetchall()]

    if mode == "oracle_text" and not safe_query:
        return []

    # Fallback to DBMS_LOB.INSTR for CLOB-safe text search
    if not query.strip():
        return []
    params["like_query"] = query
    cursor.execute(f"""
        SELECT f.frame_id, f.uri, f.title, p.content, f.content_hash, f.created_at,
               1 AS relevance, f.commit_seq, f.supersedes, f.checksum
        FROM payloads p JOIN frames f ON f.payload_id = p.payload_id
        WHERE DBMS_LOB.INSTR(p.content, :like_query) > 0 AND {frame_visible('f', point)} {filter_sql}
        ORDER BY f.created_at DESC
        FETCH FIRST :top_k ROWS ONLY
    """, params)
    return [_hit(row) for row in cursor.fetchall()]


def search_vector(
    conn: oracledb.Connection, query: str, provider: EmbeddingProvider,
    top_k: int = 10, time_from: str | None = None, time_to: str | None = None,
    tags: dict[str, Any] | None = None,
    entity: str | None = None,
    kind: str | None = None,
    as_of: int | str | None = None,
) -> list[dict]:
    point = resolve_point(conn, as_of)
    cursor = open_cursor(conn)
    filter_sql, filter_params = _build_filters(
        time_from=time_from, time_to=time_to, tags=tags,
        entity=entity, kind=kind, point=point,
    )
    query_vector, _ = embed_any_length(conn, provider, query)
    params: dict = {"top_k": top_k, "query_vec": query_vector, **point.binds, **filter_params}

    # The index gives the nearest payloads, whatever their frames are now. When top_k of them are
    # visible, nothing nearer was left out. Replaced frames or a narrow filter can leave fewer, and
    # then all payloads are compared. Asking for many also makes the index search more thorough.
    for candidates in (max(_VECTOR_CANDIDATES, 2 * top_k), None):
        nearest = f"ORDER BY distance FETCH APPROX FIRST {candidates} ROWS ONLY" if candidates else ""
        cursor.execute(f"""
            SELECT f.frame_id, f.uri, f.title, p.content, f.content_hash, f.created_at,
                   near.distance, f.commit_seq, f.supersedes, f.checksum
            FROM (
                SELECT payload_id, VECTOR_DISTANCE(embedding, :query_vec, COSINE) AS distance
                FROM payloads {nearest}
            ) near
            JOIN payloads p ON p.payload_id = near.payload_id
            JOIN frames f ON f.payload_id = p.payload_id
            WHERE p.purge_seq IS NULL AND {frame_visible('f', point)} {filter_sql}
            ORDER BY near.distance, f.frame_id DESC
            FETCH EXACT FIRST :top_k ROWS ONLY
        """, params)
        rows = cursor.fetchall()
        if len(rows) >= top_k:
            break
    return [
        _hit((*row[:6], 1.0 - float(row[6]) if row[6] is not None else 0.0, *row[7:]))
        for row in rows
    ]


def search_hybrid(
    conn: oracledb.Connection, query: str, provider: EmbeddingProvider,
    top_k: int = 10, rrf_k: int = 60,
    time_from: str | None = None, time_to: str | None = None,
    tags: dict[str, Any] | None = None,
    entity: str | None = None,
    kind: str | None = None,
    as_of: int | str | None = None,
) -> list[dict]:
    text_results = search_text(
        conn, query, top_k=top_k * 2, time_from=time_from, time_to=time_to,
        tags=tags, entity=entity, kind=kind, as_of=as_of,
    )
    vector_results = search_vector(
        conn, query, provider, top_k=top_k * 2, time_from=time_from, time_to=time_to,
        tags=tags, entity=entity, kind=kind, as_of=as_of,
    )

    scores: dict[int, float] = {}
    frame_data: dict[int, dict] = {}
    for rank, result in enumerate(text_results):
        fid = result["frame_id"]
        scores[fid] = scores.get(fid, 0.0) + 1.0 / (rrf_k + rank + 1)
        frame_data[fid] = result
    for rank, result in enumerate(vector_results):
        fid = result["frame_id"]
        scores[fid] = scores.get(fid, 0.0) + 1.0 / (rrf_k + rank + 1)
        frame_data[fid] = result

    sorted_ids = sorted(scores, key=lambda fid: scores[fid], reverse=True)[:top_k]
    return [{**frame_data[fid], "score": scores[fid]} for fid in sorted_ids]
