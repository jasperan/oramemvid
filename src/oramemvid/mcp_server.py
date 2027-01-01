"""MCP server exposing oramemvid as a native agent memory backend.

Any MCP-capable agent (Claude, Codex, Cursor, ...) can ingest documents,
search frames with hybrid retrieval, and store/recall structured memory
cards through the Model Context Protocol -- without leaving the REST API.

Run with::

    uv run oramemvid-mcp

or directly::

    uv run python -m oramemvid.mcp_server

The server speaks MCP over stdio. Tools accept the same parameters as the
REST API, so a single database-backed memory layer serves both humans and
agents.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import httpx
import oracledb
from mcp.server.mcpserver import MCPServer

from oramemvid.config import Settings, get_settings
from oramemvid.db import get_capabilities, get_pool, init_schema
from oramemvid.embeddings import EmbeddingProvider, get_embedding_provider
from oramemvid.entity_profile import get_entity_profile
from oramemvid.errors import ServiceUnavailableError, explain
from oramemvid.frames import get_frame, list_frames
from oramemvid.ingest import ingest_text
from oramemvid.llm import get_llm_provider
from oramemvid.memory_cards import (
    create_memory_card,
    delete_expired_cards,
    get_memory_card,
    list_memory_cards,
)
from oramemvid.search import (
    parse_tag_filters,
    search_hybrid,
    search_text,
    search_vector,
)
from oramemvid.timeline import diff, get_history, get_timeline, verify

_settings: Settings | None = None
_provider: EmbeddingProvider | None = None
_schema_ready = False
_schema_lock = threading.Lock()

logger = logging.getLogger(__name__)


def _settings_obj() -> Settings:
    global _settings
    if _settings is None:
        _settings = get_settings()
    return _settings


def _provider_obj() -> EmbeddingProvider:
    global _provider
    if _provider is None:
        _provider = get_embedding_provider(_settings_obj())
    return _provider


def _ensure_schema(conn) -> None:
    """Bootstrap the schema (tables, indexes, ONNX model) once per process."""
    global _schema_ready
    with _schema_lock:
        if not _schema_ready:
            init_schema(conn, _settings_obj())
            _schema_ready = True


def _run(callback):
    """Run a database-backed operation on a pooled connection."""
    pool = get_pool(_settings_obj())
    try:
        with pool.acquire() as conn:
            _ensure_schema(conn)
            return callback(conn)
    except (oracledb.Error, httpx.HTTPError) as exc:
        explained = explain(exc)
        if explained is None:
            raise
        raise explained from exc


def create_server(name: str = "oramemvid") -> MCPServer:
    """Build the oramemvid MCP server with all memory tools registered."""
    settings = _settings_obj()

    @asynccontextmanager
    async def lifespan(_server):
        # Bootstrap the schema on startup, like the REST API. If the database
        # is down, start anyway: an agent whose server exits only sees
        # "connection closed", while a running one reports the reason and
        # recovers. Also eagerly load the embedding provider here
        # (single-threaded, deterministic) instead of on the first tool call,
        # which can happen inside a worker thread.
        try:
            _run(lambda _conn: None)
        except ServiceUnavailableError as exc:
            logger.warning("%s", exc)
        _provider_obj()
        yield

    server = MCPServer(
        name=name,
        version="0.1.0",
        description=(
            "AI memory layer for agents backed by Oracle Database: ingest "
            "text, hybrid-search frames, store/recall structured memory cards "
            "per entity, and read all of it as it was at an earlier time."
        ),
        lifespan=lifespan,
    )

    @server.tool(
        name="ingest_text",
        description=(
            "Ingest a text snippet as one or more frame chunks and optionally "
            "extract structured memory cards with the configured LLM. Reuse a "
            "uri to replace its text: the old version leaves current memory "
            "but stays in history. Returns frame ids, commit_seq and counts."
        ),
    )
    def ingest_text_tool(
        text: str,
        uri: str,
        title: str | None = None,
        extract_memories: bool = False,
    ) -> dict:
        llm = get_llm_provider(settings) if extract_memories else None
        return _run(lambda conn: ingest_text(
            conn=conn, text=text, uri=uri, provider=_provider_obj(), llm=llm,
            title=title, chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        ))

    @server.tool(
        name="search",
        description=(
            "Search ingested frames. mode is 'hybrid' (text + vector with "
            "reciprocal rank fusion), 'text', or 'vector'. Supports time "
            "ranges (ISO dates), tag key=value filters, and memory card "
            "entity/kind filters. Searches current memory; set as_of (a "
            "commit_seq or ISO time) to search what was known then. "
            "Returns ranked frames with scores."
        ),
    )
    def search_tool(
        query: str,
        mode: str = "hybrid",
        top_k: int = 10,
        time_from: str | None = None,
        time_to: str | None = None,
        tags: list[str] | None = None,
        entity: str | None = None,
        kind: str | None = None,
        as_of: int | str | None = None,
    ) -> list[dict]:
        filter_args = {
            "time_from": time_from, "time_to": time_to,
            "tags": parse_tag_filters(tags), "entity": entity, "kind": kind,
            "as_of": as_of,
        }
        if mode == "text":
            return _run(lambda conn: search_text(
                conn, query, top_k=top_k, **filter_args))
        if mode == "vector":
            return _run(lambda conn: search_vector(
                conn, query, _provider_obj(), top_k=top_k, **filter_args))
        if mode == "hybrid":
            return _run(lambda conn: search_hybrid(
                conn, query, _provider_obj(), top_k=top_k, **filter_args))
        raise ValueError(f"Invalid search mode: {mode}")

    @server.tool(
        name="remember",
        description=(
            "Store a structured memory card (entity, slot, value) with an "
            "optional kind, confidence, source frame id, and expiry. Kinds: "
            "Fact, Preference, Event, Profile, Relationship, Goal. Returns "
            "the new card id."
        ),
    )
    def remember_tool(
        entity: str,
        slot: str,
        value: str,
        kind: str = "Fact",
        confidence: float = 1.0,
        source_frame_id: int | None = None,
        expires_at: str | None = None,
    ) -> dict:
        expires = None
        if expires_at is not None:
            parsed = datetime.fromisoformat(expires_at)
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(UTC).replace(tzinfo=None)
            expires = parsed
        card_id = _run(lambda conn: create_memory_card(
            conn=conn, entity=entity, slot=slot, value=value, kind=kind,
            source_frame_id=source_frame_id, confidence=confidence,
            expires_at=expires,
        ))
        return {"card_id": card_id}

    @server.tool(
        name="recall_entity",
        description=(
            "Return a consolidated memory profile for an entity: all "
            "structured cards grouped by slot and ranked by confidence, "
            "with contradictions flagged and backing source frames listed. "
            "This is the 'what does the system know about X?' recall. Set "
            "as_of (a commit_seq or ISO time) for what it knew then."
        ),
    )
    def recall_entity_tool(
        entity: str,
        include_expired: bool = False,
        as_of: int | str | None = None,
    ) -> dict:
        return _run(lambda conn: get_entity_profile(
            conn, entity, include_expired=include_expired, as_of=as_of))

    @server.tool(
        name="list_memory_cards",
        description=(
            "List structured memory cards with optional entity/kind filters. "
            "Expired cards are excluded by default. Set as_of (a commit_seq "
            "or ISO time) for the cards held then."
        ),
    )
    def list_memory_cards_tool(
        entity: str | None = None,
        kind: str | None = None,
        limit: int = 50,
        offset: int = 0,
        include_expired: bool = False,
        as_of: int | str | None = None,
    ) -> list[dict]:
        return _run(lambda conn: list_memory_cards(
            conn, entity=entity, kind=kind, limit=limit, offset=offset,
            include_expired=include_expired, as_of=as_of,
        ))

    @server.tool(
        name="get_memory_card",
        description="Fetch a single memory card by id.",
    )
    def get_memory_card_tool(card_id: int) -> dict | None:
        return _run(lambda conn: get_memory_card(conn, card_id))

    @server.tool(
        name="list_frames",
        description=(
            "List current frames (content chunks) without their text. Set "
            "as_of (a commit_seq or ISO time) for the frames current then."
        ),
    )
    def list_frames_tool(
        limit: int = 20,
        offset: int = 0,
        as_of: int | str | None = None,
    ) -> list[dict]:
        return _run(lambda conn: list_frames(
            conn, limit=limit, offset=offset, as_of=as_of))

    @server.tool(
        name="get_frame",
        description=(
            "Fetch a single frame (content chunk) by id, old versions "
            "included. status says if it is current, superseded, tombstoned "
            "(deleted) or purged (text erased, content is null)."
        ),
    )
    def get_frame_tool(frame_id: int) -> dict | None:
        return _run(lambda conn: get_frame(conn, frame_id))

    @server.tool(
        name="timeline",
        description=(
            "List commits in order with the frames and cards each added. Use it "
            "when you do not know what changed, or to find a commit_seq for "
            "as_of. since and until take a commit_seq or ISO time. Set "
            "reverse for the latest changes first."
        ),
    )
    def timeline_tool(
        since: int | str | None = None,
        until: int | str | None = None,
        uri: str | None = None,
        limit: int = 20,
        reverse: bool = False,
    ) -> list[dict]:
        return _run(lambda conn: get_timeline(
            conn, since=since, until=until, uri=uri, limit=limit,
            reverse=reverse,
        ))

    @server.tool(
        name="frame_history",
        description=(
            "List every version stored at one uri, oldest first, deletes "
            "included. Use it when you know the uri and want to see how its "
            "text changed. The uri must match exactly."
        ),
    )
    def frame_history_tool(uri: str) -> list[dict]:
        versions = _run(lambda conn: get_history(conn, uri))
        if not versions:
            raise ValueError(
                f"Nothing was ever stored at uri {uri!r}. "
                "Use timeline or search to find the exact uri."
            )
        return versions

    @server.tool(
        name="memory_diff",
        description=(
            "Compare stored text at two points (each a commit_seq or ISO "
            "time): what was added, superseded and removed. Use it to catch "
            "up since a known point. For facts, compare recall_entity with "
            "and without as_of."
        ),
    )
    def memory_diff_tool(from_seq: int | str, to_seq: int | str) -> dict:
        return _run(lambda conn: diff(conn, from_seq, to_seq))

    @server.tool(
        name="verify_timeline",
        description=(
            "Recompute all hashes and the commit chain to check that no "
            "stored memory was altered. Reads the whole store, so use it "
            "only when asked or when history looks wrong. first_error names "
            "the first broken link."
        ),
    )
    def verify_timeline_tool() -> dict:
        return _run(verify)

    @server.tool(
        name="delete_expired_cards",
        description=(
            "Delete memory cards whose expires_at has passed. Returns the "
            "number of cards removed (temporal-memory hygiene). They stay "
            "readable with an earlier as_of."
        ),
    )
    def delete_expired_cards_tool() -> dict:
        return {"deleted": _run(lambda conn: delete_expired_cards(conn))}

    @server.tool(
        name="health",
        description=(
            "Report database connectivity and Oracle capabilities "
            "(Oracle Text, vector index, degraded reasons)."
        ),
    )
    def health_tool() -> dict:
        try:
            return _run(lambda conn: {
                "status": "ok",
                "database": "connected",
                "capabilities": get_capabilities().as_dict(),
            })
        except (oracledb.Error, ServiceUnavailableError, ValueError) as exc:  # pragma: no cover - defensive
            return {"status": "degraded", "database": str(exc)}

    return server


def main() -> None:
    """stdio entrypoint used by the ``oramemvid-mcp`` console script."""
    server = create_server()
    asyncio.run(server.run_stdio_async())


if __name__ == "__main__":
    main()
