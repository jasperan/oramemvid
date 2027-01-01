"""FastAPI REST API wiring all oramemvid modules together."""

import os
import tempfile
import zipfile
from contextlib import asynccontextmanager, contextmanager
from pathlib import PurePosixPath
from typing import Annotated, Literal

import httpx
import oracledb
from fastapi import FastAPI, File, HTTPException, Path, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from oramemvid import api_docs
from oramemvid.config import get_settings
from oramemvid.db import close_pool, get_capabilities, get_pool, init_schema
from oramemvid.embeddings import get_embedding_provider
from oramemvid.entity_profile import get_entity_profile
from oramemvid.errors import LLMReplyError, ServiceUnavailableError, TextTooLongError, explain
from oramemvid.frames import count_frames, delete_frame, get_frame, list_frames
from oramemvid.ingest import ingest_file, ingest_text
from oramemvid.llm import get_llm_provider
from oramemvid.memory_cards import (
    VALID_KINDS,
    count_memory_cards,
    create_cards_from_llm,
    delete_expired_cards,
    delete_memory_card,
    get_memory_card,
    list_memory_cards,
)
from oramemvid.search import (
    SearchCapabilityError,
    parse_tag_filters,
    search_hybrid,
    search_text,
    search_vector,
)
from oramemvid.timeline import diff, get_history, get_timeline, purge_frame, verify

settings = get_settings()
embedding_provider = get_embedding_provider(settings)
llm_provider = get_llm_provider(settings)
_UPLOAD_COPY_CHUNK_BYTES = 1024 * 1024
_MAX_OFFICE_ARCHIVE_MEMBERS = 1000
_MAX_OFFICE_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
_MAX_OFFICE_COMPRESSION_RATIO = 100
_MULTIPART_OVERHEAD_BYTES = 1024 * 1024


def _get_conn():
    return get_pool().acquire()


def _release_conn(conn):
    get_pool().release(conn)


@contextmanager
def _db_conn():
    conn = _get_conn()
    try:
        yield conn
    finally:
        _release_conn(conn)


@contextmanager
def _read_conn():
    """A connection for reads that take `as_of` or a range: a value the core rejects is a 400."""
    with _db_conn() as conn:
        try:
            yield conn
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


def _validate_upload_suffix(filename: str | None) -> str:
    if not filename:
        raise HTTPException(status_code=415, detail="Uploaded file must have a filename")
    suffix = os.path.splitext(filename)[1].lower()
    if not suffix or suffix not in settings.upload_extension_set:
        allowed = ", ".join(sorted(settings.upload_extension_set))
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type. Allowed extensions: {allowed}",
        )
    return suffix


def _write_upload_to_temp(file: UploadFile, suffix: str, max_bytes: int) -> str:
    total = 0
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name
            while True:
                chunk = file.file.read(_UPLOAD_COPY_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded file exceeds {max_bytes} bytes",
                    )
                tmp.write(chunk)
        return tmp_path
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _validate_upload_content(file_path: str, suffix: str) -> None:
    try:
        with open(file_path, "rb") as f:
            header = f.read(8)
    except OSError as exc:
        raise HTTPException(status_code=400, detail="Could not read uploaded file") from exc

    if suffix == ".pdf":
        if not header.startswith(b"%PDF-"):
            raise HTTPException(status_code=415, detail="Uploaded file is not a PDF")
        _validate_pdf_parseable(file_path)
        return

    if suffix == ".txt":
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for _ in f:
                    pass
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=415, detail="Uploaded text file must be UTF-8") from exc
        return

    office_expectations = {
        ".docx": ("word/", "word/document.xml"),
        ".xlsx": ("xl/", "xl/workbook.xml"),
        ".pptx": ("ppt/", "ppt/presentation.xml"),
    }
    expected = office_expectations.get(suffix)
    if expected is None:
        return
    expected_root, required_document = expected

    if not zipfile.is_zipfile(file_path):
        raise HTTPException(status_code=415, detail=f"Uploaded file is not a valid {suffix} archive")
    try:
        _validate_office_archive(file_path, suffix, expected_root, required_document)
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=415, detail=f"Uploaded file is not a valid {suffix} archive") from exc
    _validate_office_parseable(file_path, suffix)


def _validate_office_archive(
    file_path: str,
    suffix: str,
    expected_root: str,
    required_document: str,
) -> None:
    total_uncompressed = 0
    saw_expected_root = False
    saw_content_types = False
    saw_relationships = False
    saw_required_document = False

    with zipfile.ZipFile(file_path) as archive:
        members = archive.infolist()
        if len(members) > _MAX_OFFICE_ARCHIVE_MEMBERS:
            raise HTTPException(status_code=413, detail="Office archive contains too many files")

        for member in members:
            name = member.filename
            parts = PurePosixPath(name).parts
            if name.startswith("/") or ".." in parts:
                raise HTTPException(status_code=415, detail="Office archive contains an unsafe path")

            saw_expected_root = saw_expected_root or name.startswith(expected_root)
            saw_content_types = saw_content_types or name == "[Content_Types].xml"
            saw_relationships = saw_relationships or name == "_rels/.rels"
            saw_required_document = saw_required_document or name == required_document
            total_uncompressed += member.file_size
            if total_uncompressed > _MAX_OFFICE_UNCOMPRESSED_BYTES:
                raise HTTPException(status_code=413, detail="Office archive expands too large")

            if (
                member.compress_size > 0
                and member.file_size / member.compress_size > _MAX_OFFICE_COMPRESSION_RATIO
            ):
                raise HTTPException(status_code=413, detail="Office archive compression ratio is too high")

    if not saw_expected_root:
        raise HTTPException(status_code=415, detail=f"Uploaded file does not match {suffix} content")
    if not (saw_content_types and saw_relationships and saw_required_document):
        raise HTTPException(status_code=415, detail=f"Uploaded file is missing required {suffix} structure")


def _validate_pdf_parseable(file_path: str) -> None:
    doc = None
    try:
        import pymupdf

        doc = pymupdf.open(file_path)
        if doc.needs_pass:
            raise ValueError("encrypted PDF is not supported")
    except Exception as exc:
        raise HTTPException(status_code=415, detail="Uploaded file is not a parseable PDF") from exc
    finally:
        if doc is not None:
            doc.close()


def _validate_office_parseable(file_path: str, suffix: str) -> None:
    try:
        if suffix == ".docx":
            from docx import Document

            Document(file_path)
        elif suffix == ".xlsx":
            from openpyxl import load_workbook

            workbook = load_workbook(file_path, read_only=True)
            workbook.close()
        elif suffix == ".pptx":
            from pptx import Presentation

            Presentation(file_path)
    except Exception as exc:
        raise HTTPException(status_code=415, detail=f"Uploaded file is not a parseable {suffix} file") from exc


def _search_filter_args(
    tags: list[str] | None,
    entity: str | None,
    kind: str | None,
) -> dict:
    try:
        return {
            "tags": parse_tag_filters(tags),
            "entity": entity,
            "kind": kind,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc



def _run_filtered_search(
    search_func,
    query: str,
    top_k: int,
    time_from: str | None,
    time_to: str | None,
    tags: list[str] | None,
    entity: str | None,
    kind: str | None,
    as_of: str | None,
    *extra_args,
):
    filter_args = _search_filter_args(tags, entity, kind)
    with _read_conn() as conn:
        try:
            return search_func(
                conn,
                query,
                *extra_args,
                top_k=top_k,
                time_from=time_from,
                time_to=time_to,
                as_of=as_of,
                **filter_args,
            )
        except SearchCapabilityError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
    pool = get_pool(settings)
    with pool.acquire() as conn:
        init_schema(conn, settings)
    yield
    close_pool()


app = FastAPI(
    title="oramemvid",
    version="0.1.0",
    summary="Store, search and recall agent memory in Oracle Database",
    description=api_docs.DESCRIPTION,
    openapi_tags=api_docs.TAGS,
    swagger_ui_parameters={"defaultModelsExpandDepth": 0},
    lifespan=lifespan,
)


@app.exception_handler(oracledb.Error)
@app.exception_handler(httpx.HTTPError)
@app.exception_handler(ServiceUnavailableError)
@app.exception_handler(LLMReplyError)
async def explain_failure(_request: Request, exc: Exception):
    explained = explain(exc)
    if explained is None:
        raise exc
    if isinstance(explained, TextTooLongError):
        status = 422
    elif isinstance(explained, LLMReplyError):
        status = 502
    else:
        status = 503
    return JSONResponse({"detail": str(explained)}, status_code=status)


@app.middleware("http")
async def reject_large_upload_requests(request: Request, call_next):
    if request.url.path in ("/ingest/file", "/ingest/text") and request.method == "POST":
        content_length = request.headers.get("content-length")
        limit = settings.max_upload_bytes + _MULTIPART_OVERHEAD_BYTES
        if content_length is None:
            return JSONResponse({"detail": "Content-Length header is required"}, status_code=411)
        try:
            request_size = int(content_length)
        except ValueError:
            return JSONResponse({"detail": "Invalid Content-Length header"}, status_code=400)
        if request_size > limit:
            return JSONResponse({"detail": f"Upload request exceeds {limit} bytes"}, status_code=413)
    return await call_next(request)


# --- Request models and parameters ---


class IngestTextRequest(BaseModel):
    text: str = Field(
        description=(
            "Text to store. Longer text is cut into frames of at most ORAMEMVID_CHUNK_SIZE words "
            "(512 by default), between paragraphs where possible."
        ),
        examples=["Oracle supports vector embeddings natively."],
    )
    uri: str = Field(
        description="Your identifier for where the text came from.",
        examples=["test://example"],
    )
    title: str | None = Field(
        None,
        description="Title for every frame. Defaults to `text (chunk N)`.",
        examples=["Vector notes"],
    )
    extract_memories: bool = Field(
        False,
        description="Also extract memory cards from new frames. Needs the configured LLM server.",
        examples=[False],
    )


FrameId = Annotated[int, Path(description="Frame id, as returned by ingest, search or `GET /frames`.")]
CardId = Annotated[int, Path(description="Memory card id, as returned by `GET /memory`.")]
Offset = Annotated[int, Query(ge=0, description="Rows to skip, for paging.")]
SearchQuery = Annotated[
    str,
    Query(
        description="What to look for.",
        openapi_examples={"vector embeddings": {"value": "vector embeddings"}},
    ),
]
TopK = Annotated[int, Query(ge=1, le=100, description="Maximum number of frames to return.")]
TimeFrom = Annotated[
    str | SkipJsonSchema[None],
    Query(description="Only frames stored at or after this ISO date or datetime, such as `2026-05-03`."),
]
TimeTo = Annotated[
    str | SkipJsonSchema[None],
    Query(
        description="Only frames stored up to this ISO date or datetime. A plain date includes that whole day.",
    ),
]
TagFilters = Annotated[
    list[str] | SkipJsonSchema[None],
    Query(
        description=(
            "Only frames with these tags, each as `key=value`. Frames added through "
            "`/ingest` have no tags; set them with `create_frame` in Python."
        ),
    ),
]
SourceEntity = Annotated[
    str | SkipJsonSchema[None],
    Query(description="Only frames that produced a memory card about this entity (exact match)."),
]
SourceKind = Annotated[
    str | SkipJsonSchema[None],
    Query(
        description="Only frames that produced a memory card of this kind.",
        json_schema_extra={"enum": sorted(VALID_KINDS)},
    ),
]
AsOf = Annotated[
    str | SkipJsonSchema[None],
    Query(
        description=(
            "Answer from memory as it was then: a `commit_seq` from `GET /timeline`, or an ISO date "
            "or datetime. Write the `+` of a UTC offset as `%2B`. Leave it out for current memory."
        ),
    ),
]
PointInTime = "A `commit_seq`, or an ISO date or datetime."


# --- Ingest routes ---


@app.post(
    "/ingest/text",
    tags=["Ingest"],
    summary="Store text",
    responses=api_docs.responses(
        api_docs.INGEST_TEXT,
        api_docs.LENGTH_REQUIRED | api_docs.TEXT_TOO_LARGE,
    ),
)
def route_ingest_text(req: IngestTextRequest):
    """Split the text into frames, embed them and store them.

    Everything goes in as one commit. New text at a `uri` that already has some replaces it as a
    whole, and `superseded` counts the frames replaced; they stay readable with `as_of`. The same
    text at the same `uri` changes nothing.
    """
    with _db_conn() as conn:
        llm = llm_provider if req.extract_memories else None
        result = ingest_text(
            conn=conn,
            text=req.text,
            uri=req.uri,
            provider=embedding_provider,
            llm=llm,
            title=req.title,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        return result


@app.post(
    "/ingest/file",
    tags=["Ingest"],
    summary="Upload a file",
    responses=api_docs.responses(
        api_docs.INGEST_FILE,
        api_docs.LENGTH_REQUIRED | api_docs.FILE_TOO_LARGE | api_docs.UNSUPPORTED_FILE,
    ),
)
def route_ingest_file(
    file: Annotated[
        UploadFile,
        File(description="PDF, DOCX, XLSX, PPTX or UTF-8 TXT file, up to 50 MB by default."),
    ],
    extract_memories: Annotated[
        bool,
        Query(
            description=(
                "Also extract memory cards from new frames. Needs the configured LLM server. "
                "Send it in the URL, not as a form field."
            ),
        ),
    ] = False,
):
    """Extract the file's text, split it into frames, embed them and store them.

    A changed file with a known filename replaces the earlier version as a whole. A file that is
    already stored is not read again: the response has `skipped: true` and no `frame_ids`.
    """
    suffix = _validate_upload_suffix(file.filename)
    tmp_path = _write_upload_to_temp(file, suffix, settings.max_upload_bytes)
    try:
        _validate_upload_content(tmp_path, suffix)
        with _db_conn() as conn:
            llm = llm_provider if extract_memories else None
            result = ingest_file(
                conn=conn,
                file_path=tmp_path,
                provider=embedding_provider,
                llm=llm,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                filename=file.filename,
            )
            return result
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# --- Frame routes ---


def _require_frame(conn, frame_id: int) -> dict:
    frame = get_frame(conn, frame_id)
    if frame is None:
        raise HTTPException(status_code=404, detail="Frame not found")
    return frame


def _require_text(conn, frame_id: int) -> dict:
    frame = _require_frame(conn, frame_id)
    if frame["status"] == "purged":
        raise HTTPException(
            status_code=410, detail=f"Frame {frame_id} was purged: its text and embedding are gone",
        )
    if frame["op"] == "tombstone":
        raise HTTPException(
            status_code=409,
            detail=f"Frame {frame_id} is a tombstone: it marks a delete and has no text",
        )
    return frame


@app.get(
    "/frames",
    tags=["Frames"],
    summary="List frames",
    responses=api_docs.responses(api_docs.FRAME_LIST, api_docs.BAD_AS_OF),
)
def route_list_frames(
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of frames to return.")] = 20,
    offset: Offset = 0,
    doc_id: Annotated[
        int | None, Query(description="Only frames from this document."),
    ] = None,
    as_of: AsOf = None,
):
    """List current frames, oldest id first, without their text. Fetch one frame to read its content.

    Superseded and deleted frames are left out. Use `as_of` to list what was current earlier, or
    `GET /timeline` to see every frame.
    """
    with _read_conn() as conn:
        return list_frames(conn, limit=limit, offset=offset, doc_id=doc_id, as_of=as_of)


@app.get(
    "/frames/{frame_id}",
    tags=["Frames"],
    summary="Get a frame",
    responses=api_docs.responses(api_docs.FRAME, api_docs.FRAME_NOT_FOUND),
)
def route_get_frame(frame_id: FrameId):
    """Return one frame with its full text, whatever its `status`.

    `status` is `current`, `superseded` (`superseded_by` names the newer frame), `tombstoned`
    or `purged`. A purged frame keeps its header, and its `content` is null. A frame with
    `op: tombstone` marks a delete and never had text; `supersedes` names what it removed.
    """
    with _db_conn() as conn:
        return _require_frame(conn, frame_id)


@app.delete(
    "/frames/{frame_id}",
    tags=["Frames"],
    summary="Delete a frame and its memory cards",
    responses=api_docs.responses({"deleted": True}, api_docs.FRAME_NOT_FOUND),
)
def route_delete_frame(frame_id: FrameId):
    """Remove the frame and the memory cards extracted from it from current memory.

    The delete is a new commit that adds a tombstone. Nothing is erased: reads with an earlier
    `as_of` still return the frame. To erase its text, use `POST /frames/{frame_id}/purge`.
    """
    with _db_conn() as conn:
        deleted = delete_frame(conn, frame_id)
        if not deleted:
            frame = _require_frame(conn, frame_id)
            raise HTTPException(
                status_code=404, detail=f"Frame {frame_id} is already {frame['status']}",
            )
        return {"deleted": True}


@app.post(
    "/frames/{frame_id}/purge",
    tags=["Frames"],
    summary="Erase a frame's text for good",
    responses=api_docs.responses(
        {"purged": True},
        api_docs.FRAME_NOT_FOUND | api_docs.NO_TEXT | api_docs.FRAME_PURGED,
    ),
)
def route_purge_frame(frame_id: FrameId):
    """Permanently erase the frame's text and embedding, at every point in time.

    Cannot be undone. Identical text is stored once, so every frame with the same
    `content_hash` loses it too, and those still current leave current memory. The values of memory
    cards extracted from it are erased as well. URI, title and checksum stay, so the timeline
    still verifies.
    """
    with _db_conn() as conn:
        _require_text(conn, frame_id)
        if not purge_frame(conn, frame_id):
            _require_text(conn, frame_id)
        return {"purged": True}


# --- Timeline routes ---


@app.get(
    "/timeline",
    tags=["Timeline"],
    summary="List commits in order",
    responses=api_docs.responses(api_docs.TIMELINE, api_docs.BAD_AS_OF),
)
def route_timeline(
    since: Annotated[
        str | SkipJsonSchema[None], Query(description=f"First commit to return. {PointInTime}"),
    ] = None,
    until: Annotated[
        str | SkipJsonSchema[None], Query(description=f"Last commit to return. {PointInTime}"),
    ] = None,
    uri: Annotated[
        str | SkipJsonSchema[None], Query(description="Only commits that touched this URI."),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of commits to return.")] = 50,
    reverse: Annotated[bool, Query(description="Newest commit first.")] = False,
):
    """List commits, oldest first, each with the frames and memory cards it added.

    Every ingest, replacement, delete and purge is one commit, and so is storing or deleting
    cards. An entry with `op: tombstone` marks a delete: `supersedes` names what it removed, and
    `preview` shows that text.
    """
    with _read_conn() as conn:
        return get_timeline(
            conn, since=since, until=until, uri=uri, limit=limit, reverse=reverse,
        )


@app.get(
    "/timeline/history",
    tags=["Timeline"],
    summary="List every version of one URI",
    responses=api_docs.responses(api_docs.HISTORY, api_docs.URI_NOT_FOUND),
)
def route_timeline_history(
    uri: Annotated[
        str,
        Query(
            description=(
                "The URI given at ingest (exact match). For an uploaded file, `file://` and its name."
            ),
            openapi_examples={"runbook": {"value": "notes://runbook"}},
        ),
    ],
):
    """Return what was stored at the URI over time, oldest version first, deletes included."""
    with _db_conn() as conn:
        versions = get_history(conn, uri)
        if not versions:
            raise HTTPException(status_code=404, detail=f"Nothing was ever stored at URI {uri!r}")
        return versions


@app.get(
    "/timeline/diff",
    tags=["Timeline"],
    summary="Compare memory at two points",
    responses=api_docs.responses(api_docs.DIFF, api_docs.BAD_AS_OF),
)
def route_timeline_diff(
    from_seq: Annotated[str, Query(alias="from", description=f"Earlier point. {PointInTime}")],
    to_seq: Annotated[str, Query(alias="to", description=f"Later point. {PointInTime}")],
):
    """Return the documents and snippets added, superseded and removed between the two points.

    Something added and removed again in between is not listed. Memory cards are not compared.
    """
    with _read_conn() as conn:
        return diff(conn, from_seq, to_seq)


@app.get(
    "/timeline/verify",
    tags=["Timeline"],
    summary="Check that history is intact",
    responses=api_docs.responses(api_docs.VERIFY),
)
def route_timeline_verify():
    """Recompute every payload hash, frame checksum and commit checksum.

    Reads the whole store, so it takes longer as memory grows. Returns 200 either way: read
    `ok`, and `first_error` for the first broken link. Purged payloads are counted, not errors.
    """
    with _db_conn() as conn:
        return verify(conn)


# --- Search routes ---


@app.get(
    "/search",
    tags=["Search"],
    summary="Search frames",
    responses=api_docs.responses(api_docs.search_results(0.0328), api_docs.BAD_FILTER),
)
def route_search(
    query: SearchQuery,
    mode: Annotated[
        Literal["hybrid", "text", "vector"],
        Query(description="`text` matches keywords, `vector` matches meaning, `hybrid` combines both."),
    ] = "hybrid",
    top_k: TopK = 10,
    time_from: TimeFrom = None,
    time_to: TimeTo = None,
    tags: TagFilters = None,
    entity: SourceEntity = None,
    kind: SourceKind = None,
    as_of: AsOf = None,
):
    """Return the best-matching frames, highest `score` first.

    In `hybrid` mode the score comes from reciprocal rank fusion of both result lists, so it is
    small and only useful for ordering. Do not compare scores between modes.
    """
    if mode == "text":
        return _run_filtered_search(
            search_text, query, top_k, time_from, time_to, tags, entity, kind, as_of,
        )
    if mode == "vector":
        return _run_filtered_search(
            search_vector, query, top_k, time_from, time_to, tags, entity, kind, as_of,
            embedding_provider,
        )
    return _run_filtered_search(
        search_hybrid, query, top_k, time_from, time_to, tags, entity, kind, as_of,
        embedding_provider,
    )


@app.get(
    "/search/text",
    tags=["Search"],
    summary="Search frames by keyword",
    responses=api_docs.responses(api_docs.search_results(5.0), api_docs.BAD_FILTER),
)
def route_search_text(
    query: SearchQuery,
    top_k: TopK = 10,
    time_from: TimeFrom = None,
    time_to: TimeTo = None,
    tags: TagFilters = None,
    entity: SourceEntity = None,
    kind: SourceKind = None,
    as_of: AsOf = None,
):
    """Same as `GET /search?mode=text`. A frame must contain every word in the query.

    Without the Oracle Text index, it falls back to matching the query as one exact string,
    and every score is 1.
    """
    return _run_filtered_search(
        search_text, query, top_k, time_from, time_to, tags, entity, kind, as_of,
    )


@app.get(
    "/search/vector",
    tags=["Search"],
    summary="Search frames by meaning",
    responses=api_docs.responses(api_docs.search_results(0.71), api_docs.BAD_FILTER),
)
def route_search_vector(
    query: SearchQuery,
    top_k: TopK = 10,
    time_from: TimeFrom = None,
    time_to: TimeTo = None,
    tags: TagFilters = None,
    entity: SourceEntity = None,
    kind: SourceKind = None,
    as_of: AsOf = None,
):
    """Same as `GET /search?mode=vector`. The score is cosine similarity: higher is closer."""
    return _run_filtered_search(
        search_vector, query, top_k, time_from, time_to, tags, entity, kind, as_of,
        embedding_provider,
    )


# --- Memory card routes ---


@app.get(
    "/memory",
    tags=["Memory cards"],
    summary="List memory cards",
    responses=api_docs.responses([api_docs.CARD], api_docs.BAD_AS_OF),
)
def route_list_memory_cards(
    entity: Annotated[
        str | SkipJsonSchema[None], Query(description="Only cards about this entity (exact match)."),
    ] = None,
    kind: Annotated[
        str | SkipJsonSchema[None],
        Query(description="Only cards of this kind.", json_schema_extra={"enum": sorted(VALID_KINDS)}),
    ] = None,
    source_frame_id: Annotated[
        int | None, Query(description="Only cards extracted from this frame."),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of cards to return.")] = 50,
    offset: Offset = 0,
    as_of: AsOf = None,
):
    """List cards, oldest id first. Expired cards are included until they are deleted."""
    with _read_conn() as conn:
        return list_memory_cards(
            conn, entity=entity, kind=kind,
            source_frame_id=source_frame_id, limit=limit, offset=offset, as_of=as_of,
        )


@app.get(
    "/memory/profile",
    tags=["Memory cards"],
    summary="Recall what is known about an entity",
    responses=api_docs.responses(api_docs.PROFILE, api_docs.BAD_AS_OF),
)
def route_memory_profile(
    entity: Annotated[
        str,
        Query(
            description="Entity name (exact match).",
            openapi_examples={"checkout-api": {"value": "checkout-api"}},
        ),
    ],
    include_expired: Annotated[bool, Query(description="Include cards past their expiry time.")] = False,
    as_of: AsOf = None,
):
    """Group an entity's cards by slot, highest confidence first, and list up to 10 source frames.

    `contradiction` is true when a slot holds two or more different values with a confidence of
    at least 0.5. An unknown entity returns empty lists, not a 404. With `as_of`, expiry is
    judged at that time.
    """
    with _read_conn() as conn:
        return get_entity_profile(
            conn, entity, include_expired=include_expired, as_of=as_of,
        )


@app.delete(
    "/memory/expired",
    tags=["Memory cards"],
    summary="Delete all expired memory cards",
    responses=api_docs.responses({"deleted": 3}),
)
def route_delete_expired_memory_cards():
    """Delete every card past its expiry time, for all entities. Returns how many.

    Reads with an earlier `as_of` still return them.
    """
    with _db_conn() as conn:
        deleted = delete_expired_cards(conn)
        return {"deleted": deleted}


@app.get(
    "/memory/{card_id}",
    tags=["Memory cards"],
    summary="Get a memory card",
    responses=api_docs.responses(api_docs.CARD, api_docs.CARD_NOT_FOUND),
)
def route_get_memory_card(card_id: CardId):
    """Return one card, even if it has expired."""
    with _db_conn() as conn:
        card = get_memory_card(conn, card_id)
        if card is None:
            raise HTTPException(status_code=404, detail="Memory card not found")
        return card


@app.post(
    "/memory/extract/{frame_id}",
    tags=["Memory cards"],
    summary="Extract memory cards from a frame",
    responses=api_docs.responses(
        api_docs.EXTRACTION,
        api_docs.FRAME_NOT_FOUND | api_docs.NOT_CURRENT | api_docs.FRAME_PURGED,
    ),
)
def route_extract_memories(frame_id: FrameId):
    """Ask the LLM for the facts in a stored frame and save them as cards.

    Needs the configured LLM server. The frame must be current. Each call adds new cards, so calling it
    twice can store the same fact twice.
    """
    with _db_conn() as conn:
        frame = _require_text(conn, frame_id)
        if frame["status"] != "current":
            raise HTTPException(
                status_code=409,
                detail=f"Frame {frame_id} is {frame['status']}: only a current frame can back new cards",
            )
        card_ids = create_cards_from_llm(
            conn, llm_provider, frame["content"], frame_id,
        )
        return {"frame_id": frame_id, "cards_created": len(card_ids), "card_ids": card_ids}


@app.delete(
    "/memory/{card_id}",
    tags=["Memory cards"],
    summary="Delete a memory card",
    responses=api_docs.responses({"deleted": True}, api_docs.CARD_NOT_FOUND),
)
def route_delete_memory_card(card_id: CardId):
    """Delete one card. Its source frame is kept, and reads with an earlier `as_of` still return it."""
    with _db_conn() as conn:
        deleted = delete_memory_card(conn, card_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory card not found")
        return {"deleted": True}


# --- Document routes ---


@app.get(
    "/documents",
    tags=["Documents"],
    summary="List documents",
    responses=api_docs.responses(api_docs.DOCUMENTS),
)
def route_list_documents(
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of documents to return.")] = 20,
    offset: Offset = 0,
):
    """List uploaded files, oldest id first. Each changed version of a file is a row of its own."""
    with _db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT doc_id, filename, doc_type, file_hash, total_frames, ingested_at
            FROM documents
            ORDER BY doc_id
            OFFSET :off ROWS FETCH NEXT :lim ROWS ONLY
        """, {"off": offset, "lim": limit})
        return [
            {
                "doc_id": r[0], "filename": r[1], "doc_type": r[2],
                "file_hash": r[3], "total_frames": r[4],
                "ingested_at": r[5].isoformat() if r[5] else None,
            }
            for r in cursor.fetchall()
        ]


# --- Stats ---


@app.get(
    "/stats",
    tags=["Status"],
    summary="Count frames, cards and documents",
    responses=api_docs.responses(api_docs.STATS),
)
def route_stats():
    """Count the frames and cards in current memory, and every document version ever uploaded."""
    with _db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM documents")
        document_count = cursor.fetchone()[0]
        return {
            "frame_count": count_frames(conn),
            "card_count": count_memory_cards(conn),
            "document_count": document_count,
        }


# --- Health ---


@app.get(
    "/health",
    tags=["Status"],
    summary="Check database health",
    responses=api_docs.responses(api_docs.HEALTH),
)
def route_health():
    """Report the database connection and which Oracle search features are available.

    Always returns 200, so read `status`: `ok`, or `degraded` when the database cannot be
    reached or a search index is missing. `degraded_reasons` names any missing index.
    """
    try:
        with _db_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM dual")
            cursor.fetchone()
            capabilities = get_capabilities()
            return {
                "status": "degraded" if capabilities.degraded else "ok",
                "database": "connected",
                "capabilities": capabilities.as_dict(),
            }
    except Exception as exc:
        return {"status": "degraded", "database": str(exc)}
