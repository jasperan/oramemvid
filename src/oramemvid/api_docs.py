"""Text and example payloads shown on the REST API's /docs and /redoc pages."""

DESCRIPTION = """\
Three things are stored:

- **Document**: one uploaded file.
- **Frame**: one chunk of text from a document or a text snippet, with its embedding.
- **Memory card**: one entity/slot/value fact with a confidence score, usually extracted from a frame by an LLM.

Start here:

1. Add text with `POST /ingest/text`.
2. Find it with `GET /search`.
3. To get memory cards, ingest with `extract_memories` set to true. This needs a running Ollama server.
4. Read what was learned about an entity with `GET /memory/profile`.

The API has no authentication, and deletes cannot be undone. Keep it on a trusted network.
"""

TAGS = [
    {"name": "Ingest", "description": "Add text and files. Exact duplicates are stored once."},
    {"name": "Search", "description": "Find frames by keyword, by meaning, or both."},
    {"name": "Memory cards", "description": "Read, extract and delete stored facts."},
    {"name": "Frames", "description": "Read and delete stored text chunks."},
    {"name": "Documents", "description": "List uploaded files."},
    {"name": "Status", "description": "Row counts and database health."},
]

_TEXT = "Oracle supports vector embeddings natively."
_HASH = "4d3b0d58efb1e70c4f7ec2c8c5102c5429b69bce726beb2e14481136ca9a7952"
_CREATED = "2026-05-03T12:30:00.123456"

INGEST_TEXT = {"uri": "test://example", "total_frames": 1, "frame_ids": [1]}

INGEST_FILE = {
    "doc_id": 1,
    "filename": "document.pdf",
    "total_frames": 2,
    "frame_ids": [2, 3],
    "skipped": False,
}

FRAME_LIST = [
    {
        "frame_id": 1,
        "uri": "test://example",
        "title": "text (chunk 0)",
        "content_hash": _HASH,
        "encoding": "raw",
        "doc_id": None,
        "created_at": _CREATED,
    }
]

FRAME = {
    "frame_id": 1,
    "uri": "test://example",
    "title": "text (chunk 0)",
    "content": _TEXT,
    "content_hash": _HASH,
    "encoding": "raw",
    "doc_id": None,
    "tags": None,
    "created_at": _CREATED,
}


def search_results(score: float) -> list[dict]:
    return [
        {
            "frame_id": 1,
            "uri": "test://example",
            "title": "text (chunk 0)",
            "content": _TEXT,
            "content_hash": _HASH,
            "created_at": _CREATED,
            "score": score,
        }
    ]


CARD = {
    "card_id": 7,
    "entity": "checkout-api",
    "slot": "region",
    "value": "eu-frankfurt-1",
    "kind": "Fact",
    "source_frame_id": 4,
    "confidence": 0.95,
    "created_at": _CREATED,
    "expires_at": None,
}


def _profile_value(card_id: int, value: str, confidence: float, source_frame_id: int) -> dict:
    return {
        "card_id": card_id,
        "value": value,
        "kind": "Fact",
        "confidence": confidence,
        "created_at": _CREATED,
        "expires_at": None,
        "source_frame_id": source_frame_id,
    }


PROFILE = {
    "entity": "checkout-api",
    "total_cards": 2,
    "expired_cards": 0,
    "slots": [
        {
            "slot": "region",
            "values": [
                _profile_value(7, "eu-frankfurt-1", 0.95, 4),
                _profile_value(8, "us-ashburn-1", 0.7, 5),
            ],
            "contradiction": True,
        }
    ],
    "sources": [
        {"frame_id": 4, "uri": "notes://migration-log", "title": "Migration log"},
        {"frame_id": 5, "uri": "notes://runbook", "title": "Runbook"},
    ],
}

EXTRACTION = {"frame_id": 4, "cards_created": 1, "card_ids": [7]}

DOCUMENTS = [
    {
        "doc_id": 1,
        "filename": "document.pdf",
        "doc_type": "pdf",
        "file_hash": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
        "total_frames": 2,
        "ingested_at": _CREATED,
    }
]

STATS = {"frame_count": 5, "card_count": 2, "document_count": 1}

HEALTH = {
    "status": "ok",
    "database": "connected",
    "capabilities": {
        "oracle_text": True,
        "vector_index": True,
        "degraded": False,
        "degraded_reasons": {},
    },
}


_ERROR_SCHEMA = {"type": "object", "properties": {"detail": {"type": "string"}}}


def responses(example, errors: dict[int, tuple[str, str]] | None = None) -> dict:
    """OpenAPI ``responses``: a 200 example plus {status: (description, detail)} errors."""
    documented = {200: {"content": {"application/json": {"example": example}}}}
    for status, (description, detail) in (errors or {}).items():
        documented[status] = {
            "description": description,
            "content": {
                "application/json": {"schema": _ERROR_SCHEMA, "example": {"detail": detail}},
            },
        }
    return documented


FRAME_NOT_FOUND = {404: ("No frame has this id", "Frame not found")}
CARD_NOT_FOUND = {404: ("No memory card has this id", "Memory card not found")}
BAD_FILTER = {
    400: ("A time, tag or kind filter is invalid", "Tag filters must use key=value syntax"),
}
LENGTH_REQUIRED = {
    411: ("The request has no Content-Length header", "Content-Length header is required"),
}
TEXT_TOO_LARGE = {
    413: ("The request body is too large", "Upload request exceeds 53477376 bytes"),
}
FILE_TOO_LARGE = {
    413: (
        "The file is too large, or an Office file expands too far",
        "Uploaded file exceeds 52428800 bytes",
    ),
}
UNSUPPORTED_FILE = {
    415: (
        "The file type is not allowed, or the content does not match the extension",
        "Unsupported file type. Allowed extensions: .docx, .pdf, .pptx, .txt, .xlsx",
    ),
}
