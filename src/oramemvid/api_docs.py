"""Text and example payloads shown on the REST API's /docs and /redoc pages."""

DESCRIPTION = """\
Memory is an append-only timeline. Four things are stored:

- **Commit**: one change to memory, such as an ingest, a replacement or a delete, numbered in order by `commit_seq`.
- **Frame**: one chunk of text from a document or a text snippet, with its embedding. It never changes; a newer frame can supersede it.
- **Memory card**: one entity/slot/value fact with a confidence score, usually extracted from a frame by an LLM.
- **Document**: one uploaded file.

Start here:

1. Add text with `POST /ingest/text`.
2. Find it with `GET /search`.
3. To get memory cards, ingest with `extract_memories` set to true. This needs a running Ollama server.
4. Read what was learned about an entity with `GET /memory/profile`.
5. See what changed with `GET /timeline`, then pass a `commit_seq` or a date as `as_of` to read memory as it was then.

A delete hides a frame from current memory and keeps it in history. Only `POST /frames/{frame_id}/purge` erases text, and it cannot be undone.

The API has no authentication. Keep it on a trusted network. When the database or Ollama cannot be reached, a route that needs it answers 503 and names it.
"""

TAGS = [
    {"name": "Ingest", "description": "Add text and files. New text at a known URI replaces the old version."},
    {"name": "Search", "description": "Find frames by keyword, by meaning, or both."},
    {"name": "Timeline", "description": "See what changed and when, and check that history is intact."},
    {"name": "Memory cards", "description": "Read, extract and delete stored facts."},
    {"name": "Frames", "description": "Read, delete and purge stored text chunks."},
    {"name": "Documents", "description": "List uploaded files."},
    {"name": "Status", "description": "Row counts and database health."},
]

_TEXT = "Oracle supports vector embeddings natively."
_HASH = "4d3b0d58efb1e70c4f7ec2c8c5102c5429b69bce726beb2e14481136ca9a7952"
_CREATED = "2026-05-03T12:30:00.123456"
_CHECKSUM = "b1f0c7a35d0e4c6f8a92e7d41c3b5a6f9e8d7c6b5a4938271605f4e3d2c1b0a9"

INGEST_TEXT = {
    "uri": "test://example",
    "total_frames": 1,
    "frame_ids": [1],
    "commit_seq": 1,
    "superseded": 0,
}

INGEST_FILE = {
    "doc_id": 1,
    "filename": "document.pdf",
    "total_frames": 2,
    "frame_ids": [2, 3],
    "skipped": False,
    "commit_seq": 2,
    "superseded": 0,
}

_TIMELINE_FIELDS = {
    "commit_seq": 1,
    "op": "put",
    "supersedes": None,
    "superseded_by": None,
    "checksum": _CHECKSUM,
    "status": "current",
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
        **_TIMELINE_FIELDS,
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
    **_TIMELINE_FIELDS,
}

TIMELINE = [
    {
        "commit_seq": 3,
        "committed_at": _CREATED,
        "kind": "supersede",
        "checksum": _CHECKSUM,
        "frames": [
            {
                "frame_id": 5,
                "uri": "notes://runbook",
                "title": "Runbook",
                "op": "put",
                "supersedes": 4,
                "preview": "Deploy checkout-api to eu-frankfurt-1.",
            }
        ],
        "cards": [],
    }
]

HISTORY = [
    {
        "commit_seq": 2,
        "committed_at": "2026-05-01T09:00:00.000000",
        "op": "put",
        "title": "Runbook",
        "frame_ids": [4],
        "content_hash": _HASH,
        "preview": "Deploy checkout-api to us-ashburn-1.",
        "purged": False,
    },
    {
        "commit_seq": 3,
        "committed_at": _CREATED,
        "op": "put",
        "title": "Runbook",
        "frame_ids": [5],
        "content_hash": "9f3a1c5e7b2d4f6081a3c5e7092b4d6f8a1c3e5f7092b4d6f8a1c3e5f7092b4d",
        "preview": "Deploy checkout-api to eu-frankfurt-1.",
        "purged": False,
    },
]

DIFF = {
    "from": 2,
    "to": 3,
    "added": [{"uri": "notes://oncall", "title": "On call", "frame_ids": [6]}],
    "superseded": [{"uri": "notes://runbook", "old_frame_ids": [4], "new_frame_ids": [5]}],
    "removed": [],
}

VERIFY = {
    "ok": True,
    "commits_checked": 3,
    "frames_checked": 6,
    "cards_checked": 2,
    "payloads_checked": 6,
    "purged": 0,
    "first_error": None,
    "head": {"commit_seq": 3, "checksum": _CHECKSUM},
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
    "commit_seq": 2,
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
FRAME_PURGED = {
    410: ("The frame was purged", "Frame 5 was purged: its text and embedding are gone"),
}
NO_TEXT = {
    409: ("The frame is a tombstone", "Frame 9 is a tombstone: it marks a delete and has no text"),
}
NOT_CURRENT = {
    409: ("The frame is not current", "Frame 4 is superseded: only a current frame can back new cards"),
}
URI_NOT_FOUND = {
    404: ("Nothing was ever stored at this URI", "Nothing was ever stored at URI 'notes://runbok'"),
}
BAD_AS_OF = {
    400: ("The point in time is not valid, or no such commit exists", "Commit 99 does not exist"),
}
CARD_NOT_FOUND = {404: ("No memory card has this id", "Memory card not found")}
BAD_FILTER = {
    400: ("A time, tag or kind filter or `as_of` is invalid", "Tag filters must use key=value syntax"),
}
TEXT_TOO_LONG = {
    422: (
        "The request is not valid, or a text is longer than the embedding model accepts",
        "The text is longer than the embedding model accepts",
    ),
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
