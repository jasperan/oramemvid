# oramemvid

AI memory layer for agents, backed by Oracle Database. Inspired by [memvid](https://github.com/memvid/memvid).

Replaces memvid's custom `.mv2` binary format with Oracle AI Vector Search, Oracle Text, and in-database ONNX embeddings. Your data never needs to leave the database.

See what it does and whether it suits you at [jasperan.github.io/oramemvid](https://jasperan.github.io/oramemvid/).

[![recall_entity for checkout-api returns two region cards, eu-frankfurt-1 at confidence 0.95 and us-ashburn-1 at 0.70, flagged as a contradiction](docs/oramemvid-launch.jpg)](docs/oramemvid-launch.mp4)

[Watch the 60-second film](docs/oramemvid-launch.mp4) (MP4, 6 MB)

## Features

- **Frame storage**: Append-only content chunks with SHA-256 deduplication
- **Memory cards**: Structured entity/slot/value knowledge extracted by LLM
- **Hybrid search**: Oracle Text (BM25) + Vector similarity (HNSW), fused with reciprocal rank fusion
- **In-database embeddings**: ONNX model runs inside Oracle via `VECTOR_EMBEDDING()`
- **Document ingestion**: PDF, DOCX, XLSX, PPTX, TXT
- **REST API**: FastAPI endpoints to ingest, search, read and delete, with interactive docs at `/docs`
- **MCP server**: native agent memory backend over the Model Context Protocol (stdio)
- **Entity memory profiles**: consolidated, confidence-ranked "what do I know about X?" recall
  with contradiction detection and temporal-memory (expiry-aware) hygiene

## Quick Start

```bash
# Start Oracle 26ai Free (if using Docker) and wait until it is ready.
# The first start creates the oramemvid user and reserves memory for the HNSW index.
docker compose up -d --wait

# Install dependencies into a managed virtualenv.
# The oracle-onnx extra supports the default embedding provider.
uv sync --extra dev --extra oracle-onnx

# Create .env. The example values match the Docker database.
cp .env.example .env

# Initialize the schema. The first run builds and loads the ONNX model,
# which can take several minutes.
uv run python -m oramemvid.db

# Run API
uv run uvicorn oramemvid.api:app --reload --port 8000
```

Open <http://localhost:8000/docs> to browse and try every endpoint.

## API Examples

```bash
# Ingest text
curl -X POST http://localhost:8000/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"text": "Oracle supports vector embeddings natively.", "uri": "test://example"}'

# Hybrid search
curl "http://localhost:8000/search?query=vector+embeddings&mode=hybrid&top_k=5"

# Upload a PDF and extract memory cards from it
curl -X POST "http://localhost:8000/ingest/file?extract_memories=true" \
  -F "file=@document.pdf"

# List memory cards
curl "http://localhost:8000/memory?entity=Oracle"

# Entity memory profile (recall: what do I know about X?)
curl "http://localhost:8000/memory/profile?entity=Oracle"

# Health check
curl http://localhost:8000/health

# Delete expired memory cards (temporal hygiene)
curl -X DELETE http://localhost:8000/memory/expired
```

The two `/memory` reads stay empty until something creates memory cards: ingest with
`extract_memories` set to true, or call the MCP `remember` tool. Extraction needs Ollama
running at `ORAMEMVID_OLLAMA_URL` with the `ORAMEMVID_OLLAMA_MODEL` model pulled.

## MCP Server

oramemvid ships as a Model Context Protocol server so any MCP-capable agent
(Claude, Codex, Cursor, ...) can use it as a native memory backend:

```bash
# Keep oracle-onnx: uv sync removes extras you do not list, and the default
# embedding provider needs it.
uv sync --extra mcp --extra oracle-onnx
uv run oramemvid-mcp
```

Tools exposed over stdio:

| Tool | Purpose |
|------|---------|
| `ingest_text` | store a text snippet as frames (optional LLM memory extraction) |
| `search` | hybrid/text/vector frame search with filters |
| `remember` | store a structured memory card |
| `recall_entity` | consolidated entity profile (cards + contradictions + sources) |
| `list_memory_cards` / `get_memory_card` | card queries |
| `list_frames` / `get_frame` | frame queries |
| `delete_expired_cards` | temporal-memory hygiene |
| `health` | DB connectivity + Oracle capabilities |

The server bootstraps the schema (and in-database ONNX model) on startup, the
same way the REST API lifespan does. Point any MCP client at it, for example:

```json
{
  "mcpServers": {
    "oramemvid": {
      "command": "uv",
      "args": ["--directory", "/path/to/oramemvid", "run", "oramemvid-mcp"]
    }
  }
}
```

## Entity Memory Profiles

`GET /memory/profile?entity=X` (and the MCP `recall_entity` tool) consolidate
all structured cards about an entity:

- cards grouped by slot, values ranked by confidence (descending)
- **contradiction detection**: a slot is flagged when it holds two
  distinct values with a confidence of at least 0.5 (e.g. hometown = "London" vs "Venice")
- backing source frames listed (up to 10)
- expired cards excluded by default (`include_expired=true` to include them)

`DELETE /memory/expired` removes cards whose `expires_at` has passed.

## Architecture

| Component | Oracle Feature |
|-----------|---------------|
| Frame storage | `CLOB` + `VECTOR(384)` columns |
| Text search | Oracle Text `CONTAINS` with BM25 |
| Vector search | `VECTOR_DISTANCE` with HNSW index |
| Embeddings | In-database `VECTOR_EMBEDDING()` via ONNX |
| Deduplication | SHA-256 content hashing with unique constraints |
| Transactions | Oracle ACID (replaces memvid's custom WAL) |

## Configuration

All settings via environment variables with `ORAMEMVID_` prefix:

| Variable | Default | Description |
|----------|---------|-------------|
| `ORAMEMVID_ORACLE_DSN` | `localhost:1523/FREEPDB1` | Oracle connection string |
| `ORAMEMVID_ORACLE_USER` | `oramemvid` | Database user |
| `ORAMEMVID_ORACLE_PASSWORD` | (required) | Database password |
| `ORAMEMVID_EMBEDDING_PROVIDER` | `oracle_onnx` | `oracle_onnx`, `ollama`, or `sentence_transformers` |
| `ORAMEMVID_ONNX_MODEL_NAME` | `all_minilm_l6_v2` | Oracle mining model name |
| `ORAMEMVID_OLLAMA_URL` | `http://localhost:11434` | Ollama API endpoint |
| `ORAMEMVID_OLLAMA_MODEL` | `qwen3.5:9b` | LLM for memory extraction |
| `ORAMEMVID_OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model when the provider is `ollama`; must output 384 dimensions (see [Bootstrap Notes](#bootstrap-notes)) |
| `ORAMEMVID_CHUNK_SIZE` | `512` | Words per frame chunk |
| `ORAMEMVID_CHUNK_OVERLAP` | `50` | Overlap words; must be smaller than chunk size |
| `ORAMEMVID_MAX_UPLOAD_BYTES` | `52428800` | Maximum `/ingest/file` upload size |
| `ORAMEMVID_ALLOWED_UPLOAD_EXTENSIONS` | `.txt,.pdf,.docx,.xlsx,.pptx` | Upload extension allowlist |
| `ORAMEMVID_REQUIRE_ORACLE_TEXT` | `False` | Refuse to start without the Oracle Text index |
| `ORAMEMVID_REQUIRE_VECTOR_INDEX` | `False` | Refuse to start without the HNSW index |

## Testing

```bash
uv run pytest tests/ -v
```

Pure unit tests run without Oracle. Tests that use `db_conn`, `db_pool`, or
the `oracle` marker require a running Oracle 26ai Free instance; if Oracle is
unavailable, those tests are skipped with the connection error.

## Bootstrap Notes

`oracle_onnx` is the default embedding provider. If the model is not already
loaded in Oracle, schema initialization uses `onnx2oracle` to build an
Oracle-compatible tokenizer-plus-transformer ONNX pipeline, then loads it with
`DBMS_VECTOR.LOAD_ONNX_MODEL`. Startup fails explicitly if the model cannot be
built or loaded instead of silently pretending to fall back to another provider.

To avoid ONNX setup entirely during local development, use Ollama with a
384-dimension model. The schema stores `VECTOR(384)`, so the default
`nomic-embed-text` (768 dimensions) does not fit:

```bash
ollama pull all-minilm
export ORAMEMVID_EMBEDDING_PROVIDER=ollama
export ORAMEMVID_OLLAMA_EMBED_MODEL=all-minilm
```
