# oramemvid

Agent memory you can rewind, inside Oracle Database.

oramemvid keeps what an AI agent learns as an append-only sequence of **Smart Frames**. When a fact changes, a new frame supersedes the old one and both stay, so you can read memory as it was at any commit.

[![A timeline of six commits with the playhead on commit 3. A search with as_of=3 answers: checkout-api runs in us-ashburn-1. Commit 4, which moves it to eu-frankfurt-1, is faded.](docs/oramemvid-launch.jpg)](docs/oramemvid-launch.mp4)

[Watch the 52-second film](docs/oramemvid-launch.mp4) (MP4, 6 MB, music but no voice). Its output comes from the example below.

[Play with the timeline](https://jasperan.github.io/oramemvid/) on the website, or run it: an agent learns where a service runs, the service moves, and you rewind to see both.

```bash
uv run python examples/rewind.py
```

```text
Timeline
  commit 1    put       frame 1    Runbook
  commit 2    put       frame 2    On-call
  commit 3    put       frame 3    Freeze
  commit 4    put       frame 4    Runbook, supersedes frame 1
  commit 5    put       frame 5    Handover
  commit 6    tombstone frame 6    Freeze, deletes frame 3

Memory as of commit 3
  Which region does checkout-api run in?
  > checkout-api runs in us-ashburn-1.
  frame 1    Runbook   checkout-api runs in us-ashburn-1.
  frame 2    On-call   Priya is on call for checkout-api this week.
  frame 3    Freeze    No checkout-api deploys during the holiday freeze.

Memory as of commit 6
  Which region does checkout-api run in?
  > checkout-api runs in eu-frankfurt-1.
  frame 2    On-call   Priya is on call for checkout-api this week.
  frame 4    Runbook   checkout-api runs in eu-frankfurt-1.
  frame 5    Handover  Priya is on call for checkout-api this week.

Changes from commit 3 to 6
  added      demo://checkout-api/handover
  superseded demo://checkout-api/runbook
  removed    demo://checkout-api/freeze

History of the runbook
  commit 1    put        frames [1]
  commit 4    put        frames [4]

Verify: ok=True, 6 commits, 6 frames, 4 stored texts
```

## Smart Frames

The idea comes from [Memvid](https://github.com/memvid/memvid). Its README puts it like this:

> Memvid draws inspiration from video encoding, not to store video, but to organize AI memory as an append-only, ultra-efficient sequence of Smart Frames.

oramemvid builds that idea on database tables. It shares no code or file format with Memvid.

- **Frame**: one piece of text from one source, with a time and a checksum. It never changes after it is committed; whether it is current follows from the frames after it.
- **Commit**: one ingest, change, delete or purge, or one write of memory cards. Commits are numbered in order, and each carries the checksum of the one before.
- **Change**: new text at the same URI supersedes the old frames as a whole. Search returns the new text; a rewind returns the old.
- **Cut**: long text is cut between paragraphs, preferably before a heading, and between lines, sentences or words only when a paragraph is too long. Where it is cut depends on the text around the cut, so an edit replaces the frames near it and the rest reuse the text and embedding already stored.
- **Repeat**: the same text from another source is a new frame that points at the text and embedding already stored, the way a held picture is not drawn twice.
- **Delete**: adds a tombstone. The frame leaves current memory and stays in the past.
- **Purge**: erases the text and its embedding, at every point in time. The frame's header stays, so the timeline still verifies.

Search, frame and card lists and entity recall take `as_of`: a commit number or an ISO time. A
time without a zone is UTC.

### What keeps history intact

- `commits` and `frames` are Oracle immutable tables: the database rejects UPDATE and DELETE on them,
  even for the schema owner.
- Stored texts and memory cards sit in ordinary tables, because an immutable table cannot hold a
  vector and a purge must be able to erase. Triggers reject every other change.
- `verify` recomputes the text hashes, frame and card checksums and the commit chain, and names the
  first broken link. It does not cover embeddings.

This protects against mistakes, not against whoever owns the schema: the owner can still drop the
tables or disable the triggers.

A purge erases every copy of a text, since equal texts are stored once. URIs and titles stay, so
keep private data out of them.

### Memvid or oramemvid?

| | Memvid | oramemvid |
|---|---|---|
| Memory lives in | One portable `.mv2` file | Tables in Oracle Database |
| You run | Nothing: it is a library | A database, for example the free container |
| Languages | Rust, Node.js, Python and a CLI | Python, REST and MCP |
| Rewound search | Leaves out frames that were superseded later | Includes them |
| Branches | Listed in its README | None |

Choose Memvid when you want a single file to copy, share or ship inside an app, with no database to run. Choose oramemvid when your data already lives in Oracle Database, or when an earlier view must include facts that were replaced later.

The rewound search row comes from reading `get_replay_frame_ids` in Memvid's source at commit `e6bd9f7`, not from running it.

## Quick Start

```bash
# Start Oracle 26ai Free (if using Docker) and wait until it is ready.
# The first start creates the oramemvid user and reserves memory for the HNSW index.
docker compose up -d --wait

# Install dependencies into a managed virtualenv.
# The oracle-onnx extra supports the default embedding provider.
uv sync --extra dev --extra mcp --extra oracle-onnx

# Create .env. The example values match the Docker database.
cp .env.example .env

# Initialize the schema. The first run builds and loads the ONNX model,
# which can take several minutes.
uv run python -m oramemvid.db

# Teach, change, rewind
uv run python examples/rewind.py

# Run API
uv run uvicorn oramemvid.api:app --reload --port 8000
```

Open <http://localhost:8000/docs> to browse and try every endpoint.

The example leaves its frames in your database, as everything here does. Running it again first
deletes the earlier ones from current memory, so the numbers change and the story does not.

**Upgrading an earlier database:** the first start copies existing frames, documents and memory cards
into the timeline, checks the copy, and then drops the old tables. Back up first. Versions that were
stored side by side at one URI all stay current until you next write to that URI.

## API Examples

```bash
# Store text, then change it at the same URI
curl -X POST http://localhost:8000/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"text": "checkout-api runs in us-ashburn-1.", "uri": "notes://checkout-api"}'
curl -X POST http://localhost:8000/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"text": "checkout-api runs in eu-frankfurt-1.", "uri": "notes://checkout-api"}'

# Search now, then as of commit 1 (on a new database; GET /timeline lists yours)
curl "http://localhost:8000/search?query=checkout+region&top_k=5"
curl "http://localhost:8000/search?query=checkout+region&top_k=5&as_of=1"

# Every commit, one source's versions, and what changed between two commits
curl "http://localhost:8000/timeline"
curl "http://localhost:8000/timeline/history?uri=notes://checkout-api"
curl "http://localhost:8000/timeline/diff?from=1&to=2"

# Recompute every checksum
curl "http://localhost:8000/timeline/verify"

# Delete a frame (it stays in the past), or erase its text for good
curl -X DELETE http://localhost:8000/frames/2
curl -X POST http://localhost:8000/frames/2/purge

# Upload a PDF and extract memory cards from it
curl -X POST "http://localhost:8000/ingest/file?extract_memories=true" \
  -F "file=@document.pdf"

# Memory cards, and everything known about one entity
curl "http://localhost:8000/memory?entity=checkout-api"
curl "http://localhost:8000/memory/profile?entity=checkout-api"
```

The two `/memory` reads stay empty until something creates memory cards: ingest with
`extract_memories` set to true, or call the MCP `remember` tool. Extraction uses the configured
LLM: Ollama at `ORAMEMVID_OLLAMA_URL` with the `ORAMEMVID_OLLAMA_MODEL` model pulled by default,
or [Muse-Glimmer](#muse-glimmer) when `ORAMEMVID_LLM_PROVIDER=muse`.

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
| `ingest_text` | store text as frames, superseding what is at the same URI (optional LLM memory extraction) |
| `search` | hybrid/text/vector frame search with filters, now or `as_of` |
| `timeline` | commits in order, with the frames and cards each added |
| `frame_history` | every version of one URI |
| `memory_diff` | what was added, superseded and removed between two points |
| `verify_timeline` | recompute every checksum |
| `remember` | store a structured memory card |
| `recall_entity` | consolidated entity profile (cards + contradictions + sources), now or `as_of` |
| `list_memory_cards` / `get_memory_card` | card queries |
| `list_frames` / `get_frame` | frame queries |
| `delete_expired_cards` | take expired cards out of current memory |
| `health` | DB connectivity + Oracle capabilities |

Purge is left out on purpose: an agent cannot erase memory for good over MCP.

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
- `as_of` for what was known at an earlier point, with expiry judged at that time

A card linked to a frame leaves current memory when that frame's text is no longer current.
`DELETE /memory/expired` takes out cards whose `expires_at` has passed. Earlier views keep both.

## Architecture

| Component | Oracle Feature |
|-----------|---------------|
| Commits and frames | Immutable tables; each commit carries the previous checksum |
| Stored texts | `CLOB` (SecureFiles, compressed) + `VECTOR(384)`, one row per distinct SHA-256 |
| Memory cards | Append-only table, guarded by a trigger |
| Text search | Oracle Text `CONTAINS`, ranked by `SCORE` |
| Vector search | `VECTOR_DISTANCE` with HNSW index |
| Embeddings | In-database `VECTOR_EMBEDDING()` via ONNX |
| Commit order | A row lock on `timeline_head` |

Texts are stored with `COMPRESS MEDIUM`. On Enterprise Edition that belongs to the Advanced
Compression option; set `ORAMEMVID_COMPRESS_PAYLOADS=false` before the first start to do without it.

## Configuration

All settings via environment variables with `ORAMEMVID_` prefix:

| Variable | Default | Description |
|----------|---------|-------------|
| `ORAMEMVID_ORACLE_DSN` | `localhost:1523/FREEPDB1` | Oracle connection string |
| `ORAMEMVID_ORACLE_USER` | `oramemvid` | Database user |
| `ORAMEMVID_ORACLE_PASSWORD` | (required) | Database password |
| `ORAMEMVID_EMBEDDING_PROVIDER` | `oracle_onnx` | `oracle_onnx`, `ollama`, or `sentence_transformers` |
| `ORAMEMVID_ONNX_MODEL_NAME` | `all_minilm_l6_v2` | Oracle mining model name |
| `ORAMEMVID_LLM_PROVIDER` | `ollama` | LLM for memory extraction: `ollama` or `muse` (Muse-Glimmer) |
| `ORAMEMVID_OLLAMA_URL` | `http://localhost:11434` | Ollama API endpoint |
| `ORAMEMVID_OLLAMA_MODEL` | `qwen3.5:9b` | Ollama model for memory extraction |
| `ORAMEMVID_MUSE_BASE_URL` | `http://127.0.0.1:8020/v1` | Muse-Glimmer OpenAI-compatible endpoint |
| `ORAMEMVID_MUSE_MODEL` | `muse-glimmer` | Model name sent to the Muse-Glimmer server |
| `ORAMEMVID_MUSE_MAX_TOKENS` | `4096` | Token budget for one Muse-Glimmer reply, reasoning included |
| `ORAMEMVID_OLLAMA_EMBED_MODEL` | `all-minilm` | Embedding model when the provider is `ollama`; must output 384 dimensions (see [Bootstrap Notes](#bootstrap-notes)) |
| `ORAMEMVID_CHUNK_SIZE` | `512` | Most words per frame; a frame the embedding model finds too long is cut further |
| `ORAMEMVID_CHUNK_OVERLAP` | `50` | Words two frames share when a sentence has to be cut between words. Other cuts share none. Must be smaller than chunk size |
| `ORAMEMVID_MAX_UPLOAD_BYTES` | `52428800` | Maximum `/ingest/file` upload size |
| `ORAMEMVID_ALLOWED_UPLOAD_EXTENSIONS` | `.txt,.pdf,.docx,.xlsx,.pptx` | Upload extension allowlist |
| `ORAMEMVID_COMPRESS_PAYLOADS` | `True` | Compress stored text; read when the tables are created |
| `ORAMEMVID_REQUIRE_ORACLE_TEXT` | `False` | Refuse to start without the Oracle Text index |
| `ORAMEMVID_REQUIRE_VECTOR_INDEX` | `False` | Refuse to start without the HNSW index |

### Muse-Glimmer

[Muse-Glimmer 1.5 30B (Ora 1.9bpw)](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR)
can extract memory cards instead of Ollama. Set `ORAMEMVID_LLM_PROVIDER=muse`; it is not the
default. It is text-only and needs its own OpenAI-compatible server (ExLlamaV3 through TabbyAPI,
about 8.7 GB of free GPU memory); Ollama and llama.cpp cannot load it. Add `--served-model-name muse-glimmer --port 8020 --disable-auth true --max-seq-len 32768` to the model page's TabbyAPI start command, and keep it on `127.0.0.1`, because it has no login. Point
`ORAMEMVID_MUSE_BASE_URL` (default `http://127.0.0.1:8020/v1`) at that server, and change
`ORAMEMVID_MUSE_MODEL` only if the server names the model differently. No API key is needed.

Muse-Glimmer reasons before it answers, and the reasoning counts against
`ORAMEMVID_MUSE_MAX_TOKENS` (4096 by default, with `reasoning_effort` low). If reasoning uses up
the budget the server returns an empty answer; oramemvid reports that as a 502 naming the limit.
It has no embeddings, so `ORAMEMVID_EMBEDDING_PROVIDER` still picks the embedding model.

## Testing

```bash
uv run pytest tests/ -v
```

Pure unit tests run without Oracle. Tests that use `db_conn`, `db_pool`, or
the `oracle` marker require a running Oracle 26ai Free instance; if Oracle is
unavailable, those tests are skipped with the connection error.

The timeline on the website is a recording, not a mock-up. `scripts/record_timeline.py` runs the example
against a database and writes `site/timeline.js`. Use a new database if its commits should start at 1.

## Bootstrap Notes

`oracle_onnx` is the default embedding provider. If the model is not already
loaded in Oracle, schema initialization uses `onnx2oracle` to build an
Oracle-compatible tokenizer-plus-transformer ONNX pipeline, then loads it with
`DBMS_VECTOR.LOAD_ONNX_MODEL`. Startup fails explicitly if the model cannot be
built or loaded instead of silently pretending to fall back to another provider.

To avoid ONNX setup entirely during local development, use Ollama. The schema
stores `VECTOR(384)`, so the model must output 384 dimensions, as the default
`all-minilm` does:

```bash
ollama pull all-minilm
export ORAMEMVID_EMBEDDING_PROVIDER=ollama
```
