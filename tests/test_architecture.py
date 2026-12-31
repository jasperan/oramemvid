"""Cross-file invariants: facts that live in two or more files and must not drift apart."""

import os
import re
import socket
import sys
import types
from pathlib import Path
from typing import get_args

import pytest

from oramemvid import db, schema
from oramemvid.config import Settings
from oramemvid.embeddings import EmbeddingProvider, get_embedding_provider
from oramemvid.llm import EXTRACTION_PROMPT
from oramemvid.memory_cards import VALID_KINDS

ROOT = Path(__file__).resolve().parents[1]
_ORIGINAL_CONNECT = socket.socket.connect


@pytest.fixture
def clean_env(monkeypatch):
    for key in [k for k in os.environ if k.startswith("ORAMEMVID_")]:
        monkeypatch.delenv(key)


class _DdlRecorder:
    """Cursor stand-in that reports every table as missing so `_apply_v1` emits all DDL."""

    def __init__(self):
        self.statements: list[str] = []

    def execute(self, sql, params=None):
        self.statements.append(sql)

    def fetchone(self):
        return [0]


def _words(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z]+", text))


def test_memory_card_kinds_agree_between_code_schema_and_prompt():
    for apply in (
        lambda recorder: db._apply_v1(recorder, "USERS"),
        lambda recorder: schema._create_tables(recorder, "USERS", db.EMBEDDING_DIMS, compress=True),
    ):
        recorder = _DdlRecorder()
        apply(recorder)
        check = re.search(r"kind\s+IN\s*\(([^)]*)\)", " ".join(recorder.statements))
        assert check, "memory_cards kind CHECK constraint not found in the schema DDL"
        assert _words(check.group(1)) == VALID_KINDS, "schema CHECK constraint drifted from VALID_KINDS"

    prompt = re.search(r"- kind: one of ([^\n]+)", EXTRACTION_PROMPT)
    assert prompt, "kind list not found in EXTRACTION_PROMPT"
    assert _words(prompt.group(1)) == VALID_KINDS, "LLM extraction prompt drifted from VALID_KINDS"


@pytest.mark.asyncio
async def test_remember_tool_documents_every_memory_card_kind(clean_env):
    from oramemvid.mcp_server import create_server

    tools = {tool.name: tool.description for tool in await create_server().list_tools()}
    missing = [kind for kind in VALID_KINDS if kind not in tools["remember"]]
    assert not missing, f"`remember` tool description omits kinds: {missing}"


def test_env_example_lists_only_real_settings_with_default_values(clean_env):
    entries: dict[str, str] = {}
    for line in (ROOT / ".env.example").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        assert key.startswith("ORAMEMVID_"), f"unprefixed variable in .env.example: {key}"
        entries[key.removeprefix("ORAMEMVID_").lower()] = value
    assert entries, ".env.example is empty"
    assert set(entries) <= set(Settings.model_fields), (
        f".env.example names unknown settings: {sorted(set(entries) - set(Settings.model_fields))}"
    )

    defaults = Settings(_env_file=None)
    from_example = Settings(_env_file=ROOT / ".env.example")
    for name in entries:
        if name == "oracle_password":  # the example ships the docker-compose dev password
            continue
        assert getattr(from_example, name) == getattr(defaults, name), (
            f".env.example sets {name} to a non-default value"
        )


def test_readme_env_table_matches_settings_defaults(clean_env):
    readme = (ROOT / "README.md").read_text()
    rows = re.findall(r"^\| `ORAMEMVID_([A-Z0-9_]+)` \| `([^`]*)` \|", readme, re.MULTILINE)
    assert rows, "README configuration table not found"
    defaults = Settings(_env_file=None)
    for name, documented in rows:
        field = name.lower()
        assert field in Settings.model_fields, f"README documents unknown setting {name}"
        assert str(getattr(defaults, field)) == documented, f"README default for {name} is stale"


def test_default_dsn_port_matches_the_compose_file(clean_env):
    published = re.findall(r'"(\d+):1521"', (ROOT / "docker-compose.yml").read_text())
    assert len(published) == 1, "expected exactly one published Oracle port in docker-compose.yml"
    assert f":{published[0]}/" in Settings(_env_file=None).oracle_dsn


def test_every_embedding_provider_setting_has_a_factory_branch(monkeypatch):
    # sentence-transformers is an optional heavy dependency: stub it so the factory branch can run.
    stub = types.ModuleType("sentence_transformers")
    stub.SentenceTransformer = lambda *_args, **_kwargs: object()
    monkeypatch.setitem(sys.modules, "sentence_transformers", stub)

    names = get_args(Settings.model_fields["embedding_provider"].annotation)
    assert names, "embedding_provider is no longer a Literal of provider names"
    for name in names:
        settings = Settings(oracle_password="test", embedding_provider=name)
        assert isinstance(get_embedding_provider(settings), EmbeddingProvider), name


def test_tests_without_oracle_cannot_open_sockets():
    assert socket.socket.connect is not _ORIGINAL_CONNECT
    with pytest.raises(AssertionError, match="offline test opened a network connection"):
        socket.create_connection(("127.0.0.1", 9), timeout=1)
