import pytest

from oramemvid.mcp_server import create_server
from oramemvid.search import parse_tag_filters


@pytest.fixture
def server():
    return create_server()


@pytest.mark.asyncio
async def test_server_registers_expected_tools(server):
    tools = {
        t.name: t.description for t in await server.list_tools()
    }
    for expected in (
        "ingest_text", "search", "remember", "recall_entity",
        "list_memory_cards", "get_memory_card", "list_frames",
        "get_frame", "delete_expired_cards", "health",
        "timeline", "frame_history", "memory_diff", "verify_timeline",
    ):
        assert expected in tools, f"missing tool {expected}"
    assert "what does the system know about X" in tools["recall_entity"]


@pytest.mark.asyncio
async def test_agents_can_rewind_but_never_purge(server):
    tools = {t.name: t for t in await server.list_tools()}
    assert not [name for name in tools if "purge" in name]
    for name in ("search", "recall_entity", "list_frames", "list_memory_cards"):
        assert "as_of" in tools[name].input_schema["properties"], name
        assert "as_of" in tools[name].description, name


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "arguments", "function"),
    [
        ("search", {"query": "x"}, "search_hybrid"),
        ("search", {"query": "x", "mode": "text"}, "search_text"),
        ("search", {"query": "x", "mode": "vector"}, "search_vector"),
        ("recall_entity", {"entity": "x"}, "get_entity_profile"),
        ("list_frames", {}, "list_frames"),
        ("list_memory_cards", {}, "list_memory_cards"),
    ],
)
async def test_as_of_reaches_the_core(monkeypatch, server, tool, arguments, function):
    import oramemvid.mcp_server as mcp_module

    seen = []

    def fake(*_args, **kwargs):
        seen.append(kwargs["as_of"])
        return {} if tool == "recall_entity" else []

    monkeypatch.setattr(mcp_module, "_run", lambda callback: callback(None))
    monkeypatch.setattr(mcp_module, "_provider", object())
    monkeypatch.setattr(mcp_module, function, fake)
    for as_of in (7, "2026-05-03", None):
        await server.call_tool(tool, {**arguments, "as_of": as_of})
    assert seen == [7, "2026-05-03", None]


@pytest.mark.asyncio
async def test_tool_errors_name_the_problem(monkeypatch, server):
    import oracledb
    from mcp.server.mcpserver.exceptions import ToolError
    from oracledb.errors import _Error

    import oramemvid.mcp_server as mcp_module

    class DownPool:
        def acquire(self):
            raise oracledb.OperationalError(
                _Error("DPY-6005: cannot connect to database."))

    monkeypatch.setattr(mcp_module, "get_pool", lambda _settings: DownPool())
    with pytest.raises(ToolError, match="Oracle Database is unavailable: DPY-6005"):
        await server.call_tool("timeline", {})

    monkeypatch.setattr(mcp_module, "_run", lambda callback: callback(None))
    monkeypatch.setattr(mcp_module, "get_history", lambda _conn, _uri: [])
    with pytest.raises(ToolError, match="Nothing was ever stored at uri 'notes://nope'"):
        await server.call_tool("frame_history", {"uri": "notes://nope"})


@pytest.mark.asyncio
async def test_search_tool_requires_valid_mode(server):
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="Invalid search mode"):
        await server.call_tool("search", {"query": "x", "mode": "bogus"})


def test_parse_tags_accepts_list_and_comma_strings():
    assert parse_tag_filters(["topic=oracle", "lang=python"]) == {
        "topic": "oracle", "lang": "python",
    }
    assert parse_tag_filters(["topic=oracle,lang=python"]) == {
        "topic": "oracle", "lang": "python",
    }
    assert parse_tag_filters(None) is None
    assert parse_tag_filters([]) is None


def test_parse_tags_rejects_malformed():
    with pytest.raises(ValueError, match="key=value"):
        parse_tag_filters(["naked"])


def test_server_starts_and_explains_when_the_database_is_down(tmp_path):
    """An agent must get a reason from the tool, not a closed connection."""
    import asyncio
    import os
    import sys

    from mcp import ClientSession, StdioServerParameters, stdio_client

    params = StdioServerParameters(
        command=sys.executable, args=["-m", "oramemvid.mcp_server"], cwd=tmp_path,
        env={**os.environ, "ORAMEMVID_ORACLE_DSN": "127.0.0.1:1/NOPE", "ORAMEMVID_ORACLE_PASSWORD": "x"},
    )

    async def run():
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("timeline", {})
            assert result.is_error
            assert "Oracle Database is unavailable" in result.content[0].text

    asyncio.run(run())


# --- Live-Oracle end-to-end MCP tool tests ---


@pytest.mark.asyncio
async def test_ingest_search_remember_recall_roundtrip(db_conn, server):
    """Full agent flow over the MCP surface: ingest -> search -> remember ->
    recall_entity -> delete_expired_cards."""
    from unittest.mock import patch

    from oramemvid.embeddings import OllamaEmbedding
    from oramemvid.mcp_server import _run

    # Route MCP DB calls through the fixture connection so tests share the
    # same transaction semantics as the rest of the suite.
    original_run = _run
    import oramemvid.mcp_server as mcp_module

    def fake_run(callback):
        return callback(db_conn)

    mcp_module._run = fake_run
    mcp_module._provider = None

    # Use a deterministic embedding so search returns consistent results.
    provider = OllamaEmbedding(ollama_url="http://localhost:11434", model="nomic-embed-text")
    mcp_module._provider = provider
    with patch.object(provider, "embed", return_value=[0.1] * 384):
        try:
            result = await server.call_tool("ingest_text", {
                "text": "MCP lets agents talk to memory backends natively mcpunique1.",
                "uri": "test://mcp/unique-1",
            })
            assert not result.is_error, result.content
            import json

            payload = json.loads(result.content[0].text)
            assert payload["total_frames"] >= 1

            search_result = await server.call_tool("search", {
                "query": "MCP memory", "mode": "text", "top_k": 5,
            })
            assert not search_result.is_error
            frames = json.loads(search_result.content[0].text)
            assert len(frames) >= 1

            remember_result = await server.call_tool("remember", {
                "entity": "MCP", "slot": "protocol", "value": "Model Context Protocol",
                "kind": "Fact", "confidence": 0.99,
            })
            assert not remember_result.is_error
            json.loads(remember_result.content[0].text)["card_id"]

            recall_result = await server.call_tool("recall_entity", {
                "entity": "MCP",
            })
            assert not recall_result.is_error
            profile = json.loads(recall_result.content[0].text)
            assert profile["entity"] == "MCP"
            assert profile["total_cards"] >= 1
            assert profile["slots"][0]["slot"] == "protocol"

            cleanup_result = await server.call_tool("delete_expired_cards", {})
            assert not cleanup_result.is_error
        finally:
            mcp_module._run = original_run
            mcp_module._provider = None


@pytest.mark.asyncio
async def test_health_tool_reports_connected(db_conn, server):
    import oramemvid.mcp_server as mcp_module

    original_run = mcp_module._run
    mcp_module._run = lambda callback: callback(db_conn)
    try:
        result = await server.call_tool("health", {})
        assert not result.is_error
        import json

        payload = json.loads(result.content[0].text)
        assert payload["status"] == "ok"
        assert payload["database"] == "connected"
        assert "capabilities" in payload
    finally:
        mcp_module._run = original_run
