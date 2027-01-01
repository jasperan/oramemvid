"""HTTP contract of the timeline routes and of `as_of`, with the core replaced by fakes."""

import httpx
import oracledb
import pytest
from httpx import ASGITransport, AsyncClient
from oracledb.errors import _Error

from oramemvid import api
from oramemvid.errors import LLMReplyError


@pytest.fixture
def conn(monkeypatch):
    conn = object()
    monkeypatch.setattr(api, "_get_conn", lambda: conn)
    monkeypatch.setattr(api, "_release_conn", lambda _conn: None)
    return conn


@pytest.fixture
async def client():
    transport = ASGITransport(app=api.app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _record(monkeypatch, name, result):
    calls = []

    def fake(_conn, *args, **kwargs):
        calls.append((args, kwargs))
        return result

    monkeypatch.setattr(api, name, fake)
    return calls


@pytest.mark.parametrize(
    ("path", "params", "function"),
    [
        ("/search", {"query": "x"}, "search_hybrid"),
        ("/search", {"query": "x", "mode": "text"}, "search_text"),
        ("/search", {"query": "x", "mode": "vector"}, "search_vector"),
        ("/search/text", {"query": "x"}, "search_text"),
        ("/search/vector", {"query": "x"}, "search_vector"),
        ("/frames", {}, "list_frames"),
        ("/memory", {}, "list_memory_cards"),
        ("/memory/profile", {"entity": "x"}, "get_entity_profile"),
    ],
)
async def test_every_read_passes_as_of_and_rejects_a_bad_one(
    monkeypatch, conn, client, path, params, function,
):
    calls = _record(monkeypatch, function, [])
    assert (await client.get(path, params=params)).status_code == 200
    assert calls[-1][1]["as_of"] is None
    assert (await client.get(path, params={**params, "as_of": "7"})).status_code == 200
    assert calls[-1][1]["as_of"] == "7"

    def reject(*_args, **_kwargs):
        raise ValueError("Commit 99 does not exist")

    monkeypatch.setattr(api, function, reject)
    response = await client.get(path, params={**params, "as_of": "99"})
    assert response.status_code == 400
    assert response.json() == {"detail": "Commit 99 does not exist"}


async def test_timeline_passes_its_range(monkeypatch, conn, client):
    calls = _record(monkeypatch, "get_timeline", [])
    response = await client.get("/timeline", params={
        "since": "2", "until": "2026-05-03", "uri": "notes://a", "limit": 5, "reverse": True,
    })
    assert response.status_code == 200
    assert calls == [((), {
        "since": "2", "until": "2026-05-03", "uri": "notes://a", "limit": 5, "reverse": True,
    })]
    assert (await client.get("/timeline", params={"limit": 0})).status_code == 422


async def test_diff_needs_both_ends(monkeypatch, conn, client):
    calls = _record(monkeypatch, "diff", {"added": []})
    assert (await client.get("/timeline/diff", params={"from": "2", "to": "5"})).status_code == 200
    assert calls == [(("2", "5"), {})]
    missing = await client.get("/timeline/diff", params={"from": "2"})
    assert missing.status_code == 422
    assert missing.json()["detail"][0]["loc"] == ["query", "to"]


async def test_history_of_an_unknown_uri_is_404_and_names_it(monkeypatch, conn, client):
    _record(monkeypatch, "get_history", [])
    response = await client.get("/timeline/history", params={"uri": "notes://nope"})
    assert response.status_code == 404
    assert "notes://nope" in response.json()["detail"]


async def test_purged_payload_is_410(monkeypatch, conn, client):
    _record(monkeypatch, "get_frame", {"frame_id": 5, "op": "put", "status": "purged"})
    monkeypatch.setattr(api, "create_cards_from_llm", lambda *_: pytest.fail("extracted from nothing"))

    assert (await client.get("/frames/5")).json()["status"] == "purged"
    for path in ("/frames/5/purge", "/memory/extract/5"):
        response = await client.post(path)
        assert response.status_code == 410, path
        assert "Frame 5 was purged" in response.json()["detail"]


async def test_a_frame_that_is_not_current_cannot_back_new_cards(monkeypatch, conn, client):
    monkeypatch.setattr(api, "create_cards_from_llm", lambda *_: pytest.fail("asked the LLM"))
    _record(monkeypatch, "get_frame", {"frame_id": 4, "op": "put", "status": "superseded"})
    response = await client.post("/memory/extract/4")
    assert response.status_code == 409
    assert "Frame 4 is superseded" in response.json()["detail"]


async def test_a_tombstone_has_nothing_to_purge(monkeypatch, conn, client):
    _record(monkeypatch, "get_frame", {"frame_id": 9, "op": "tombstone", "status": "tombstoned"})
    response = await client.post("/frames/9/purge")
    assert response.status_code == 409
    assert "Frame 9 is a tombstone" in response.json()["detail"]


async def test_deleting_twice_says_the_frame_is_already_tombstoned(monkeypatch, conn, client):
    _record(monkeypatch, "delete_frame", False)
    _record(monkeypatch, "get_frame", {"frame_id": 5, "status": "tombstoned"})
    response = await client.delete("/frames/5")
    assert response.status_code == 404
    assert response.json() == {"detail": "Frame 5 is already tombstoned"}

    _record(monkeypatch, "get_frame", None)
    assert (await client.delete("/frames/5")).json() == {"detail": "Frame not found"}


def _raiser(message):
    def fail(*_args, **_kwargs):
        raise oracledb.DatabaseError(_Error(message))

    return fail


async def test_database_down_is_503_with_the_reason(monkeypatch, client):
    monkeypatch.setattr(api, "_get_conn", _raiser("DPY-6005: cannot connect to database."))
    response = await client.get("/timeline")
    assert response.status_code == 503
    assert "Oracle Database is unavailable: DPY-6005" in response.json()["detail"]


async def test_a_text_the_model_cannot_embed_is_422_and_says_what_to_change(monkeypatch, conn, client):
    monkeypatch.setattr(api, "ingest_text", _raiser(
        "ORA-54401: ONNX runtime error: Attempting to broadcast an axis by a dimension other than 1. 512 by 1464"
    ))
    response = await client.post("/ingest/text", json={"text": "x", "uri": "notes://a"})
    assert response.status_code == 422
    assert "Lower ORAMEMVID_CHUNK_SIZE" in response.json()["detail"]


async def test_ollama_down_is_503_and_is_not_blamed_on_the_database(monkeypatch, conn, client):
    def refuse(**_kwargs):
        raise httpx.ConnectError("[Errno 111] Connection refused")

    monkeypatch.setattr(api, "ingest_text", refuse)
    response = await client.post(
        "/ingest/text", json={"text": "x", "uri": "notes://a", "extract_memories": True},
    )
    assert response.status_code == 503
    assert "Ollama request failed: [Errno 111]" in response.json()["detail"]


async def test_a_model_reply_with_no_answer_is_502_and_names_the_limit(monkeypatch, conn, client):
    def no_answer(**_kwargs):
        raise LLMReplyError(
            "Muse-Glimmer used all 4096 tokens on reasoning and returned no answer."
        )

    monkeypatch.setattr(api, "ingest_text", no_answer)
    response = await client.post(
        "/ingest/text", json={"text": "x", "uri": "notes://a", "extract_memories": True},
    )
    assert response.status_code == 502
    assert "4096 tokens" in response.json()["detail"]


async def test_a_failed_statement_is_not_reported_as_an_outage(monkeypatch, conn, client):
    monkeypatch.setattr(api, "get_timeline", _raiser("ORA-00942: table or view does not exist"))
    with pytest.raises(oracledb.DatabaseError, match="ORA-00942"):
        await client.get("/timeline")


def test_no_route_erases_memory_without_saying_so():
    paths = api.app.openapi()["paths"]
    assert "Cannot be undone" in paths["/frames/{frame_id}/purge"]["post"]["description"]
    for path in ("/frames/{frame_id}", "/memory/{card_id}"):
        assert "as_of" in paths[path]["delete"]["description"]
