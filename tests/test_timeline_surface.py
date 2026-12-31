"""The timeline through its two public surfaces, HTTP and MCP over stdio, on a real database.

Memory is append-only, so every test writes under a URI of its own.
"""

import asyncio
import json
import os
import sys
import uuid

import pytest
from httpx import ASGITransport, AsyncClient

from oramemvid.api import app
from oramemvid.memory_cards import create_memory_card, delete_memory_card

pytestmark = pytest.mark.oracle


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
def token():
    return f"t{uuid.uuid4().hex[:12]}"


async def _ingest(client, uri, text):
    response = await client.post("/ingest/text", json={"text": text, "uri": uri})
    assert response.status_code == 200, response.text
    return response.json()


async def _get(client, path, status=200, **params):
    response = await client.get(path, params=params)
    assert response.status_code == status, response.text
    return response.json()


async def test_a_replaced_text_is_found_only_in_the_earlier_view(client, token):
    uri = f"notes://{token}"
    old = await _ingest(client, uri, f"{token} deploys to ashburn")
    new = await _ingest(client, uri, f"{token} deploys to frankfurt")
    assert new["superseded"] == 1
    assert new["commit_seq"] > old["commit_seq"]

    for mode in ("text", "vector", "hybrid"):
        search = {"query": f"{token} deploys", "mode": mode, "top_k": 100}
        now = {f["frame_id"] for f in await _get(client, "/search", **search)}
        then = {f["frame_id"] for f in await _get(client, "/search", **search, as_of=old["commit_seq"])}
        assert new["frame_ids"][0] in now and old["frame_ids"][0] not in now, mode
        assert old["frame_ids"][0] in then and new["frame_ids"][0] not in then, mode

    replaced = await _get(client, f"/frames/{old['frame_ids'][0]}")
    assert replaced["status"] == "superseded"
    assert replaced["superseded_by"] == new["frame_ids"][0]
    assert replaced["content"] == f"{token} deploys to ashburn"


async def test_the_same_text_again_changes_nothing(client, token):
    first = await _ingest(client, f"notes://{token}", f"{token} stays")
    again = await _ingest(client, f"notes://{token}", f"{token} stays")
    assert again["frame_ids"] == first["frame_ids"]
    assert again["superseded"] == 0
    assert len(await _get(client, "/timeline/history", uri=f"notes://{token}")) == 1


async def test_timeline_history_and_diff_tell_the_same_story(client, token):
    uri = f"notes://{token}"
    old = await _ingest(client, uri, f"{token} one")
    new = await _ingest(client, uri, f"{token} two")
    assert (await client.delete(f"/frames/{new['frame_ids'][0]}")).json() == {"deleted": True}

    commits = await _get(client, "/timeline", uri=uri)
    seqs = [c["commit_seq"] for c in commits]
    assert seqs[:2] == [old["commit_seq"], new["commit_seq"]]
    assert seqs == sorted(seqs) and len(seqs) == 3
    assert [f["op"] for c in commits for f in c["frames"]] == ["put", "put", "tombstone"]

    newest_first = await _get(client, "/timeline", uri=uri, reverse=True, limit=1)
    assert [c["commit_seq"] for c in newest_first] == [seqs[-1]]
    middle = await _get(client, "/timeline", uri=uri, since=seqs[1], until=seqs[1])
    assert [c["commit_seq"] for c in middle] == [seqs[1]]

    history = await _get(client, "/timeline/history", uri=uri)
    assert [(v["commit_seq"], v["op"]) for v in history] == list(zip(seqs, ["put", "put", "tombstone"]))

    replaced = await _get(client, "/timeline/diff", **{"from": seqs[0], "to": seqs[1]})
    assert [s for s in replaced["superseded"] if s["uri"] == uri] == [
        {"uri": uri, "old_frame_ids": old["frame_ids"], "new_frame_ids": new["frame_ids"]},
    ]
    removed = await _get(client, "/timeline/diff", **{"from": seqs[1], "to": seqs[2]})
    assert uri in json.dumps(removed["removed"])


async def test_purge_erases_the_text_everywhere_and_still_verifies(client, token):
    stored = await _ingest(client, f"notes://{token}", f"{token} secret")
    frame_id = stored["frame_ids"][0]
    before = await _get(client, f"/frames/{frame_id}")

    assert (await client.post(f"/frames/{frame_id}/purge")).json() == {"purged": True}
    after = await _get(client, f"/frames/{frame_id}")
    assert (after["status"], after["content"]) == ("purged", None)
    assert after["checksum"] == before["checksum"]
    assert await _get(client, "/search", query=token, mode="text", as_of=stored["commit_seq"]) == []

    for path in (f"/frames/{frame_id}/purge", f"/memory/extract/{frame_id}"):
        response = await client.post(path)
        assert response.status_code == 410, path
        assert "was purged" in response.json()["detail"]

    report = await _get(client, "/timeline/verify")
    assert report["ok"] is True, report
    assert report["purged"] >= 1


async def test_a_deleted_card_is_recalled_in_the_earlier_view(client, db_conn, token):
    card_id = create_memory_card(db_conn, entity=token, slot="region", value="ashburn", kind="Fact")
    seq = (await _get(client, "/timeline", reverse=True, limit=1))[0]["commit_seq"]
    assert delete_memory_card(db_conn, card_id)

    assert await _get(client, "/memory", entity=token) == []
    assert [c["card_id"] for c in await _get(client, "/memory", entity=token, as_of=seq)] == [card_id]
    assert (await _get(client, "/memory/profile", entity=token))["slots"] == []
    then = await _get(client, "/memory/profile", entity=token, as_of=seq)
    assert then["slots"][0]["values"][0]["value"] == "ashburn"


@pytest.mark.parametrize("as_of", ["yesterday", "999999999", "-1", "2026-13-01"])
async def test_a_bad_as_of_is_400_and_quotes_the_value(client, as_of):
    for path, params in (
        ("/search", {"query": "x"}), ("/frames", {}), ("/memory", {}), ("/memory/profile", {"entity": "x"}),
    ):
        assert as_of in (await _get(client, path, status=400, **params, as_of=as_of))["detail"], path
    assert as_of in (await _get(client, "/timeline/diff", status=400, **{"from": as_of, "to": 1}))["detail"]


async def test_timeline_bounds_may_lie_past_the_end_but_must_be_points_in_time(client):
    assert await _get(client, "/timeline", since="999999999") == []
    for bad in ("yesterday", "-1"):
        assert bad in (await _get(client, "/timeline", status=400, since=bad))["detail"]


async def test_unknown_uri_and_frame_are_404(client, token):
    assert token in (await _get(client, "/timeline/history", status=404, uri=token))["detail"]
    for method, path in (("GET", ""), ("DELETE", ""), ("POST", "/purge")):
        response = await client.request(method, f"/frames/999999999{path}")
        assert (response.status_code, response.json()) == (404, {"detail": "Frame not found"}), method


def test_an_agent_can_rewind_over_stdio(settings, token):
    from mcp import ClientSession, StdioServerParameters, stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "oramemvid.mcp_server"],
        env={
            **os.environ,
            "ORAMEMVID_ORACLE_DSN": settings.oracle_dsn,
            "ORAMEMVID_ORACLE_USER": settings.oracle_user,
            "ORAMEMVID_ORACLE_PASSWORD": settings.oracle_password,
            "ORAMEMVID_EMBEDDING_PROVIDER": settings.embedding_provider,
        },
    )
    uri = f"notes://{token}"

    async def run():
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()

            async def call(tool, **arguments):
                result = await session.call_tool(tool, arguments)
                assert not result.is_error, result.content
                if result.structured_content is not None:
                    return result.structured_content["result"]
                return json.loads(result.content[0].text)

            async def error(tool, **arguments):
                result = await session.call_tool(tool, arguments)
                assert result.is_error, result.content
                return result.content[0].text

            old = await call("ingest_text", text=f"{token} deploys to ashburn", uri=uri)
            await call("remember", entity=token, slot="region", value="ashburn")
            then = (await call("timeline", reverse=True, limit=1))[0]["commit_seq"]
            new = await call("ingest_text", text=f"{token} deploys to frankfurt", uri=uri)
            await call("remember", entity=token, slot="region", value="frankfurt")

            for mode in ("text", "vector", "hybrid"):
                query = {"query": f"{token} deploys", "mode": mode, "top_k": 100}
                now_ids = {f["frame_id"] for f in await call("search", **query)}
                then_ids = {f["frame_id"] for f in await call("search", **query, as_of=then)}
                assert new["frame_ids"][0] in now_ids and old["frame_ids"][0] not in now_ids, mode
                assert old["frame_ids"][0] in then_ids and new["frame_ids"][0] not in then_ids, mode

            assert (await call("recall_entity", entity=token))["total_cards"] == 2
            assert (await call("recall_entity", entity=token, as_of=then))["total_cards"] == 1
            assert len(await call("list_memory_cards", entity=token, as_of=str(then))) == 1
            frames = await call("list_frames", limit=1000, as_of=then)
            assert uri in {f["uri"] for f in frames}

            assert [v["frame_ids"] for v in await call("frame_history", uri=uri)] == [
                old["frame_ids"], new["frame_ids"],
            ]
            changed = await call("memory_diff", from_seq=then, to_seq=new["commit_seq"])
            assert uri in {s["uri"] for s in changed["superseded"]}
            assert (await call("verify_timeline"))["ok"] is True

            assert "yesterday" in await error("search", query=token, as_of="yesterday")
            assert "999999999" in await error("memory_diff", from_seq=1, to_seq=999999999)
            assert f"{uri}/nope" in await error("frame_history", uri=f"{uri}/nope")

    asyncio.run(run())
