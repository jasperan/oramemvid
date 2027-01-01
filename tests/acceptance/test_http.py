"""The same promises over HTTP, against a real server process.

Embeddings and card extraction come from a small stand-in for Ollama started by the test.
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from .support import MODES, cards_in, doc_uri, frame_ids, instant, profile_values, word_vector

pytestmark = pytest.mark.oracle


class _Ollama(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            answer = {"embeddings": [word_vector(text) for text in texts]}
        else:
            answer = {"response": json.dumps(cards_in(body["prompt"]))}
        payload = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def api(schema, tmp_path_factory):
    ollama = ThreadingHTTPServer(("127.0.0.1", 0), _Ollama)
    threading.Thread(target=ollama.serve_forever, daemon=True).start()
    port = _free_port()
    log = tmp_path_factory.mktemp("api") / "server.log"
    env = dict(
        os.environ,
        ORAMEMVID_ORACLE_DSN=schema.settings.oracle_dsn,
        ORAMEMVID_ORACLE_USER=schema.settings.oracle_user,
        ORAMEMVID_ORACLE_PASSWORD=schema.settings.oracle_password,
        ORAMEMVID_EMBEDDING_PROVIDER="ollama",
        ORAMEMVID_OLLAMA_URL=f"http://127.0.0.1:{ollama.server_port}",
        ORAMEMVID_CHUNK_SIZE="6",
        ORAMEMVID_CHUNK_OVERLAP="0",
    )
    with open(log, "w", encoding="utf-8") as output:
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "oramemvid.api:app", "--host", "127.0.0.1", "--port", str(port)],
            env=env, stdout=output, stderr=subprocess.STDOUT,
        )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60) as client:
            deadline = time.monotonic() + 120
            while True:
                try:
                    client.get("/health")
                    break
                except httpx.TransportError:
                    assert server.poll() is None and time.monotonic() < deadline, log.read_text()
                    time.sleep(0.3)
            yield client
    finally:
        server.terminate()
        server.wait(20)
        ollama.shutdown()


def _get(api, path, **params):
    response = api.get(path, params={k: v for k, v in params.items() if v is not None})
    assert response.status_code == 200, (path, params, response.text)
    return response.json()


def _put(api, uri, text, **extra):
    response = api.post("/ingest/text", json={"uri": uri, "text": text, **extra})
    assert response.status_code == 200, response.text
    return response.json()


def _view(api, ns, as_of=None):
    listed = _get(api, "/frames", limit=1000, as_of=as_of)
    found = {}
    for mode in MODES:
        rows = _get(api, "/search", query=ns, mode=mode, top_k=100, as_of=as_of)
        found[mode] = {(doc_uri(r["uri"]), r["content"]) for r in rows if r["uri"].startswith(ns)}
    return {
        "frames": {doc_uri(f["uri"]) for f in listed if f["uri"].startswith(ns)},
        **found,
        "cards": {(c["slot"], c["value"]) for c in _get(api, "/memory", entity=ns, as_of=as_of)},
        "profile": profile_values(_get(api, "/memory/profile", entity=ns, as_of=as_of)),
    }


@pytest.fixture
def story(api, ns):
    """Learn, change, delete. Returns the commit and the expected view after each step."""
    uri = f"{ns}://office"
    lisbon, porto = f"{ns} works at [{ns} city Lisbon]", f"{ns} works at [{ns} city Porto]"
    first = _put(api, uri, lisbon, extract_memories=True)
    second = _put(api, uri, porto, extract_memories=True)
    assert api.delete(f"/frames/{second['frame_ids'][0]}").json() == {"deleted": True}

    def view(text, city):
        texts = {(uri, text)} if text else set()
        known = {("city", city)} if city else set()
        return {
            "frames": {uri} if text else set(), **dict.fromkeys(MODES, texts),
            "cards": known, "profile": known,
        }

    steps = [
        (first["commit_seq"], view(lisbon, "Lisbon")),
        (second["commit_seq"], view(porto, "Porto")),
        (second["commit_seq"] + 1, view(None, None)),
    ]
    return uri, first, second, steps


def test_rewind_over_http(api, ns, story):
    _, _, _, steps = story
    assert _view(api, ns) == steps[-1][1]
    times = {c["commit_seq"]: instant(c["committed_at"]) for c in _get(api, "/timeline", limit=1000)}
    for seq, view in steps:
        assert _view(api, ns, seq) == view
        assert _view(api, ns, times[seq].isoformat()) == view
        madrid = times[seq].astimezone(timezone(timedelta(hours=1))).isoformat()
        assert _view(api, ns, madrid) == view


def test_mode_specific_search_routes_rewind_too(api, ns, story):
    seq = story[3][0][0]
    for path in ("/search/text", "/search/vector"):
        now = [r for r in _get(api, path, query=ns, top_k=100) if r["uri"].startswith(ns)]
        then = [r for r in _get(api, path, query=ns, top_k=100, as_of=seq) if r["uri"].startswith(ns)]
        assert (len(now), len(then)) == (0, 1), path


@pytest.mark.parametrize("bad", [
    "yesterday", "-1", "999999999999", "9" * 60, "1.5", "2026-13-01", "2026-01-01T25:00:00", "", "1 OR 1=1",
])
def test_a_bad_as_of_is_400_on_every_read(api, ns, story, bad):
    for path, params in [
        ("/frames", {}), ("/memory", {}), ("/memory/profile", {"entity": ns}),
        *(("/search", {"query": ns, "mode": mode}) for mode in MODES),
    ]:
        response = api.get(path, params={**params, "as_of": bad})
        assert response.status_code == 400, (path, params, response.status_code, response.text)


def test_an_unescaped_plus_is_never_read_as_another_time(api, ns, story):
    """A bare + in a query string arrives as a space."""
    seq, view = story[3][0]
    times = {c["commit_seq"]: instant(c["committed_at"]) for c in _get(api, "/timeline", limit=1000)}
    raw = times[seq].astimezone(timezone(timedelta(hours=1))).isoformat()
    response = api.get(f"/memory?entity={ns}&as_of={raw}")
    if response.status_code == 200:
        assert {(c["slot"], c["value"]) for c in response.json()} == view["cards"]
    else:
        assert response.status_code == 400


def test_timeline_routes(api, story):
    uri, first, second, steps = story
    seqs = [seq for seq, _ in steps]
    line = _get(api, "/timeline", since=seqs[0], until=seqs[-1])
    assert [c["commit_seq"] for c in line] == seqs
    assert _get(api, "/timeline", since=seqs[0], until=seqs[-1], reverse=True) == line[::-1]
    assert [c["commit_seq"] for c in _get(api, "/timeline", uri=uri)] == seqs
    newest = _get(api, "/timeline", limit=1, reverse=True)
    assert [c["commit_seq"] for c in newest] == seqs[-1:]
    history = _get(api, "/timeline/history", uri=uri)
    assert [(v["commit_seq"], v["op"]) for v in history] == list(zip(seqs, ["put", "put", "tombstone"], strict=True))

    changed = _get(api, "/timeline/diff", **{"from": seqs[0], "to": seqs[1]})
    assert changed["added"] == changed["removed"] == []
    assert [(s["old_frame_ids"], s["new_frame_ids"]) for s in changed["superseded"]] == [
        (first["frame_ids"], second["frame_ids"]),
    ]
    removed = _get(api, "/timeline/diff", **{"from": seqs[0], "to": seqs[2]})
    assert [frame_ids(entry) for entry in removed["removed"]] == [set(first["frame_ids"])]
    result = _get(api, "/timeline/verify")
    assert result["ok"] and result["first_error"] is None


def test_timeline_routes_reject_bad_points(api, story):
    seq = story[1]["commit_seq"]
    for path, params in [
        ("/timeline/diff", {"from": 10**12, "to": seq}),
        ("/timeline/diff", {"from": seq, "to": 10**12}),
        ("/timeline", {"since": "yesterday"}),
        ("/timeline", {"until": "2026-13-01"}),
    ]:
        response = api.get(path, params=params)
        assert response.status_code == 400, (path, params, response.status_code, response.text)


def test_delete_and_purge_routes(api, ns):
    uri, text = f"{ns}://secret", f"{ns} secret"
    frame_id = _put(api, uri, text)["frame_ids"][0]
    assert _get(api, f"/frames/{frame_id}")["status"] == "current"
    assert api.delete(f"/frames/{frame_id}").status_code == 200
    assert api.delete(f"/frames/{frame_id}").status_code == 404
    kept = _get(api, f"/frames/{frame_id}")
    assert (kept["status"], kept["content"]) == ("tombstoned", text)

    assert api.post(f"/frames/{frame_id}/purge").status_code == 200
    purged = _get(api, f"/frames/{frame_id}")
    assert purged["status"] == "purged"
    assert not purged["content"]
    assert purged["checksum"] == kept["checksum"]
    assert api.post("/frames/999999999/purge").status_code == 404
    assert _get(api, "/timeline/verify")["ok"]


def test_uploading_a_file_again_and_going_back(api, ns):
    name = f"{ns}.txt"

    def upload(text):
        response = api.post("/ingest/file", files={"file": (name, text.encode(), "text/plain")})
        assert response.status_code == 200, response.text
        return response.json()

    def current(as_of=None):
        rows = _get(api, "/search", query=ns, mode="text", top_k=100, as_of=as_of)
        return {r["content"] for r in rows}

    one, two = f"{ns} file one", f"{ns} file two"
    results = [upload(text) for text in (one, two, one)]
    assert not any(result["skipped"] for result in results)
    assert upload(one)["skipped"]
    assert current() == {one}
    assert [current(r["commit_seq"]) for r in results] == [{one}, {two}, {one}]


def test_version_1_response_fields_are_still_there(api, ns):
    result = _put(api, f"{ns}://v1", f"{ns} [{ns} city Lisbon]", extract_memories=True)
    assert {"uri", "total_frames", "frame_ids", "commit_seq", "superseded"} <= set(result)
    frame_id = result["frame_ids"][0]
    frame = _get(api, f"/frames/{frame_id}")
    listed = _get(api, "/frames", limit=1000)[-1]
    hit = _get(api, "/search", query=ns, mode="text")[0]
    v1_list = {"frame_id", "uri", "title", "content_hash", "encoding", "doc_id", "created_at"}
    added = {"commit_seq", "op", "supersedes", "superseded_by", "checksum", "status"}
    assert v1_list | {"content", "tags"} | added <= set(frame)
    assert v1_list | added <= set(listed)
    assert {"frame_id", "uri", "title", "content", "content_hash", "created_at", "score"} <= set(hit)
    card = _get(api, "/memory", entity=ns)[0]
    assert {
        "card_id", "entity", "slot", "value", "kind", "source_frame_id", "confidence", "created_at", "expires_at",
    } <= set(card)
    assert _get(api, f"/memory/{card['card_id']}")["value"] == "Lisbon"
    assert {"frame_count", "card_count", "document_count"} <= set(_get(api, "/stats"))
    assert {"entity", "total_cards", "expired_cards", "slots", "sources"} <= set(
        _get(api, "/memory/profile", entity=ns)
    )
