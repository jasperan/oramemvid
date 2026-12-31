"""top_k counts memories visible at the asked time, however many others match better."""

import pytest

from oramemvid.frames import delete_frame
from oramemvid.ingest import ingest_text

from .support import MODES, WordEmbedding, search

pytestmark = pytest.mark.oracle

CROWD = 150
KEPT = 5


@pytest.fixture(scope="module")
def crowd(schema):
    """Five plain facts, then one URI revised many times and many deleted notes, all closer to the query."""
    ns, provider = "crowdedtopk", WordEmbedding()
    query = f"{ns} harbour"
    with schema.connect() as conn:
        plain = {f"{ns}://plain/{n}": f"{ns} harbour note{n} " + "filler " * 12 for n in range(KEPT)}
        for uri, text in plain.items():
            early = ingest_text(conn, text, uri, provider)["commit_seq"]
        for n in range(CROWD):
            ingest_text(conn, f"{ns} harbour r{n}", f"{ns}://revised", provider)
        for n in range(CROWD // 3):
            result = ingest_text(conn, f"{ns} harbour d{n}", f"{ns}://deleted/{n}", provider)
            delete_frame(conn, result["frame_ids"][0])
        ingest_text(conn, f"{ns} moved inland", f"{ns}://revised", provider)
    return query, provider, set(plain), early


@pytest.mark.parametrize("mode", MODES)
def test_replaced_and_deleted_frames_do_not_take_places(conn, crowd, mode):
    query, provider, plain, _ = crowd
    rows = search(conn, mode, query, provider, top_k=KEPT)
    assert {r["uri"] for r in rows} == plain


@pytest.mark.parametrize("mode", MODES)
def test_later_frames_do_not_take_places_in_a_rewind(conn, crowd, mode):
    query, provider, plain, early = crowd
    rows = search(conn, mode, query, provider, top_k=KEPT, as_of=early)
    assert {r["uri"] for r in rows} == plain


@pytest.mark.parametrize("mode", MODES)
def test_the_version_current_in_the_middle_ranks_first(conn, crowd, mode):
    query, provider, _, early = crowd
    rows = search(conn, mode, query, provider, top_k=1, as_of=early + 70)
    assert [r["content"] for r in rows] == ["crowdedtopk harbour r69"]


@pytest.mark.parametrize("mode", MODES)
def test_top_k_is_filled_exactly(conn, crowd, mode):
    query, provider, _, early = crowd
    for top_k in (1, 3, KEPT):
        rows = search(conn, mode, query, provider, top_k=top_k, as_of=early)
        assert len(rows) == len({r["frame_id"] for r in rows}) == top_k
        scores = [r["score"] for r in rows]
        assert scores == sorted(scores, reverse=True)
