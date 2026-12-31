"""One agent, one fact that is learned, changed and deleted, and every rewind of it."""

from datetime import timedelta

import pytest

from oramemvid.db import OnnxModelLoadError, init_schema
from oramemvid.embeddings import get_embedding_provider
from oramemvid.entity_profile import get_entity_profile
from oramemvid.frames import delete_frame, get_frame
from oramemvid.ingest import ingest_text
from oramemvid.memory_cards import create_memory_card, delete_memory_card
from oramemvid.timeline import verify

from .conftest import throwaway_schema
from .support import (
    MODES, WordEmbedding, cards, committed_at, expected, found, head, profile_values, stored,
)

pytestmark = pytest.mark.oracle


@pytest.fixture(params=["python_vectors", "in_database_vectors"])
def agent(request, schema, settings):
    if request.param == "python_vectors":
        with schema.connect() as conn:
            yield conn, WordEmbedding()
        return
    with throwaway_schema(settings, embedding_provider="oracle_onnx") as onnx:
        with onnx.connect() as conn:
            try:
                init_schema(conn, onnx.settings)
            except OnnxModelLoadError as exc:
                pytest.skip(f"Oracle ONNX bootstrap unavailable: {exc}")
            yield conn, get_embedding_provider(onnx.settings)


def test_every_rewind_returns_what_the_agent_knew_then(agent, ns):
    conn, provider = agent
    office, lunch = f"{ns}://ada/office", f"{ns}://ada/lunch"
    lisbon = f"{ns} Ada works from the Lisbon office"
    porto = f"{ns} Ada works from the Porto office"
    noodles = f"{ns} Ada eats noodles for lunch"
    moments = []

    def remember(docs, known):
        moments.append((head(conn), docs, known))

    first = ingest_text(conn, lisbon, office, provider)
    remember({office: [lisbon]}, set())

    lisbon_card = create_memory_card(conn, ns, "office", "Lisbon", "Fact")
    remember({office: [lisbon]}, {("office", "Lisbon")})

    ingest_text(conn, noodles, lunch, provider)
    remember({office: [lisbon], lunch: [noodles]}, {("office", "Lisbon")})

    second = ingest_text(conn, porto, office, provider)
    remember({office: [porto], lunch: [noodles]}, {("office", "Lisbon")})

    assert delete_memory_card(conn, lisbon_card)
    remember({office: [porto], lunch: [noodles]}, set())

    porto_card = create_memory_card(conn, ns, "office", "Porto", "Fact")
    remember({office: [porto], lunch: [noodles]}, {("office", "Porto")})

    assert delete_frame(conn, second["frame_ids"][0])
    remember({lunch: [noodles]}, {("office", "Porto")})

    assert delete_memory_card(conn, porto_card)
    remember({lunch: [noodles]}, set())

    assert len({seq for seq, _, _ in moments}) == len(moments), "every event is its own commit"

    def check(as_of, docs, known):
        assert stored(conn, ns, as_of) == expected(docs)
        contents = {(uri, chunk) for uri, chunks in docs.items() for chunk in chunks}
        for mode in MODES:
            assert set(found(conn, mode, ns, provider, ns, as_of=as_of)) == contents, mode
        about_the_office = {(uri, text) for uri, text in contents if "office" in text}
        assert set(found(conn, "text", f"{ns} office", provider, ns, as_of=as_of)) == about_the_office
        assert cards(conn, ns, as_of) == known
        assert profile_values(get_entity_profile(conn, ns, as_of=as_of)) == known

    check(None, *moments[-1][1:])
    for seq, docs, known in moments:
        check(seq, docs, known)
        when = committed_at(conn, seq)
        check(when.isoformat(), docs, known)
        check((when + timedelta(microseconds=1)).isoformat(), docs, known)

    assert get_frame(conn, first["frame_ids"][0])["content"] == lisbon
    assert verify(conn)["ok"]
