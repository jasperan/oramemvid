"""Memory cards and profiles: append-only, with deletion and expiry judged at the asked time."""

import time
from datetime import timedelta

import pytest

from oramemvid.entity_profile import get_entity_profile
from oramemvid.frames import delete_frame
from oramemvid.ingest import ingest_text
from oramemvid.memory_cards import (
    count_memory_cards, create_memory_card, delete_expired_cards, delete_memory_card,
    get_memory_card, list_memory_cards,
)
from oramemvid.timeline import verify

from .support import (
    MODES, BracketLLM, cards, committed_at, db_now, found, head, profile_values, stored,
)

pytestmark = pytest.mark.oracle


def _expiring(conn, entity, slot, value, delay):
    expires_at = db_now(conn) + timedelta(seconds=delay)
    create_memory_card(conn, entity, slot, value, "Fact", expires_at=expires_at.replace(tzinfo=None))
    return expires_at


def test_card_events_are_commits(conn, ns):
    start = head(conn)
    card_id = create_memory_card(conn, ns, "city", "Madrid", "Fact")
    assert head(conn) == start + 1
    assert delete_memory_card(conn, card_id)
    assert head(conn) == start + 2
    assert not delete_memory_card(conn, card_id)
    assert not delete_memory_card(conn, 10**15)
    assert head(conn) == start + 2

    assert cards(conn, ns, start) == set()
    assert cards(conn, ns, start + 1) == {("city", "Madrid")}
    assert cards(conn, ns, start + 2) == cards(conn, ns) == set()
    assert [count_memory_cards(conn, entity=ns, as_of=start + n) for n in range(3)] == [0, 1, 0]
    gone = get_memory_card(conn, card_id)
    assert gone is None or gone.get("status") not in (None, "current")
    assert verify(conn)["ok"]


def test_expiry_is_judged_at_the_commit_time(conn, ns):
    expires_at = _expiring(conn, ns, "desk", "12", 2)
    alive = head(conn)
    time.sleep(max(0.0, (expires_at - db_now(conn)).total_seconds()) + 0.2)
    create_memory_card(conn, ns, "city", "Madrid", "Fact")
    later = head(conn)

    assert cards(conn, ns, alive) == {("desk", "12")}
    assert cards(conn, ns, later) == cards(conn, ns) == {("city", "Madrid")}
    assert cards(conn, ns, later, include_expired=True) == {("desk", "12"), ("city", "Madrid")}
    then, now = (get_entity_profile(conn, ns, as_of=seq) for seq in (alive, later))
    assert (profile_values(then), then["total_cards"], then["expired_cards"]) == ({("desk", "12")}, 1, 0)
    assert (profile_values(now), now["total_cards"], now["expired_cards"]) == ({("city", "Madrid")}, 1, 1)


def test_expiry_is_judged_at_the_asked_instant_not_at_the_last_commit(conn, ns):
    """No commit happens between the expiry and the asked time."""
    expires_at = _expiring(conn, ns, "desk", "12", 1)
    seq = head(conn)
    time.sleep(2)
    just_before = (expires_at - timedelta(milliseconds=1)).isoformat()
    just_after = (expires_at + timedelta(milliseconds=1)).isoformat()
    assert cards(conn, ns, just_before) == {("desk", "12")}
    assert cards(conn, ns, just_after) == set()
    assert profile_values(get_entity_profile(conn, ns, as_of=just_after)) == set()
    assert get_entity_profile(conn, ns, as_of=just_after)["expired_cards"] == 1
    assert cards(conn, ns, seq) == {("desk", "12")}


@pytest.mark.parametrize("zone", ["-11:00", "Asia/Tokyo"])
def test_the_session_time_zone_does_not_move_expiry(schema, conn, ns, zone):
    _expiring(conn, ns, "past", "gone", -1800)
    _expiring(conn, ns, "future", "here", 1800)
    seq = head(conn)
    with schema.connect() as other:
        cursor = other.cursor()
        cursor.execute(f"ALTER SESSION SET TIME_ZONE = '{zone}'")
        try:
            assert cards(other, ns) == {("future", "here")}
            assert cards(other, ns, seq) == {("future", "here")}
            assert cards(other, ns, committed_at(other, seq).isoformat()) == {("future", "here")}
        finally:
            cursor.execute("ALTER SESSION SET TIME_ZONE = '+00:00'")


def test_sweeping_expired_cards_keeps_them_in_the_past(conn, ns):
    expires_at = _expiring(conn, ns, "desk", "12", 1)
    alive = head(conn)
    time.sleep(max(0.0, (expires_at - db_now(conn)).total_seconds()) + 0.2)
    create_memory_card(conn, ns, "city", "Madrid", "Fact")
    expired = head(conn)
    assert delete_expired_cards(conn) >= 1
    swept = head(conn)
    assert swept == expired + 1
    assert delete_expired_cards(conn) == 0
    assert head(conn) == swept

    assert cards(conn, ns, alive) == {("desk", "12")}
    assert cards(conn, ns, expired, include_expired=True) == {("desk", "12"), ("city", "Madrid")}
    assert cards(conn, ns, include_expired=True) == {("city", "Madrid")}
    assert get_entity_profile(conn, ns)["expired_cards"] == 0


def test_an_ingest_and_its_cards_are_one_commit(conn, provider, ns):
    start = head(conn)
    result = ingest_text(conn, f"[{ns} city Lisbon]", f"{ns}://a", provider, llm=BracketLLM())
    assert result["commit_seq"] == head(conn) == start + 1
    assert cards(conn, ns, start + 1) == {("city", "Lisbon")}
    ingest_text(conn, f"[{ns} city Lisbon]", f"{ns}://a", provider, llm=BracketLLM())
    assert head(conn) == start + 1
    assert len(list_memory_cards(conn, entity=ns)) == 1


def test_deleting_a_frame_takes_its_cards_with_it(conn, provider, ns):
    result = ingest_text(conn, f"[{ns} city Lisbon]", f"{ns}://a", provider, llm=BracketLLM())
    create_memory_card(conn, ns, "team", "red", "Fact")
    seq = head(conn)
    assert delete_frame(conn, result["frame_ids"][0])
    assert cards(conn, ns) == {("team", "red")}
    assert cards(conn, ns, seq) == {("team", "red"), ("city", "Lisbon")}
    profile = get_entity_profile(conn, ns, as_of=seq)
    assert {s["uri"] for s in profile["sources"]} == {f"{ns}://a"}


def test_a_replaced_fact_does_not_contradict_the_new_one(conn, provider, ns):
    """The contract does not name this case. Replaced as a whole is read to include the cards."""
    old = ingest_text(conn, f"[{ns} city Lisbon]", f"{ns}://a", provider, llm=BracketLLM())
    ingest_text(conn, f"[{ns} city Porto]", f"{ns}://a", provider, llm=BracketLLM())
    profile = get_entity_profile(conn, ns)
    assert profile_values(profile) == {("city", "Porto")}
    assert not profile["slots"][0]["contradiction"]
    assert profile_values(get_entity_profile(conn, ns, as_of=old["commit_seq"])) == {("city", "Lisbon")}


def test_entity_filters_use_the_cards_of_that_time(conn, provider, ns):
    result = ingest_text(conn, f"{ns} plain", f"{ns}://a", provider)
    bare = result["commit_seq"]
    card_id = create_memory_card(conn, ns, "city", "Lisbon", "Goal", source_frame_id=result["frame_ids"][0])
    tagged = head(conn)
    delete_memory_card(conn, card_id)
    for mode in MODES:
        def hits(as_of, mode=mode, **filters):
            return len(found(conn, mode, ns, provider, ns, as_of=as_of, **filters))
        assert [hits(seq, entity=ns) for seq in (bare, tagged, None)] == [0, 1, 0], mode
        assert [hits(seq, kind="Goal") for seq in (bare, tagged, None)] == [0, 1, 0], mode
    assert len(stored(conn, ns)) == 1


def test_paging_through_a_past_list(conn, ns):
    for n in range(7):
        last = create_memory_card(conn, ns, "slot", f"v{n}", "Fact")
    seq = head(conn)
    delete_memory_card(conn, last)
    pages = [list_memory_cards(conn, entity=ns, limit=3, offset=o, as_of=seq) for o in (0, 3, 6)]
    assert [card["value"] for page in pages for card in page] == [f"v{n}" for n in range(7)]
    assert len(list_memory_cards(conn, entity=ns)) == 6
