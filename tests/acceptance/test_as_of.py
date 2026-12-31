"""How a point in time is named, and what it resolves to."""

from datetime import datetime, timedelta, timezone

import pytest

from oramemvid.entity_profile import get_entity_profile
from oramemvid.frames import list_frames
from oramemvid.ingest import ingest_text
from oramemvid.memory_cards import list_memory_cards
from oramemvid.timeline import resolve_as_of

from .support import MODES, committed_at, expected, found, frames, head, search, stored

pytestmark = pytest.mark.oracle


@pytest.fixture
def two_versions(conn, provider, ns):
    uri = f"{ns}://fact"
    ingest_text(conn, f"{ns}earlier", "earlier://fact", provider)
    old = ingest_text(conn, f"{ns} old", uri, provider)["commit_seq"]
    new = ingest_text(conn, f"{ns} new", uri, provider)["commit_seq"]
    return uri, old, new


def test_ingest_reports_the_commit_it_made(conn, two_versions):
    _, old, new = two_versions
    assert new == old + 1 == head(conn)


def test_none_and_the_latest_commit_are_the_same_memory(conn, ns, two_versions):
    _, _, new = two_versions
    assert resolve_as_of(conn, new) == new
    assert stored(conn, ns, None) == stored(conn, ns, new)


def test_a_rewound_list_does_not_mention_what_came_later(conn, ns, two_versions):
    _, old, new = two_versions
    [then], [now] = frames(conn, ns, old), frames(conn, ns, new)
    assert (then["status"], then["superseded_by"]) == ("current", None)
    assert (now["status"], now["supersedes"]) == ("current", then["frame_id"])


def test_a_commit_number_may_arrive_as_text(conn, two_versions):
    _, old, _ = two_versions
    assert resolve_as_of(conn, str(old)) == old


def test_the_exact_commit_instant_includes_the_commit(conn, two_versions):
    _, old, new = two_versions
    for seq in (old, new):
        when = committed_at(conn, seq)
        assert resolve_as_of(conn, when.isoformat()) == seq
        assert resolve_as_of(conn, (when - timedelta(microseconds=1)).isoformat()) == seq - 1


def test_the_same_instant_in_any_time_zone_is_the_same_commit(conn, ns, two_versions):
    uri, old, _ = two_versions
    when = committed_at(conn, old)
    spellings = [when.replace(tzinfo=None).isoformat(), when.replace(tzinfo=None).isoformat() + "Z"]
    for minutes in (-720, -210, 60, 330, 840):
        spellings.append(when.astimezone(timezone(timedelta(minutes=minutes))).isoformat())
    for spelling in spellings:
        assert resolve_as_of(conn, spelling) == old, spelling
        assert stored(conn, ns, spelling) == expected({uri: [f"{ns} old"]}), spelling


@pytest.mark.parametrize("session_zone", ["-11:00", "Europe/Madrid", "Asia/Tokyo"])
def test_the_session_time_zone_does_not_move_the_answer(schema, conn, ns, two_versions, session_zone):
    uri, old, _ = two_versions
    when = committed_at(conn, old)
    with schema.connect() as other:
        cursor = other.cursor()
        cursor.execute(f"ALTER SESSION SET TIME_ZONE = '{session_zone}'")
        try:
            assert committed_at(other, old) == when
            assert resolve_as_of(other, when.isoformat()) == old
            assert stored(other, ns, when.isoformat()) == expected({uri: [f"{ns} old"]})
        finally:
            cursor.execute("ALTER SESSION SET TIME_ZONE = '+00:00'")


def test_commits_made_from_another_session_time_zone_keep_real_time(schema, conn, provider, ns):
    before = ingest_text(conn, f"{ns} one", f"{ns}://a", provider)["commit_seq"]
    with schema.connect() as other:
        cursor = other.cursor()
        cursor.execute("ALTER SESSION SET TIME_ZONE = 'Asia/Tokyo'")
        try:
            tokyo = ingest_text(other, f"{ns} two", f"{ns}://b", provider)["commit_seq"]
        finally:
            cursor.execute("ALTER SESSION SET TIME_ZONE = '+00:00'")
    after = ingest_text(conn, f"{ns} three", f"{ns}://c", provider)["commit_seq"]
    first, middle, last = (committed_at(conn, seq) for seq in (before, tokyo, after))
    assert first <= middle <= last
    assert abs(datetime.now(timezone.utc) - middle) < timedelta(minutes=5)


@pytest.mark.parametrize("bad", [
    -1, 10**12, 10**60, "", "  ", "yesterday", "2026-13-01T00:00:00", "2026-02-30", "1; DROP TABLE frames",
    "-1", "1.5", "NaN",
])
def test_a_bad_point_in_time_is_a_value_error_everywhere(conn, provider, ns, two_versions, bad):
    readers = [
        lambda: resolve_as_of(conn, bad),
        lambda: list_frames(conn, as_of=bad),
        lambda: list_memory_cards(conn, as_of=bad),
        lambda: get_entity_profile(conn, ns, as_of=bad),
        *(lambda mode=mode: search(conn, mode, ns, provider, as_of=bad) for mode in MODES),
    ]
    for reader in readers:
        with pytest.raises(ValueError):
            reader()


@pytest.mark.parametrize("before_everything", ["1999-01-01", "1999-01-01T00:00:00Z", 0])
def test_before_the_first_commit_nothing_is_known(conn, provider, ns, two_versions, before_everything):
    """Refusing is allowed too. Answering with today's memory is not."""
    try:
        assert not list_frames(conn, as_of=before_everything)
        for mode in MODES:
            assert not found(conn, mode, ns, provider, "", as_of=before_everything)
        assert not list_memory_cards(conn, as_of=before_everything)
    except ValueError:
        pass
