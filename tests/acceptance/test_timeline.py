"""Reading the timeline itself: order, ranges, one URI, and differences."""

import pytest

from oramemvid.frames import delete_frame, get_frame
from oramemvid.ingest import ingest_text
from oramemvid.timeline import diff, get_history, get_timeline

from .support import commits, frame_ids, sha256

pytestmark = pytest.mark.oracle


@pytest.fixture
def story(conn, provider, ns):
    """put a, put b, revise a into two chunks, delete b."""
    a, b = f"{ns}://a", f"{ns}://b"
    put_a = ingest_text(conn, f"{ns} alpha", a, provider)
    put_b = ingest_text(conn, f"{ns} beta", b, provider)
    new_a = ingest_text(conn, f"{ns} alpha two {ns} alpha three", a, provider, chunk_size=3, chunk_overlap=0)
    delete_frame(conn, put_b["frame_ids"][0])
    return a, b, put_a, put_b, new_a, new_a["commit_seq"] + 1


def test_commits_are_listed_in_order_with_their_frames(conn, ns, story):
    a, b, put_a, put_b, new_a, deleted = story
    line = [c for c in commits(conn) if c["commit_seq"] >= put_a["commit_seq"]]
    assert [c["commit_seq"] for c in line] == list(range(put_a["commit_seq"], deleted + 1))
    assert len({c["checksum"] for c in line}) == 4
    first, second, third, last = line
    assert first["kind"] == second["kind"]
    assert len({first["kind"], third["kind"], last["kind"]}) == 3
    assert [f["frame_id"] for f in first["frames"]] == put_a["frame_ids"]
    assert [f["frame_id"] for f in third["frames"]] == new_a["frame_ids"]
    assert [f["op"] for f in third["frames"]] == ["put", "put"]
    assert [f["op"] for f in last["frames"]] == ["tombstone"]
    assert last["frames"][0]["uri"] == b
    assert last["frames"][0]["supersedes"] == put_b["frame_ids"][0]
    assert first["frames"][0]["preview"] == f"{ns} alpha"
    assert {"commit_seq", "committed_at", "kind", "checksum", "frames"} <= set(first)
    assert {"frame_id", "uri", "title", "op", "supersedes", "preview"} <= set(first["frames"][0])


def test_reverse_limit_and_range(conn, story):
    _, _, put_a, put_b, new_a, deleted = story
    start = put_a["commit_seq"]
    newest = get_timeline(conn, limit=2, reverse=True)
    assert [c["commit_seq"] for c in newest] == [deleted, deleted - 1]
    assert [c["commit_seq"] for c in get_timeline(conn, since=start, limit=2)] == [start, start + 1]
    inside = get_timeline(conn, since=start, until=new_a["commit_seq"])
    assert [c["commit_seq"] for c in inside] == [start, start + 1, start + 2]
    backwards = get_timeline(conn, since=start, until=new_a["commit_seq"], reverse=True)
    assert backwards == inside[::-1]
    by_time = get_timeline(conn, since=inside[0]["committed_at"], until=inside[-1]["committed_at"])
    assert by_time == inside


def test_timeline_of_one_uri(conn, story):
    a, b, put_a, put_b, new_a, deleted = story
    assert [c["commit_seq"] for c in get_timeline(conn, uri=a)] == [put_a["commit_seq"], new_a["commit_seq"]]
    assert [c["commit_seq"] for c in get_timeline(conn, uri=b)] == [put_b["commit_seq"], deleted]
    assert get_timeline(conn, uri=f"{a}/nothing") == []


def test_history_of_one_uri(conn, ns, story):
    a, b, put_a, put_b, new_a, deleted = story
    versions = get_history(conn, a)
    assert [(v["commit_seq"], v["op"], v["frame_ids"]) for v in versions] == [
        (put_a["commit_seq"], "put", put_a["frame_ids"]),
        (new_a["commit_seq"], "put", new_a["frame_ids"]),
    ]
    assert versions[0].get("content_hash") == sha256(f"{ns} alpha") or versions[0]["content"] == f"{ns} alpha"
    assert [(v["commit_seq"], v["op"]) for v in get_history(conn, b)] == [
        (put_b["commit_seq"], "put"), (deleted, "tombstone"),
    ]
    assert get_history(conn, f"{ns}://never") == []


def test_diff_names_what_was_added_replaced_and_removed(conn, story):
    a, b, put_a, put_b, new_a, deleted = story
    result = diff(conn, put_b["commit_seq"], deleted)
    assert (result["from"], result["to"]) == (put_b["commit_seq"], deleted)
    assert result["added"] == []
    assert [(s["uri"], set(s["old_frame_ids"]), set(s["new_frame_ids"])) for s in result["superseded"]] == [
        (a, set(put_a["frame_ids"]), set(new_a["frame_ids"])),
    ]
    assert [frame_ids(entry) for entry in result["removed"]] == [set(put_b["frame_ids"])]

    only_b = diff(conn, put_a["commit_seq"], put_b["commit_seq"])
    assert [frame_ids(entry) for entry in only_b["added"]] == [set(put_b["frame_ids"])]
    assert only_b["superseded"] == only_b["removed"] == []

    same = diff(conn, deleted, deleted)
    assert same["added"] == same["superseded"] == same["removed"] == []


def test_what_came_and_went_between_two_points_is_not_a_difference(conn, provider, ns):
    base = ingest_text(conn, f"{ns} base", f"{ns}://base", provider)["commit_seq"]
    brief = ingest_text(conn, f"{ns} brief", f"{ns}://brief", provider)["frame_ids"][0]
    delete_frame(conn, brief)
    result = diff(conn, base, base + 2)
    assert result["added"] == result["superseded"] == result["removed"] == []


@pytest.mark.parametrize("bad", [-1, 10**12])
def test_diff_with_a_missing_commit_is_a_value_error(conn, story, bad):
    with pytest.raises(ValueError):
        diff(conn, story[2]["commit_seq"], bad)
    with pytest.raises(ValueError):
        diff(conn, bad, story[2]["commit_seq"])


def test_a_long_text_is_previewed_not_repeated(conn, provider, ns):
    text = f"{ns} " + "long " * 5000
    result = ingest_text(conn, text, f"{ns}://long", provider, chunk_size=10_000)
    preview = get_timeline(conn, limit=1, reverse=True)[0]["frames"][0]["preview"]
    assert preview.startswith(ns)
    assert len(preview) < 1000
    assert get_frame(conn, result["frame_ids"][0])["content"] == text.strip()
