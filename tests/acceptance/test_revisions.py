"""Putting, revising, reverting, resizing and deleting documents."""

import pytest

from oramemvid.frames import create_frame, delete_frame, get_frame
from oramemvid.ingest import ingest_file, ingest_text
from oramemvid.timeline import get_history, verify

from .support import (
    MODES, FailingEmbedding, expected, found, frames, head, sha256, stored,
)

pytestmark = pytest.mark.oracle


def _put(conn, provider, uri, *chunks):
    """Store a document whose chunks are exactly these texts, each of three words."""
    assert all(len(chunk.split()) == 3 for chunk in chunks)
    return ingest_text(conn, " ".join(chunks), uri, provider, chunk_size=3, chunk_overlap=0)


def test_identical_text_at_two_uris_is_two_frames_on_one_payload(conn, provider, ns):
    before = verify(conn)
    text = f"{ns} shared text"
    one = ingest_text(conn, text, f"{ns}://one", provider)
    two = ingest_text(conn, text, f"{ns}://two", provider)
    after = verify(conn)

    assert one["frame_ids"] != two["frame_ids"]
    assert stored(conn, ns) == expected({f"{ns}://one": [text], f"{ns}://two": [text]})
    assert after["frames_checked"] - before["frames_checked"] == 2
    assert after["payloads_checked"] - before["payloads_checked"] == 1

    ingest_text(conn, f"{ns} other text", f"{ns}://one", provider)
    assert delete_frame(conn, two["frame_ids"][0])
    assert stored(conn, ns) == expected({f"{ns}://one": [f"{ns} other text"]})
    assert stored(conn, ns, two["commit_seq"]) == expected({f"{ns}://one": [text], f"{ns}://two": [text]})


def test_identical_chunks_inside_one_document_are_all_kept(conn, provider, ns):
    uri = f"{ns}://refrain"
    chorus, verse = f"{ns} the chorus", f"{ns} a verse"
    result = _put(conn, provider, uri, chorus, verse, chorus)
    assert len(set(result["frame_ids"])) == 3
    assert stored(conn, ns) == expected({uri: [chorus, verse, chorus]})


def test_putting_the_current_content_again_changes_nothing(conn, provider, ns):
    uri = f"{ns}://same"
    chunks = [f"{ns} first part", f"{ns} second part"]
    first = _put(conn, provider, uri, *chunks)
    seq = head(conn)
    again = _put(conn, provider, uri, *chunks)
    assert head(conn) == seq
    assert again["frame_ids"] == first["frame_ids"]
    assert again["superseded"] == 0
    assert len(get_history(conn, uri)) == 1


def test_reverting_to_earlier_content_is_a_new_version(conn, provider, ns):
    uri = f"{ns}://revert"
    a, b = f"{ns} version a", f"{ns} version b"
    results = [ingest_text(conn, text, uri, provider) for text in (a, b, a)]
    assert [r["superseded"] for r in results] == [0, 1, 1]
    assert len({r["frame_ids"][0] for r in results}) == 3
    for result, text in zip(results, (a, b, a), strict=True):
        assert stored(conn, ns, result["commit_seq"]) == expected({uri: [text]})
        for mode in MODES:
            assert set(found(conn, mode, ns, provider, ns, as_of=result["commit_seq"])) == {(uri, text)}
    assert [v["op"] for v in get_history(conn, uri)] == ["put"] * 3


def test_a_document_may_grow_and_shrink(conn, provider, ns):
    uri = f"{ns}://resize"
    versions = [
        [f"{ns} v1 p{part}" for part in range(1)],
        [f"{ns} v2 p{part}" for part in range(4)],
        [f"{ns} v3 p{part}" for part in range(2)],
        [f"{ns} v4 p{part}" for part in range(1)],
        [f"{ns} v2 p{part}" for part in range(4)],
    ]
    seqs = []
    for version in versions:
        before = head(conn)
        result = _put(conn, provider, uri, *version)
        assert result["commit_seq"] == head(conn) == before + 1
        assert result["total_frames"] == len(version)
        seqs.append(result["commit_seq"])
        assert stored(conn, ns) == expected({uri: version})
    for seq, version in zip(seqs, versions, strict=True):
        assert stored(conn, ns, seq) == expected({uri: version})
        for mode in MODES:
            contents = {(uri, chunk) for chunk in version}
            assert set(found(conn, mode, ns, provider, ns, as_of=seq)) == contents
    history = get_history(conn, uri)
    assert [v["commit_seq"] for v in history] == seqs
    assert [len(v["frame_ids"]) for v in history] == [len(version) for version in versions]


def test_changing_one_chunk_keeps_the_others(conn, provider, ns):
    uri = f"{ns}://edit"
    old = [f"{ns} part {n}" for n in range(3)]
    new = [old[0], f"{ns} edited part", old[2]]
    first = _put(conn, provider, uri, *old)
    _put(conn, provider, uri, *new)
    assert stored(conn, ns) == expected({uri: new})
    assert stored(conn, ns, first["commit_seq"]) == expected({uri: old})


@pytest.mark.parametrize("neighbour", ["a_b", "aXb", "a", "a_b/c", "a_b/chunk", "a_b2", "A_B", "a%b", "%"])
def test_superseding_a_uri_leaves_similar_uris_alone(conn, provider, ns, neighbour):
    uri, other = f"{ns}://a_b", f"{ns}://{neighbour}"
    if uri == other:
        other = f"{ns}://a_b "
    neighbour_chunks = [f"{ns} neighbour one", f"{ns} neighbour two"]
    _put(conn, provider, other, *neighbour_chunks)
    _put(conn, provider, uri, f"{ns} old one", f"{ns} old two")
    _put(conn, provider, uri, f"{ns} new one")
    assert stored(conn, ns) == expected({other: neighbour_chunks, uri: [f"{ns} new one"]})
    _put(conn, provider, other, f"{ns} neighbour changed")
    assert stored(conn, ns) == expected({other: [f"{ns} neighbour changed"], uri: [f"{ns} new one"]})


def test_deleting_one_chunk_then_putting_the_document_restores_it(conn, provider, ns):
    uri = f"{ns}://hole"
    chunks = [f"{ns} part {n}" for n in range(3)]
    first = _put(conn, provider, uri, *chunks)
    assert delete_frame(conn, first["frame_ids"][1])
    assert stored(conn, ns) == expected({uri: [chunks[0], chunks[2]]})
    _put(conn, provider, uri, *chunks)
    assert stored(conn, ns) == expected({uri: chunks})
    assert stored(conn, ns, first["commit_seq"]) == expected({uri: chunks})


def test_a_deleted_fact_can_be_learned_again(conn, provider, ns):
    uri, text = f"{ns}://again", f"{ns} known again"
    first = ingest_text(conn, text, uri, provider)
    assert delete_frame(conn, first["frame_ids"][0])
    gone = head(conn)
    second = ingest_text(conn, text, uri, provider)
    assert second["frame_ids"] != first["frame_ids"]
    assert stored(conn, ns) == expected({uri: [text]})
    assert not stored(conn, ns, gone)
    for mode in MODES:
        assert not found(conn, mode, ns, provider, ns, as_of=gone)
    assert [v["op"] for v in get_history(conn, uri)] == ["put", "tombstone", "put"]


def test_deleting_twice_or_an_old_version_does_not_touch_the_present(conn, provider, ns):
    uri = f"{ns}://old"
    old = ingest_text(conn, f"{ns} old", uri, provider)["frame_ids"][0]
    new = ingest_text(conn, f"{ns} new", uri, provider)["frame_ids"][0]
    delete_frame(conn, old)
    assert stored(conn, ns) == expected({uri: [f"{ns} new"]})
    assert delete_frame(conn, new)
    seq = head(conn)
    assert not delete_frame(conn, new)
    assert not delete_frame(conn, 10**15)
    assert head(conn) == seq
    assert not stored(conn, ns)


def test_frame_status_and_links(conn, provider, ns):
    uri = f"{ns}://links"
    old = ingest_text(conn, f"{ns} old", uri, provider)
    old_id = old["frame_ids"][0]
    fresh = get_frame(conn, old_id)
    assert (fresh["status"], fresh["op"], fresh["supersedes"], fresh["superseded_by"]) == (
        "current", "put", None, None,
    )
    assert fresh["commit_seq"] == old["commit_seq"]

    new_id = ingest_text(conn, f"{ns} new", uri, provider)["frame_ids"][0]
    replaced, current = get_frame(conn, old_id), get_frame(conn, new_id)
    assert (replaced["status"], replaced["superseded_by"]) == ("superseded", new_id)
    assert (current["status"], current["supersedes"]) == ("current", old_id)
    derived = {"status", "superseded_by"}
    assert {k: v for k, v in replaced.items() if k not in derived} == {
        k: v for k, v in fresh.items() if k not in derived
    }, "a committed frame never changes"

    assert delete_frame(conn, new_id)
    assert get_frame(conn, new_id)["status"] == "tombstoned"
    assert get_frame(conn, new_id)["content"] == f"{ns} new"


def test_create_frame_follows_the_same_rules(conn, provider, ns):
    uri = f"{ns}://frame"
    first = create_frame(conn, uri, f"{ns} one", provider, tags={"team": "a"})
    assert create_frame(conn, uri, f"{ns} one", provider, tags={"team": "a"}) == first
    second = create_frame(conn, uri, f"{ns} two", provider)
    assert second != first
    elsewhere = create_frame(conn, f"{ns}://elsewhere", f"{ns} two", provider)
    assert elsewhere != second
    assert stored(conn, ns) == expected({uri: [f"{ns} two"], f"{ns}://elsewhere": [f"{ns} two"]})


def test_an_uncommitted_frame_can_be_rolled_back(schema, provider, ns):
    with schema.connect() as conn:
        seq = head(conn)
        create_frame(conn, f"{ns}://draft", f"{ns} draft", provider, commit=False)
        conn.rollback()
        assert head(conn) == seq
        assert not stored(conn, ns)
        ingest_text(conn, f"{ns} kept", f"{ns}://kept", provider)
        assert head(conn) == seq + 1
        assert verify(conn)["ok"]


def test_a_failed_ingest_leaves_no_trace(conn, provider, ns):
    uri = f"{ns}://fails"
    chunks = [f"{ns} part {n}" for n in range(3)]
    _put(conn, provider, uri, *chunks)
    seq = head(conn)
    with pytest.raises(RuntimeError, match="went away"):
        _put(conn, FailingEmbedding(good=1), uri, *(f"{ns} new {n}" for n in range(3)))
    conn.rollback()
    assert head(conn) == seq
    assert stored(conn, ns) == expected({uri: chunks})
    assert verify(conn)["ok"]


def test_file_revisions_supersede_by_filename(conn, provider, ns, tmp_path):
    name = f"{ns}.txt"
    versions = [f"{ns} file one", f"{ns} file two " + " ".join(f"w{n}" for n in range(10)), f"{ns} file one"]
    seqs = []
    for text in versions:
        (tmp_path / name).write_text(text, encoding="utf-8")
        result = ingest_file(conn, str(tmp_path / name), provider, chunk_size=5, chunk_overlap=0)
        assert not result["skipped"]
        seqs.append(result["commit_seq"])
    again = ingest_file(conn, str(tmp_path / name), provider, chunk_size=5, chunk_overlap=0)
    assert again["skipped"]
    assert head(conn) == seqs[-1]

    def texts(as_of=None):
        rows = [f for f in frames(conn, "", as_of) if ns in f["uri"]]
        return " ".join(get_frame(conn, f["frame_id"])["content"] for f in sorted(rows, key=lambda f: f["uri"]))

    assert texts() == versions[2]
    for seq, text in zip(seqs, versions, strict=True):
        assert texts(seq) == text


def test_the_same_file_content_under_two_names_is_two_documents(conn, provider, ns, tmp_path):
    seen = []
    for name in (f"{ns}-a.txt", f"{ns}-b.txt"):
        (tmp_path / name).write_text(f"{ns} same body", encoding="utf-8")
        seen.append(ingest_file(conn, str(tmp_path / name), provider))
    assert not any(result["skipped"] for result in seen)
    uris = {f["uri"] for f in frames(conn, "file://") if ns in f["uri"]}
    assert len(uris) == 2


def test_long_unicode_and_blank_metadata_survive_the_round_trip(conn, provider, ns):
    text = f"{ns} café café 東京 🦉\u200d " + "ñandú " * 9000 + "end"
    odd = create_frame(
        conn, f"{ns}://unicode/東京", text, provider, title="",
        tags={"z": "1", "a": "é", "empty": "", "n": "1.0"},
    )
    empty = create_frame(conn, f"{ns}://empty-tags", f"{ns} plain", provider, title=None, tags={})
    frame = get_frame(conn, odd)
    assert frame["content"] == text
    assert frame["content_hash"] == sha256(text)
    assert frame["tags"] == {"z": "1", "a": "é", "empty": "", "n": "1.0"}
    assert get_frame(conn, empty)["status"] == "current"
    assert verify(conn)["first_error"] is None
    assert verify(conn)["ok"]
