"""Several writers and readers at once."""

import threading

import pytest

from oramemvid.frames import delete_frame
from oramemvid.ingest import ingest_text
from oramemvid.memory_cards import create_memory_card
from oramemvid.timeline import get_history, purge_frame, verify

from .support import (
    BracketLLM, GatedEmbedding, WordEmbedding, commits, expected, frames, head, instant,
    run_threads, stored,
)

pytestmark = pytest.mark.oracle

WRITERS = 8


def _writer(schema, work):
    def run():
        with schema.connect() as conn:
            return work(conn)
    return run


def _assert_sound(conn, since: int):
    """One unbroken line of commits whose times never run backwards."""
    result = verify(conn)
    assert result["ok"], result
    line = [c for c in commits(conn) if c["commit_seq"] > since]
    assert [c["commit_seq"] for c in line] == list(range(since + 1, since + 1 + len(line)))
    times = [instant(c["committed_at"]) for c in line]
    assert times == sorted(times)
    return line


def test_writers_at_different_uris_form_one_chain(schema, conn, provider, ns):
    since = head(conn)

    def work(name):
        def run(own):
            return [
                ingest_text(own, f"{ns} {name} {turn}", f"{ns}://{name}/{turn}", provider)["commit_seq"]
                for turn in range(6)
            ]
        return run

    results = run_threads(*(_writer(schema, work(f"w{n}")) for n in range(WRITERS)))
    seqs = [seq for result in results for seq in result]
    assert len(set(seqs)) == len(seqs) == WRITERS * 6
    assert len(_assert_sound(conn, since)) == WRITERS * 6
    for result in results:
        assert result == sorted(result)
    for writer, result in enumerate(results):
        for turn, seq in enumerate(result):
            uris = {f["uri"] for f in frames(conn, ns, seq)}
            assert f"{ns}://w{writer}/{turn}" in uris
            assert len(uris) == seq - since


def test_writers_at_one_uri_never_leave_two_versions_current(schema, conn, provider, ns):
    uri, since = f"{ns}://contended", head(conn)

    def work(name):
        def run(own):
            for turn in range(5):
                ingest_text(own, f"{ns} {name} {turn}", uri, provider)
        return run

    run_threads(*(_writer(schema, work(f"w{n}")) for n in range(WRITERS)))
    line = _assert_sound(conn, since)
    assert len(line) == WRITERS * 5
    for commit in line:
        assert sum(stored(conn, ns, commit["commit_seq"]).values()) == 1
    history = get_history(conn, uri)
    assert len(history) == WRITERS * 5
    replaced = [f["supersedes"] for c in line for f in c["frames"]]
    written = [f["frame_id"] for c in line for f in c["frames"]]
    assert replaced == [None, *written[:-1]], "each version replaces the one just before it"


def test_the_same_put_from_many_writers_is_stored_once(schema, conn, provider, ns):
    uri, text, since = f"{ns}://same", f"{ns} said by everyone", head(conn)
    results = run_threads(
        *(_writer(schema, lambda own: ingest_text(own, text, uri, provider)) for _ in range(WRITERS))
    )
    assert len({tuple(result["frame_ids"]) for result in results}) == 1
    assert len(_assert_sound(conn, since)) == 1
    assert stored(conn, ns) == expected({uri: [text]})


def test_the_same_new_text_at_many_uris_at_once(schema, conn, provider, ns):
    text, since = f"{ns} one payload", head(conn)
    run_threads(*(
        _writer(schema, lambda own, n=n: ingest_text(own, text, f"{ns}://{n}", provider))
        for n in range(WRITERS)
    ))
    assert len(_assert_sound(conn, since)) == WRITERS
    assert stored(conn, ns) == expected({f"{ns}://{n}": [text] for n in range(WRITERS)})


def test_a_slow_embedding_does_not_hold_up_other_writers(schema, conn, provider, ns):
    """The slow writer read the URI before the fast one replaced it, so it must look again."""
    uri = f"{ns}://slow"
    ingest_text(conn, f"{ns} original", uri, provider)
    since = head(conn)
    gate = GatedEmbedding()
    outcome = {}

    def slow():
        with schema.connect() as own:
            try:
                outcome["slow"] = ingest_text(own, f"{ns} slow", uri, gate)
            except BaseException as exc:
                outcome["error"] = exc

    thread = threading.Thread(target=slow, daemon=True)
    thread.start()
    try:
        assert gate.entered.wait(30)
        conn.call_timeout = 10_000
        fast = ingest_text(conn, f"{ns} fast", uri, provider)
        other = ingest_text(conn, f"{ns} other", f"{ns}://other", provider)
        create_memory_card(conn, ns, "slot", "value", "Fact")
    finally:
        gate.release.set()
        thread.join(60)
    assert "error" not in outcome, outcome
    slow_result = outcome["slow"]
    assert fast["commit_seq"] < other["commit_seq"] < slow_result["commit_seq"]
    assert stored(conn, ns) == expected({uri: [f"{ns} slow"], f"{ns}://other": [f"{ns} other"]})
    assert stored(conn, ns, other["commit_seq"]) == expected(
        {uri: [f"{ns} fast"], f"{ns}://other": [f"{ns} other"]}
    )
    line = {c["commit_seq"]: c for c in _assert_sound(conn, since)}
    assert line[slow_result["commit_seq"]]["frames"][0]["supersedes"] == fast["frame_ids"][0]


def test_a_slow_language_model_does_not_hold_up_other_writers(schema, conn, provider, ns):
    entered, release, outcome = threading.Event(), threading.Event(), {}

    class SlowLLM(BracketLLM):
        def extract_memories(self, content):
            entered.set()
            assert release.wait(60)
            return super().extract_memories(content)

    def slow():
        with schema.connect() as own:
            try:
                outcome["slow"] = ingest_text(own, f"[{ns} a b]", f"{ns}://slow", provider, llm=SlowLLM())
            except BaseException as exc:
                outcome["error"] = exc

    thread = threading.Thread(target=slow, daemon=True)
    thread.start()
    try:
        assert entered.wait(30)
        conn.call_timeout = 10_000
        ingest_text(conn, f"{ns} fast", f"{ns}://fast", provider)
    finally:
        release.set()
        thread.join(60)
    assert "error" not in outcome, outcome
    assert len(stored(conn, ns)) == 2


def test_going_back_while_the_same_text_is_replaced(schema, conn, provider, ns):
    """A put that was a no-op when it started is not one if the URI changed meanwhile."""
    uri, a, b = f"{ns}://flip", f"{ns} a", f"{ns} b"
    ingest_text(conn, a, uri, provider)
    since = head(conn)

    def flip(text):
        def run(own):
            for _ in range(10):
                ingest_text(own, text, uri, provider)
        return run

    run_threads(_writer(schema, flip(a)), _writer(schema, flip(b)), _writer(schema, flip(a)))
    line = _assert_sound(conn, since)
    versions = [next(iter(stored(conn, ns, c["commit_seq"]))) for c in line]
    assert all(left != right for left, right in zip(versions, versions[1:], strict=False))


def test_only_one_of_two_deletes_wins(schema, conn, provider, ns):
    frame_id = ingest_text(conn, f"{ns} doomed", f"{ns}://doomed", provider)["frame_ids"][0]
    since = head(conn)
    results = run_threads(*(_writer(schema, lambda own: delete_frame(own, frame_id)) for _ in range(4)))
    assert sorted(results) == [False, False, False, True]
    assert len(_assert_sound(conn, since)) == 1


def test_a_past_view_never_changes_while_others_write(schema, conn, provider, ns):
    since = head(conn)
    stop = threading.Event()

    def write(name):
        def run(own):
            for turn in range(12):
                ingest_text(own, f"{ns} {name} {turn}", f"{ns}://{name}/{turn % 3}", WordEmbedding())
        return run

    def read(own):
        seen = {}
        while not stop.is_set():
            own.rollback()
            latest = head(own)
            for seq in range(since + 1, latest + 1, 5):
                view = stored(own, ns, seq)
                assert seen.setdefault(seq, view) == view, f"the view of commit {seq} changed"
            line = [c["commit_seq"] for c in commits(own) if c["commit_seq"] > since]
            assert line == list(range(since + 1, since + 1 + len(line))), "a commit arrived out of order"
        return len(seen)

    def writers():
        try:
            run_threads(*(_writer(schema, write(f"w{n}")) for n in range(4)))
        finally:
            stop.set()

    _, checked = run_threads(writers, _writer(schema, read), timeout=180)
    assert checked > 0
    _assert_sound(conn, since)


def test_verify_raises_no_false_alarm_while_others_write_delete_and_purge(schema, conn, provider, ns):
    stop = threading.Event()

    def write(name):
        def run(own):
            for turn in range(10):
                put = ingest_text(own, f"[{ns} {name} t{turn}]", f"{ns}://{name}", provider, llm=BracketLLM())
                if turn % 3 == 1:
                    assert delete_frame(own, put["frame_ids"][0])
                if turn % 3 == 2:
                    assert purge_frame(own, put["frame_ids"][0])
        return run

    def check(own):
        results = []
        while not stop.is_set():
            own.rollback()
            results.append(verify(own))
        return results

    def writers():
        try:
            run_threads(*(_writer(schema, write(f"w{n}")) for n in range(4)))
        finally:
            stop.set()

    _, results = run_threads(writers, _writer(schema, check), timeout=180)
    assert results
    assert [r for r in results if not r["ok"]] == []
    assert verify(conn)["ok"]
