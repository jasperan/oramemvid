"""Random histories, applied to a plain Python model and to oramemvid, then compared at every commit."""

import copy
import os
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pytest

from oramemvid.entity_profile import get_entity_profile
from oramemvid.frames import delete_frame
from oramemvid.ingest import chunk_text, ingest_text
from oramemvid.memory_cards import create_memory_card, delete_expired_cards, delete_memory_card
from oramemvid.timeline import diff, get_history, verify

from .support import (
    MODES, cards, commits, db_now, doc_uri, expected, found, frame_ids, frames, head, instant,
    profile_values, stored,
)

pytestmark = pytest.mark.oracle

STEPS = int(os.environ.get("ORAMEMVID_ACCEPTANCE_STEPS", "60"))
SEEDS = [int(s) for s in os.environ.get("ORAMEMVID_ACCEPTANCE_SEEDS", "1,2,3").split(",")]
CHUNK = 4


@dataclass
class Card:
    value: str
    expires_at: datetime | None


@dataclass
class Model:
    docs: dict[str, dict[int, str]] = field(default_factory=dict)
    cards: dict[int, Card] = field(default_factory=dict)

    def contents(self) -> dict[str, list[str]]:
        return {uri: list(chunks.values()) for uri, chunks in self.docs.items()}

    def known(self, at: datetime, include_expired: bool = False) -> set[tuple[str, str]]:
        return {
            ("slot", card.value) for card in self.cards.values()
            if include_expired or card.expires_at is None or card.expires_at > at
        }


class History:
    """Applies the same random operation to the model and to the database."""

    def __init__(self, conn, provider, ns, seed):
        self.conn, self.provider, self.ns = conn, provider, ns
        self.random = random.Random(seed)
        self.model = Model()
        self.past: dict[str, list[str]] = {}
        self.ids: dict[str, dict[int, int]] = {}
        self.states: dict[int, Model] = {}
        self.log: list[str] = []
        self.words = [f"{ns}w{n}" for n in range(12)]

    def text(self) -> str:
        words = [self.random.choice(self.words) for _ in range(self.random.choice([1, 3, 4, 5, 9, 16]))]
        if self.random.random() < 0.2:
            words = words[:CHUNK] * 2
        return " ".join(words)

    def put(self, uri: str, text: str) -> None:
        chunks = dict(enumerate(chunk_text(text, CHUNK, 0)))
        changes = self.model.docs.get(uri) != chunks
        before = head(self.conn)
        result = ingest_text(self.conn, text, uri, self.provider, chunk_size=CHUNK, chunk_overlap=0)
        assert head(self.conn) == before + changes, self.log
        current = {f["frame_id"] for f in frames(self.conn, uri) if doc_uri(f["uri"]) == uri}
        assert set(result["frame_ids"]) == current, self.log
        self.model.docs[uri] = chunks
        self.ids[uri] = dict(enumerate(result["frame_ids"]))
        self.past.setdefault(uri, []).append(text)

    def step(self) -> None:
        known_uris = sorted(self.model.docs)
        operation = self.random.choices(
            ["new", "revise", "revert", "same", "delete", "card", "expiring", "forget", "sweep"],
            [20, 22, 8, 6, 18, 8, 8, 5, 5],
        )[0]
        uri = self.random.choice(sorted(self.past)) if self.past else f"{self.ns}://doc/0"
        self.log.append(f"{operation} {uri}")
        if operation == "new" or not self.past:
            self.put(f"{self.ns}://doc/{len(self.past)}", self.text())
        elif operation == "revise":
            self.put(uri, self.text())
        elif operation == "revert":
            self.put(uri, self.random.choice(self.past[uri]))
        elif operation == "same":
            self.put(uri, self.past[uri][-1])
        elif operation == "delete" and known_uris:
            self.delete(self.random.choice(known_uris))
        elif operation in ("card", "expiring"):
            self.card(operation == "expiring")
        elif operation == "forget" and self.model.cards:
            card_id = self.random.choice(sorted(self.model.cards))
            assert delete_memory_card(self.conn, card_id)
            del self.model.cards[card_id]
        elif operation == "sweep":
            self.sweep()
        seq = head(self.conn)
        self.log[-1] += f" -> {seq}"
        self.states[seq] = copy.deepcopy(self.model)

    def delete(self, uri: str) -> None:
        chunk = self.random.choice(sorted(self.model.docs[uri]))
        before = head(self.conn)
        assert delete_frame(self.conn, self.ids[uri][chunk]), self.log
        assert head(self.conn) == before + 1, self.log
        del self.model.docs[uri][chunk]
        if not self.model.docs[uri]:
            del self.model.docs[uri]

    def card(self, expiring: bool) -> None:
        before = head(self.conn)
        expires_at = None
        if expiring:
            delay = self.random.choice([-3600, 0.2, 0.5, 1.5, 3600])
            expires_at = db_now(self.conn) + timedelta(seconds=delay)
        value = f"v{len(self.log)}"
        naive = expires_at and expires_at.replace(tzinfo=None)
        card_id = create_memory_card(self.conn, self.ns, "slot", value, "Fact", expires_at=naive)
        assert head(self.conn) == before + 1, self.log
        self.model.cards[card_id] = Card(value, expires_at)

    def sweep(self) -> None:
        self.settle()
        delete_expired_cards(self.conn)
        now = db_now(self.conn)
        self.model.cards = {
            card_id: card for card_id, card in self.model.cards.items()
            if card.expires_at is None or card.expires_at > now
        }


    def settle(self) -> None:
        """Wait until no card is about to expire, so that model and database read the same clock."""
        limits = {
            card.expires_at for state in [self.model, *self.states.values()]
            for card in state.cards.values() if card.expires_at
        }
        while any(timedelta(0) < limit - db_now(self.conn) < timedelta(seconds=5) for limit in limits):
            time.sleep(0.1)


def _check(history: History, model: Model, at: datetime, as_of) -> None:
    conn, ns = history.conn, history.ns
    where = f"as_of={as_of!r} log={history.log}"
    contents = Counter(
        (uri, chunk) for uri, chunks in model.contents().items() for chunk in chunks
    )
    assert stored(conn, ns, as_of) == expected(model.contents()), where
    word = history.random.choice(history.words)
    with_word = Counter({key: n for key, n in contents.items() if word in key[1].split()})
    assert found(conn, "text", word, history.provider, ns, as_of=as_of) == with_word, where
    for mode in ("vector", "hybrid"):
        assert found(conn, mode, word, history.provider, ns, as_of=as_of) == contents, where
    assert cards(conn, ns, as_of) == model.known(at), where
    assert cards(conn, ns, as_of, include_expired=True) == model.known(at, True), where
    profile = get_entity_profile(conn, ns, as_of=as_of)
    assert profile_values(profile) == model.known(at), where
    assert profile["expired_cards"] == len(model.cards) - len(model.known(at)), where


def _check_diff(history: History, old: int, new: int) -> None:
    conn, ns = history.conn, history.ns
    before = {f["frame_id"] for f in frames(conn, ns, old)}
    after = {f["frame_id"] for f in frames(conn, ns, new)}
    result = diff(conn, old, new)
    outgoing = set().union(*map(frame_ids, result["removed"]), *(s["old_frame_ids"] for s in result["superseded"]))
    incoming = set().union(*map(frame_ids, result["added"]), *(s["new_frame_ids"] for s in result["superseded"]))
    where = f"diff({old}, {new}) = {result} log={history.log}"
    assert before - after == outgoing & (before | after), where
    assert after - before == incoming & (before | after), where


@pytest.mark.parametrize("seed", SEEDS)
def test_random_history_matches_the_model_at_every_commit(conn, provider, ns, seed):
    history = History(conn, provider, ns, seed)
    for step in range(STEPS):
        history.step()
        if step % 10 == 0:
            assert stored(conn, ns) == expected(history.model.contents()), history.log

    history.settle()
    _check(history, history.model, db_now(conn), None)

    times = {c["commit_seq"]: instant(c["committed_at"]) for c in commits(conn)}
    for seq, model in history.states.items():
        _check(history, model, times[seq], seq)
        _check(history, model, times[seq], times[seq].isoformat())
        later = times[seq] + timedelta(milliseconds=700)
        if later < times.get(seq + 1, datetime.min.replace(tzinfo=timezone.utc)):
            _check(history, model, later, later.isoformat())

    seqs = sorted(history.states)
    for _ in range(15):
        old, new = sorted(history.random.choices(seqs, k=2))
        _check_diff(history, old, new)

    for uri in history.past:
        for version in get_history(conn, uri):
            if version["op"] != "put":
                continue
            seq = version["commit_seq"]
            current = {f["frame_id"] for f in frames(conn, uri, seq) if doc_uri(f["uri"]) == uri}
            assert set(version["frame_ids"]) == current, history.log
    assert verify(conn)["ok"], verify(conn)
