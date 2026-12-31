"""Helpers shared by the acceptance suite. Only the public API is used here."""

import hashlib
import json
import re
import threading
from collections import Counter
from datetime import datetime, timezone

from oramemvid.embeddings import EmbeddingProvider
from oramemvid.frames import list_frames
from oramemvid.llm import LLMProvider
from oramemvid.memory_cards import list_memory_cards
from oramemvid.search import search_hybrid, search_text, search_vector
from oramemvid.timeline import get_timeline

DIMS = 384
MODES = ("text", "vector", "hybrid")
EVERYTHING = 100_000
_CHUNK_SUFFIX_RE = re.compile(r"/chunk/\d+$")
_CARD_RE = re.compile(r"\[(\w+) (\w+) (\w+)\]")


def word_vector(text: str) -> list[float]:
    """Bag-of-words vector: texts that share words are close, whatever else is stored."""
    values = [0.0] * DIMS
    values[0] = 0.01
    for word in re.findall(r"\w+", text.lower()):
        slot = int(hashlib.sha256(word.encode()).hexdigest(), 16) % (DIMS - 1)
        values[slot + 1] += 1.0
    norm = sum(v * v for v in values) ** 0.5
    return [v / norm for v in values]


def cards_in(text: str) -> list[dict]:
    """Read cards written in the text as ``[entity slot value]``."""
    return [
        {"entity": e, "slot": s, "value": v, "kind": "Fact", "confidence": 0.9}
        for e, s, v in _CARD_RE.findall(text)
    ]


class WordEmbedding(EmbeddingProvider):
    @property
    def is_in_database(self) -> bool:
        return False

    def embed(self, text: str) -> list[float]:
        return word_vector(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


class GatedEmbedding(WordEmbedding):
    """Stops inside ``embed`` until released, to hold a writer at a known point."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def embed(self, text: str) -> list[float]:
        self.entered.set()
        if not self.release.wait(60):
            raise TimeoutError("the test never released this embedding")
        return super().embed(text)


class FailingEmbedding(WordEmbedding):
    """Embeds ``good`` texts, then raises."""

    def __init__(self, good: int):
        self.good = good

    def embed(self, text: str) -> list[float]:
        if self.good == 0:
            raise RuntimeError("embedding service went away")
        self.good -= 1
        return super().embed(text)


class BracketLLM(LLMProvider):
    def complete(self, prompt: str) -> str:
        return json.dumps(cards_in(prompt))

    def extract_memories(self, content: str) -> list[dict]:
        return cards_in(content)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def doc_uri(uri: str) -> str:
    return _CHUNK_SUFFIX_RE.sub("", uri)


def instant(value) -> datetime:
    """An aware UTC datetime from a returned timestamp. Naive values are UTC, as in time_from."""
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def db_now(conn) -> datetime:
    cursor = conn.cursor()
    cursor.execute("SELECT SYS_EXTRACT_UTC(SYSTIMESTAMP) FROM dual")
    return cursor.fetchone()[0].replace(tzinfo=timezone.utc)


def commits(conn, **kwargs) -> list[dict]:
    kwargs.setdefault("limit", EVERYTHING)
    return get_timeline(conn, **kwargs)


def head(conn) -> int:
    latest = get_timeline(conn, limit=1, reverse=True)
    return latest[0]["commit_seq"] if latest else 0


def committed_at(conn, commit_seq: int) -> datetime:
    return instant({c["commit_seq"]: c for c in commits(conn)}[commit_seq]["committed_at"])


def frames(conn, prefix: str, as_of=None) -> list[dict]:
    """Every frame under ``prefix``, read page by page."""
    found, offset, page = [], 0, 200
    while True:
        rows = list_frames(conn, limit=page, offset=offset, as_of=as_of)
        found += [row for row in rows if row["uri"].startswith(prefix)]
        if len(rows) < page:
            return found
        offset += page


def stored(conn, prefix: str, as_of=None) -> Counter:
    return Counter((doc_uri(f["uri"]), f["content_hash"]) for f in frames(conn, prefix, as_of))


def expected(docs: dict[str, list[str]]) -> Counter:
    return Counter((uri, sha256(chunk)) for uri, chunks in docs.items() for chunk in chunks)


def search(conn, mode: str, query: str, provider, top_k: int = 10, as_of=None, **filters) -> list[dict]:
    if mode == "text":
        return search_text(conn, query, top_k=top_k, as_of=as_of, **filters)
    run = search_vector if mode == "vector" else search_hybrid
    return run(conn, query, provider, top_k=top_k, as_of=as_of, **filters)


def found(conn, mode, query, provider, prefix, top_k=2000, as_of=None, **filters) -> Counter:
    rows = search(conn, mode, query, provider, top_k=top_k, as_of=as_of, **filters)
    return Counter((doc_uri(r["uri"]), r["content"]) for r in rows if r["uri"].startswith(prefix))


def cards(conn, entity: str, as_of=None, include_expired: bool = False) -> set[tuple[str, str]]:
    rows = list_memory_cards(
        conn, entity=entity, limit=EVERYTHING, include_expired=include_expired, as_of=as_of,
    )
    return {(row["slot"], row["value"]) for row in rows}


def profile_values(profile: dict) -> set[tuple[str, str]]:
    return {(slot["slot"], v["value"]) for slot in profile["slots"] for v in slot["values"]}


def frame_ids(entry) -> set[int]:
    """Frame ids named by one entry of a diff, whether it is an id or a dict."""
    if isinstance(entry, int):
        return {entry}
    if "frame_ids" in entry:
        return set(entry["frame_ids"])
    return {entry["frame_id"]}


def run_threads(*jobs, timeout: float = 90) -> list:
    """Run the jobs at the same time. Raise the first error; fail if one never returns."""
    results: list = [None] * len(jobs)
    errors: list = []
    barrier = threading.Barrier(len(jobs))

    def run(index, job):
        try:
            barrier.wait(30)
            results[index] = job()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(i, job), daemon=True) for i, job in enumerate(jobs)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout)
    if errors:
        raise errors[0]
    assert not any(thread.is_alive() for thread in threads), f"a writer was still blocked after {timeout}s"
    return results
