import array
import base64
import random
import uuid

import httpx
import pytest

from oramemvid.embeddings import (
    OllamaEmbedding,
    OracleONNXEmbedding,
    SentenceTransformerEmbedding,
    TextTooLongError,
    split_in_two,
)
from oramemvid.frames import create_frame, get_frame
from oramemvid.ingest import ingest_file, ingest_text
from oramemvid.search import search_hybrid, search_text, search_vector
from oramemvid.timeline import verify

_random = random.Random(7)
_WORDS = "harbour ledger quietly unforgettable rebuilding seven Lisbon's timeline, because (often) it's".split()
LONG_TEXTS = {
    "prose": " ".join(_random.choice(_WORDS) for _ in range(3000)),
    "code": "\n".join(f"    if (a[{n}] != b->c_{n} && !flags{{0x{n:04x}}}) {{ return f({n}, '%s'); }}" for n in range(400)),
    "urls": "\n".join(f"https://example.com/a-{n}/b?c={n * 7919}&d=e%20f#g-{n}" for n in range(500)),
    "digits": " ".join(str(_random.random()) for _ in range(1500)),
    "digits without spaces": "".join(str(_random.randrange(10)) for _ in range(20_000)),
    "cjk": "東京の港は静かに時間を記録する。古い版も新しい版も残る。" * 300,
    "base64": base64.b64encode(_random.randbytes(15_000)).decode(),
    "emoji": "🦉🌊" * 3000,
}


@pytest.fixture
def ns():
    return f"ns{uuid.uuid4().hex[:10]}"


@pytest.fixture(scope="module")
def onnx(settings):
    if settings.embedding_provider != "oracle_onnx":
        pytest.skip("needs the in-database model")
    return OracleONNXEmbedding(settings.onnx_model_name.upper())


def _stored(conn, result):
    return [get_frame(conn, frame_id)["content"] for frame_id in result["frame_ids"]]


@pytest.mark.parametrize("kind", LONG_TEXTS)
def test_text_of_any_kind_and_length_is_stored_with_default_settings(db_conn, onnx, ns, kind):
    text = f"{ns} {LONG_TEXTS[kind]}"
    first = ingest_text(db_conn, text, f"{ns}://doc", onnx)
    pieces = _stored(db_conn, first)
    assert first["total_frames"] == len(pieces) > 1
    if len(text.split()) == 2:
        assert "".join(pieces).replace(" ", "") == text.replace(" ", "")
    else:
        stored = [word for piece in pieces for word in piece.split()]
        assert set(text.split()) <= set(stored) and len(stored) < 1.6 * len(text.split())

    again = ingest_text(db_conn, text, f"{ns}://doc", onnx)
    assert (again["commit_seq"], again["frame_ids"]) == (first["commit_seq"], first["frame_ids"])
    assert verify(db_conn)["ok"]


def test_a_long_file_is_stored_and_an_appended_line_keeps_its_first_pieces(db_conn, onnx, ns, tmp_path):
    path = tmp_path / f"{ns}.txt"
    path.write_text(f"{ns} {LONG_TEXTS['prose']}")
    first = _stored(db_conn, ingest_file(db_conn, str(path), onnx))
    path.write_text(f"{path.read_text()} one more line")
    second = _stored(db_conn, ingest_file(db_conn, str(path), onnx))
    assert first[:-2] == second[:len(first) - 2]
    assert second[-1].endswith("one more line")


def test_a_single_frame_holds_a_long_text_and_does_not_change_how_it_is_cut(db_conn, onnx, ns):
    text = " ".join(f"{ns} {LONG_TEXTS['prose']}".split()[:500])
    pieces = ingest_text(db_conn, text, f"{ns}://cut", onnx)
    assert pieces["total_frames"] > 1
    whole = create_frame(db_conn, f"{ns}://whole", text, onnx)
    assert get_frame(db_conn, whole)["content"] == text
    assert ingest_text(db_conn, text, f"{ns}://cut", onnx)["commit_seq"] == pieces["commit_seq"]


@pytest.mark.parametrize("kind", LONG_TEXTS)
def test_a_long_query_is_answered(db_conn, onnx, ns, kind):
    ingest_text(db_conn, f"{ns} a short note", f"{ns}://note", onnx)
    query = LONG_TEXTS[kind][:12_000]
    assert search_vector(db_conn, query, onnx, top_k=1)
    search_text(db_conn, query, top_k=1)
    search_text(db_conn, query, top_k=1, mode="degraded_lob")
    assert search_hybrid(db_conn, query, onnx, top_k=1)


def test_halves_share_words_and_a_word_is_cut_at_punctuation():
    words = [f"w{n}" for n in range(100)]
    left, right = split_in_two(" ".join(words), overlap=10)
    assert left.split() == words[:55] and right.split() == words[45:]
    assert split_in_two("one two three four", overlap=2) == ["one two", "three four"]
    assert split_in_two("東京の港。古い版") == ["東京の港。", "古い版"]
    assert split_in_two("ab") == ["a", "b"]
    with pytest.raises(TextTooLongError):
        split_in_two("a")


def test_ollama_is_told_not_to_cut_and_its_refusal_is_recognised(monkeypatch):
    sent = {}

    def post(url, json):
        sent.update(json)
        return httpx.Response(400, json={"error": "the input length exceeds the context length"})

    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(TextTooLongError):
        OllamaEmbedding("http://ollama", "all-minilm").embed("long")
    assert sent["truncate"] is False


def test_sentence_transformers_refuses_what_it_would_cut():
    class Model:
        max_seq_length = 4

        def tokenizer(self, texts, verbose):
            return {"input_ids": [["[CLS]", *text.split(), "[SEP]"] for text in texts]}

        def encode(self, texts, normalize_embeddings):
            return array.array("f", [len(texts)])

    provider = SentenceTransformerEmbedding.__new__(SentenceTransformerEmbedding)
    provider._model, provider._model_name = Model(), "tiny"
    assert provider.embed_batch(["one two", "three"]) == [2.0]
    with pytest.raises(TextTooLongError):
        provider.embed_batch(["one two", "one two three"])
