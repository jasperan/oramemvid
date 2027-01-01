import array
import re
from abc import ABC, abstractmethod

import httpx
import oracledb

from oramemvid.config import Settings
from oramemvid.db import _validate_db_identifier
from oramemvid.ledger import open_cursor

# ORA-54401: more tokens than the ONNX model takes. The other two: more characters than its input
# takes, the last one for text outside ASCII.
_ORACLE_TOO_LONG = {"ORA-54401", "ORA-22835", "ORA-64203"}
_NOT_A_WORD = re.compile(r"\W")


class TextTooLongError(ValueError):
    """The embedding model does not take a text this long as a whole."""


class EmbeddingProvider(ABC):
    @property
    @abstractmethod
    def is_in_database(self) -> bool:
        ...

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Raises TextTooLongError rather than leave out the end of a long text."""


class OracleONNXEmbedding(EmbeddingProvider):
    """In-database embeddings via VECTOR_EMBEDDING(). No data leaves Oracle.

    This provider does NOT compute embeddings in Python. Instead, it provides
    SQL fragments for use in INSERT/SELECT statements.
    """

    def __init__(self, model_name: str = "ALL_MINILM_L6_V2"):
        self.model_name = _validate_db_identifier(model_name, "model name")

    @property
    def is_in_database(self) -> bool:
        return True

    def sql_fragment(self, bind_var: str = ":content") -> str:
        return f"VECTOR_EMBEDDING({self.model_name} USING {bind_var} AS data)"

    def embed(self, text: str) -> list[float]:
        raise NotImplementedError(
            "OracleONNXEmbedding computes embeddings in SQL. "
            "Use sql_fragment() in your INSERT/SELECT statement."
        )


class OllamaEmbedding(EmbeddingProvider):
    def __init__(self, ollama_url: str, model: str):
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model

    @property
    def is_in_database(self) -> bool:
        return False

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        resp = httpx.post(
            f"{self.ollama_url}/api/embed",
            json={"model": self.model, "input": texts, "truncate": False},
        )
        if resp.status_code == 400 and "context length" in resp.text:
            raise TextTooLongError(f"A text is longer than {self.model} accepts")
        resp.raise_for_status()
        return resp.json()["embeddings"]


class SentenceTransformerEmbedding(EmbeddingProvider):
    """Local embeddings via sentence-transformers. No server needed."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name, device="cpu")
        self._model_name = model_name

    @property
    def is_in_database(self) -> bool:
        return False

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        tokens = self._model.tokenizer(texts, verbose=False)["input_ids"]
        if max(map(len, tokens), default=0) > self._model.max_seq_length:
            raise TextTooLongError(f"A text is longer than {self._model_name} accepts")
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return vecs.tolist()


def get_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "oracle_onnx":
        return OracleONNXEmbedding(model_name=settings.onnx_model_name.upper())
    elif settings.embedding_provider == "sentence_transformers":
        return SentenceTransformerEmbedding(model_name="all-MiniLM-L6-v2")
    elif settings.embedding_provider == "ollama":
        return OllamaEmbedding(
            ollama_url=settings.ollama_url,
            model=settings.ollama_embed_model,
        )
    else:
        raise ValueError(f"Unknown embedding provider: {settings.embedding_provider}")


def embed_text(conn: oracledb.Connection, provider: EmbeddingProvider, text: str) -> array.array:
    """Embed a text with any provider. Raises TextTooLongError when the model does not take it."""
    if not provider.is_in_database:
        # Oracle VECTOR columns need array.array('f', ...) for proper binding
        return array.array("f", provider.embed(text))
    cursor = open_cursor(conn)
    cursor.setinputsizes(content=oracledb.DB_TYPE_CLOB)
    try:
        cursor.execute(f"SELECT {provider.sql_fragment(':content')} FROM dual", {"content": text})
        return cursor.fetchone()[0]
    except oracledb.DatabaseError as exc:
        if exc.args[0].full_code in _ORACLE_TOO_LONG:
            raise TextTooLongError(f"A text of {len(text)} characters is too long to embed") from exc
        raise


def split_in_two(text: str, overlap: int = 0) -> list[str]:
    """Halve a text the model rejected. The halves share ``overlap`` words.

    Short texts share none, or dense text, which is halved many times, would be stored many times.
    A single word is cut after the punctuation closest to its middle, if there is any near it.
    """
    words = text.split()
    if len(words) > 1:
        middle, shared = len(words) // 2, overlap if len(words) >= 4 * overlap else 0
        start = middle - shared // 2
        return [" ".join(words[:start + shared]), " ".join(words[start:])]
    word = "".join(words)
    if len(word) < 2:
        raise TextTooLongError(f"The embedding model does not accept {text!r}")
    middle, margin = len(word) // 2, max(1, len(word) // 4)
    marks = (mark.end() for mark in _NOT_A_WORD.finditer(word, margin, len(word) - margin))
    cut = min(marks, key=lambda position: abs(position - middle), default=middle)
    return [word[:cut], word[cut:]]


def embed_any_length(
    conn: oracledb.Connection, provider: EmbeddingProvider, text: str,
) -> tuple[array.array, int]:
    """Embed a text as the mean of as many parts as the model needs. Returns it and their number."""
    pending, vectors = [text], []
    while pending:
        part = pending.pop()
        try:
            vectors.append(embed_text(conn, provider, part))
        except TextTooLongError:
            pending += split_in_two(part)
    if len(vectors) == 1:
        return vectors[0], 1
    return array.array("f", (sum(values) / len(vectors) for values in zip(*vectors))), len(vectors)
