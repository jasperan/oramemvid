import uuid

import pytest
from oramemvid.frames import create_frame, get_frame, list_frames, delete_frame
from oramemvid.embeddings import OllamaEmbedding
from unittest.mock import patch


@pytest.fixture
def mock_ollama_provider():
    return OllamaEmbedding(
        ollama_url="http://localhost:11434",
        model="nomic-embed-text",
    )


def _mock_embed(*args, **kwargs):
    return [0.1] * 384


def test_create_and_get_frame(db_conn, mock_ollama_provider):
    with patch.object(mock_ollama_provider, "embed", side_effect=_mock_embed):
        frame_id = create_frame(
            conn=db_conn,
            uri="test://doc1/chunk0",
            content="The quick brown fox jumps over the lazy dog.",
            provider=mock_ollama_provider,
            title="Test Frame",
        )
    assert frame_id is not None
    assert isinstance(frame_id, int)

    frame = get_frame(db_conn, frame_id)
    assert frame["uri"] == "test://doc1/chunk0"
    assert frame["title"] == "Test Frame"
    assert "quick brown fox" in frame["content"]
    assert frame["content_hash"] is not None


def test_create_duplicate_frame_returns_existing(db_conn, mock_ollama_provider):
    content = f"Duplicate content test string {uuid.uuid4()}."
    with patch.object(mock_ollama_provider, "embed", side_effect=_mock_embed):
        id1 = create_frame(
            conn=db_conn, uri="test://dup1", content=content, provider=mock_ollama_provider,
        )
        id2 = create_frame(
            conn=db_conn, uri="test://dup1", content=content, provider=mock_ollama_provider,
        )
        elsewhere = create_frame(
            conn=db_conn, uri="test://dup2", content=content, provider=mock_ollama_provider,
        )
    assert id1 == id2
    assert elsewhere != id1


def test_list_frames(db_conn, mock_ollama_provider):
    with patch.object(mock_ollama_provider, "embed", side_effect=_mock_embed):
        create_frame(db_conn, uri="test://list1", content="List test content one unique xyzabc.", provider=mock_ollama_provider)
        create_frame(db_conn, uri="test://list2", content="List test content two unique xyzdef.", provider=mock_ollama_provider)
    frames = list_frames(db_conn, limit=100)
    assert len(frames) >= 2


def test_delete_frame(db_conn, mock_ollama_provider):
    with patch.object(mock_ollama_provider, "embed", side_effect=_mock_embed):
        frame_id = create_frame(
            db_conn, uri="test://delete-me", content="Content to be deleted unique string zzzqqq.", provider=mock_ollama_provider,
        )
    deleted = delete_frame(db_conn, frame_id)
    assert deleted is True
    assert get_frame(db_conn, frame_id)["status"] == "tombstoned"
    assert frame_id not in {frame["frame_id"] for frame in list_frames(db_conn, limit=100_000)}


def test_get_nonexistent_frame(db_conn):
    assert get_frame(db_conn, 999999) is None


def test_delete_frame_updates_document_total_frames(db_conn, mock_ollama_provider):
    import uuid
    cur = db_conn.cursor()
    doc_var = cur.var(__import__("oracledb").NUMBER)
    cur.execute(
        "INSERT INTO documents (filename, doc_type, file_hash) VALUES (:f, 'txt', :h) "
        "RETURNING doc_id INTO :d",
        {"f": "x.txt", "h": uuid.uuid4().hex, "d": doc_var},
    )
    doc_id = int(doc_var.getvalue()[0])
    with patch.object(mock_ollama_provider, "embed", side_effect=_mock_embed):
        ids = [
            create_frame(db_conn, f"test://tf/{i}", f"total frames {uuid.uuid4()}",
                         mock_ollama_provider, doc_id=doc_id, commit=False)
            for i in range(2)
        ]
    cur.execute("UPDATE documents SET total_frames = 2 WHERE doc_id = :d", {"d": doc_id})
    try:
        assert delete_frame(db_conn, ids[0]) is True
        cur.execute("SELECT total_frames FROM documents WHERE doc_id = :d", {"d": doc_id})
        assert cur.fetchone()[0] == 1
    finally:
        delete_frame(db_conn, ids[1])
