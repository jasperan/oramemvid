import hashlib
import os
import oracledb
from oramemvid.embeddings import EmbeddingProvider
from oramemvid.ledger import Point, frame_visible, open_cursor, transaction
from oramemvid.llm import LLMProvider
from oramemvid.versions import Chunk, fit_to_model, put_version


def validate_chunking(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be greater than or equal to 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")


def extract_text(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    elif ext == ".pdf":
        import pymupdf
        doc = pymupdf.open(file_path)
        text = ""
        for page in doc:
            text += page.get_text() + "\n"
        doc.close()
        return text
    elif ext == ".docx":
        from docx import Document
        doc = Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs)
    elif ext == ".xlsx":
        from openpyxl import load_workbook
        wb = load_workbook(file_path, read_only=True)
        texts = []
        for ws in wb.worksheets:
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) for c in row if c is not None]
                if cells:
                    texts.append(" | ".join(cells))
        wb.close()
        return "\n".join(texts)
    elif ext == ".pptx":
        from pptx import Presentation
        prs = Presentation(file_path)
        texts = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    texts.append(shape.text_frame.text)
        return "\n".join(texts)
    else:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()


def chunk_text(text: str, chunk_size: int = 512, chunk_overlap: int = 50) -> list[str]:
    validate_chunking(chunk_size, chunk_overlap)
    words = text.split()
    if len(words) <= chunk_size:
        return [text.strip()] if text.strip() else []
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end >= len(words):
            break
        start = end - chunk_overlap
    return chunks


def _hash_file(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()


def _stored_file(cursor: oracledb.Cursor, filename: str, file_hash: str) -> dict | None:
    """The newest version of a file, when it has these bytes and was not deleted since."""
    cursor.execute(
        f"""
        SELECT doc_id, total_frames, file_hash,
               (SELECT COUNT(*) FROM frames f WHERE f.doc_id = d.doc_id),
               (SELECT MAX(f.commit_seq) FROM frames f
                WHERE f.doc_id = d.doc_id AND {frame_visible('f', Point())})
        FROM documents d WHERE filename = :filename
        ORDER BY doc_id DESC FETCH FIRST 1 ROW ONLY
        """,
        {"filename": filename},
    )
    row = cursor.fetchone()
    if row is None:
        return None
    doc_id, total_frames, stored_hash, ever_written, commit_seq = row
    if stored_hash != file_hash or (ever_written and commit_seq is None):
        return None
    return {"doc_id": doc_id, "total_frames": total_frames, "commit_seq": commit_seq}


def ingest_file(
    conn: oracledb.Connection, file_path: str, provider: EmbeddingProvider,
    llm: LLMProvider | None = None, chunk_size: int = 512, chunk_overlap: int = 50,
    filename: str | None = None,
) -> dict:
    """Store a file as one commit. A changed file with a known name replaces the earlier version."""
    validate_chunking(chunk_size, chunk_overlap)
    filename = os.path.basename(filename or file_path)
    ext = os.path.splitext(filename)[1].lstrip(".").lower()
    file_hash = _hash_file(file_path)

    existing = _stored_file(open_cursor(conn), filename, file_hash)
    if existing:
        return {"filename": filename, **existing, "superseded": 0, "skipped": True}

    texts = chunk_text(extract_text(file_path), chunk_size, chunk_overlap)
    with transaction(conn):
        contents, prepared = fit_to_model(conn, texts, provider, llm, chunk_overlap)
        chunks = [
            Chunk(uri=f"file://{filename}/chunk/{i}", title=f"{filename} (chunk {i})", content=content)
            for i, content in enumerate(contents)
        ]
        written = put_version(
            conn, f"file://{filename}", chunks, provider, prepared,
            document={"filename": filename, "doc_type": ext or "txt", "file_hash": file_hash},
        )
    result = {
        "doc_id": written.doc_id, "filename": filename, "total_frames": len(chunks),
        "commit_seq": written.commit_seq, "superseded": written.superseded,
        "skipped": not written.changed,
    }
    return {**result, "frame_ids": written.frame_ids} if written.changed else result


def ingest_text(
    conn: oracledb.Connection, text: str, uri: str, provider: EmbeddingProvider,
    llm: LLMProvider | None = None, title: str | None = None,
    chunk_size: int = 512, chunk_overlap: int = 50,
) -> dict:
    """Store text at a URI as one commit, replacing as a whole what is current there."""
    texts = chunk_text(text, chunk_size, chunk_overlap)
    if not texts:
        return {"uri": uri, "total_frames": 0, "frame_ids": []}
    with transaction(conn):
        contents, prepared = fit_to_model(conn, texts, provider, llm, chunk_overlap)
        chunks = [
            Chunk(
                uri=f"{uri}/chunk/{i}" if len(contents) > 1 else uri,
                title=title or f"text (chunk {i})", content=content,
            )
            for i, content in enumerate(contents)
        ]
        written = put_version(conn, uri, chunks, provider, prepared)
    return {
        "uri": uri, "total_frames": len(chunks), "frame_ids": written.frame_ids,
        "commit_seq": written.commit_seq, "superseded": written.superseded,
    }
