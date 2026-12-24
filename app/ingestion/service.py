import hashlib
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePath
from uuid import uuid4

from app.core.config import Settings
from app.database.connection import get_connection
from app.ingestion.extractor import extract_document
from app.notebooks.service import NotebookNotFoundError
from app.ingestion.chunking import chunk_pages
from pathlib import Path


@dataclass(frozen=True)
class StoredDocument:
    id: str
    notebook_id: str
    original_filename: str
    file_hash: str
    status: str
    uploaded_at: str
    chunk_count: int = 0
    
@dataclass(frozen=True)
class StoredChunk:
    id: str
    document_id: str
    chunk_index: int
    page_number: int | None
    text: str


class DuplicateDocumentError(ValueError):
    pass


def _document_from_row(row: sqlite3.Row) -> StoredDocument:
    return StoredDocument(
        id=row["id"],
        notebook_id=row["notebook_id"],
        original_filename=row["original_filename"],
        file_hash=row["file_hash"],
        status=row["status"],
        uploaded_at=row["uploaded_at"],
        chunk_count=row["chunk_count"],
    )


def add_document(
    notebook_id: str,
    filename: str,
    content: bytes,
    settings: Settings | None = None,
) -> StoredDocument:
    extract_document(filename, content)

    active_settings = settings if settings is not None else Settings()
    file_hash = hashlib.sha256(content).hexdigest()
    document_id = str(uuid4())
    uploaded_at = datetime.now(timezone.utc).isoformat()
    extension = PurePath(filename).suffix.casefold()

    storage_directory = active_settings.documents_dir / notebook_id
    document_path = storage_directory / f"{document_id}{extension}"
    temporary_path = storage_directory / f".{document_id}.tmp"
    saved = False

    try:
        with get_connection(active_settings) as connection:
            notebook_row = connection.execute(
                "SELECT id FROM notebooks WHERE id = ?",
                (notebook_id,),
            ).fetchone()
            if notebook_row is None:
                raise NotebookNotFoundError(
                    f"Notebook {notebook_id!r} was not found."
                )

            duplicate = connection.execute(
                """
                SELECT id FROM documents
                WHERE notebook_id = ? AND file_hash = ?
                """,
                (notebook_id, file_hash),
            ).fetchone()
            if duplicate is not None:
                raise DuplicateDocumentError(
                    f"{filename!r} is already in this notebook."
                )

            storage_directory.mkdir(parents=True, exist_ok=True)
            temporary_path.write_bytes(content)

            connection.execute(
                """
                INSERT INTO documents (
                    id, notebook_id, original_filename, file_hash,
                    status, page_count, error_message, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    notebook_id,
                    filename,
                    file_hash,
                    "pending",
                    None,
                    None,
                    uploaded_at,
                ),
            )
            connection.execute(
                "UPDATE notebooks SET updated_at = ? WHERE id = ?",
                (uploaded_at, notebook_id),
            )

            temporary_path.replace(document_path)

        saved = True
    finally:
        if not saved:
            if temporary_path.exists():
                temporary_path.unlink()
            if document_path.exists():
                document_path.unlink()

    return StoredDocument(
        id=document_id,
        notebook_id=notebook_id,
        original_filename=filename,
        file_hash=file_hash,
        status="pending",
        uploaded_at=uploaded_at,
    )


def list_documents(
    notebook_id: str,
    settings: Settings | None = None,
) -> list[StoredDocument]:
    with get_connection(settings) as connection:
        notebook_row = connection.execute(
            "SELECT id FROM notebooks WHERE id = ?",
            (notebook_id,),
        ).fetchone()
        if notebook_row is None:
            raise NotebookNotFoundError(
                f"Notebook {notebook_id!r} was not found."
            )

        rows = connection.execute(
            """
            SELECT id, notebook_id, original_filename, file_hash,
                   status, uploaded_at,
                   (
                       SELECT COUNT(*)
                       FROM chunks
                       WHERE chunks.document_id = documents.id
                   ) AS chunk_count
            FROM documents
            WHERE notebook_id = ?
            ORDER BY uploaded_at DESC, id ASC
            """,
            (notebook_id,),
        ).fetchall()

    return [_document_from_row(row) for row in rows]

class DocumentNotFoundError(LookupError):
    pass


def _document_file_path(
    settings: Settings,
    notebook_id: str,
    document_id: str,
    filename: str,
) -> Path:
    extension = PurePath(filename).suffix.casefold()
    return settings.documents_dir / notebook_id / f"{document_id}{extension}"


def delete_document(
    document_id: str,
    settings: Settings | None = None,
) -> None:
    active_settings = settings if settings is not None else Settings()

    with get_connection(active_settings) as connection:
        row = connection.execute(
            """
            SELECT id, notebook_id, original_filename
            FROM documents
            WHERE id = ?
            """,
            (document_id,),
        ).fetchone()

    if row is None:
        raise DocumentNotFoundError(
            f"Document {document_id!r} was not found."
        )

    document_path = _document_file_path(
        active_settings,
        row["notebook_id"],
        row["id"],
        row["original_filename"],
    )
    archived_path = document_path.with_name(
        f".{document_id}.{uuid4().hex}.deleting"
    )
    moved = False
    deleted = False

    try:
        document_path.replace(archived_path)
        moved = True

        with get_connection(active_settings) as connection:
            cursor = connection.execute(
                "DELETE FROM documents WHERE id = ?",
                (document_id,),
            )
            if cursor.rowcount == 0:
                raise DocumentNotFoundError(
                    f"Document {document_id!r} was not found."
                )

            connection.execute(
                "UPDATE notebooks SET updated_at = ? WHERE id = ?",
                (
                    datetime.now(timezone.utc).isoformat(),
                    row["notebook_id"],
                ),
            )

        from app.vector_store.service import delete_document_chunks

        delete_document_chunks(document_id, active_settings)
        deleted = True
    finally:
        if moved and archived_path.exists():
            if deleted:
                archived_path.unlink()
            else:
                archived_path.replace(document_path)
                
def _chunk_from_row(row: sqlite3.Row) -> StoredChunk:
    return StoredChunk(
        id=row["id"],
        document_id=row["document_id"],
        chunk_index=row["chunk_index"],
        page_number=row["page_number"],
        text=row["text"],
    )


def process_document(
    document_id: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    settings: Settings | None = None,
) -> list[StoredChunk]:
    active_settings = settings if settings is not None else Settings()

    with get_connection(active_settings) as connection:
        document_row = connection.execute(
            """
            SELECT id, notebook_id, original_filename
            FROM documents
            WHERE id = ?
            """,
            (document_id,),
        ).fetchone()

    if document_row is None:
        raise DocumentNotFoundError(
            f"Document {document_id!r} was not found."
        )

    document_path = _document_file_path(
        active_settings,
        document_row["notebook_id"],
        document_row["id"],
        document_row["original_filename"],
    )
    pages = extract_document(
        document_row["original_filename"],
        document_path.read_bytes(),
    )
    chunks = chunk_pages(pages, chunk_size, chunk_overlap)

    if not chunks:
        raise ValueError("The document produced no text chunks.")

    stored_chunks = [
        StoredChunk(
            id=f"{document_id}_{chunk.index}",
            document_id=document_id,
            chunk_index=chunk.index,
            page_number=chunk.page_number,
            text=chunk.text,
        )
        for chunk in chunks
    ]

    from app.vector_store.service import index_document_chunks

    with get_connection(active_settings) as connection:
        document_exists = connection.execute(
            "SELECT id FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if document_exists is None:
            raise DocumentNotFoundError(
                f"Document {document_id!r} was not found."
            )

        connection.execute(
            "DELETE FROM chunks WHERE document_id = ?",
            (document_id,),
        )
        connection.executemany(
            """
            INSERT INTO chunks (
                id, document_id, chunk_index, page_number, text
            ) VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    chunk.id,
                    chunk.document_id,
                    chunk.chunk_index,
                    chunk.page_number,
                    chunk.text,
                )
                for chunk in stored_chunks
            ],
        )
        connection.execute(
            """
            UPDATE documents
            SET status = 'pending', error_message = NULL
            WHERE id = ?
            """,
            (document_id,),
        )

    index_document_chunks(
        notebook_id=document_row["notebook_id"],
        document_id=document_id,
        chunks=stored_chunks,
        settings=active_settings,
    )

    with get_connection(active_settings) as connection:
        connection.execute(
            """
            UPDATE documents
            SET status = 'ready', error_message = NULL
            WHERE id = ?
            """,
            (document_id,),
        )

    return stored_chunks


def list_chunks(
    document_id: str,
    settings: Settings | None = None,
) -> list[StoredChunk]:
    with get_connection(settings) as connection:
        document_row = connection.execute(
            "SELECT id FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if document_row is None:
            raise DocumentNotFoundError(
                f"Document {document_id!r} was not found."
            )

        rows = connection.execute(
            """
            SELECT id, document_id, chunk_index, page_number, text
            FROM chunks
            WHERE document_id = ?
            ORDER BY chunk_index ASC
            """,
            (document_id,),
        ).fetchall()

    return [_chunk_from_row(row) for row in rows]