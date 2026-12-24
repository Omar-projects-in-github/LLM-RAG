from pathlib import Path

import pytest
from app.core.config import Settings
from app.database.connection import get_connection
from app.database.schema import initialize_database
from app.ingestion.service import (
    add_document,
    delete_document,
    list_chunks,
    process_document,
    list_documents,
)
from app.notebooks.service import create_notebook
from app.vector_store import service as vector_service

@pytest.fixture
def mock_vector_indexing(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, str, int]]:
    indexed: list[tuple[str, str, int]] = []

    def fake_index_document_chunks(
        notebook_id: str,
        document_id: str,
        chunks: list[object],
        settings: Settings | None = None,
    ) -> int:
        indexed.append((notebook_id, document_id, len(chunks)))
        return len(chunks)

    monkeypatch.setattr(
        vector_service,
        "index_document_chunks",
        fake_index_document_chunks,
    )
    return indexed

def test_process_document_persists_chunks(
    tmp_path: Path,
    mock_vector_indexing: list[tuple[str, str, int]],
    ) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    notebook = create_notebook("Research", settings=settings)
    document = add_document(
        notebook.id,
        "notes.txt",
        b"abcdefghij klmnopqrst",
        settings,
    )
    
    assert list_documents(notebook.id, settings)[0].chunk_count == 0

    chunks = process_document(
        document.id,
        chunk_size=10,
        chunk_overlap=2,
        settings=settings,
    )

    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]
    assert all(chunk.page_number is None for chunk in chunks)
    assert list_chunks(document.id, settings) == chunks
    assert list_documents(notebook.id, settings)[0].chunk_count == len(chunks)

    with get_connection(settings) as connection:
        status = connection.execute(
            "SELECT status FROM documents WHERE id = ?",
            (document.id,),
        ).fetchone()["status"]

    assert status == "ready"
    assert mock_vector_indexing == [
        (notebook.id, document.id, len(chunks))
    ]


def test_reprocessing_replaces_existing_chunks(
    tmp_path: Path,
    mock_vector_indexing: list[tuple[str, str, int]],
    ) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    notebook = create_notebook("Research", settings=settings)
    document = add_document(
        notebook.id,
        "notes.txt",
        b"abcdefghij klmnopqrst",
        settings,
    )

    first_chunks = process_document(
        document.id,
        chunk_size=10,
        chunk_overlap=2,
        settings=settings,
    )
    second_chunks = process_document(
        document.id,
        chunk_size=10,
        chunk_overlap=2,
        settings=settings,
    )

    assert first_chunks == second_chunks
    assert list_chunks(document.id, settings) == second_chunks


def test_deleting_document_cascades_to_chunks(
    tmp_path: Path,
    mock_vector_indexing: list[tuple[str, str, int]],
    ) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    notebook = create_notebook("Research", settings=settings)
    document = add_document(
        notebook.id,
        "notes.txt",
        b"Text to chunk.",
        settings,
    )
    process_document(document.id, settings=settings)

    delete_document(document.id, settings)

    with get_connection(settings) as connection:
        chunk_count = connection.execute(
            "SELECT COUNT(*) FROM chunks WHERE document_id = ?",
            (document.id,),
        ).fetchone()[0]

    assert chunk_count == 0
    
def test_failed_indexing_keeps_document_pending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    notebook = create_notebook("Research", settings=settings)
    document = add_document(
        notebook.id,
        "notes.txt",
        b"Text to prepare.",
        settings,
    )

    def fail_indexing(*args: object, **kwargs: object) -> int:
        raise RuntimeError("Indexing failed.")

    monkeypatch.setattr(
        vector_service,
        "index_document_chunks",
        fail_indexing,
    )

    with pytest.raises(RuntimeError, match="Indexing failed"):
        process_document(document.id, settings=settings)

    stored_document = list_documents(notebook.id, settings)[0]
    assert stored_document.status == "pending"
    assert stored_document.chunk_count > 0