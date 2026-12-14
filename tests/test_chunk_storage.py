from pathlib import Path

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


def test_process_document_persists_chunks(tmp_path: Path) -> None:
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

    assert status == "pending"


def test_reprocessing_replaces_existing_chunks(tmp_path: Path) -> None:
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


def test_deleting_document_cascades_to_chunks(tmp_path: Path) -> None:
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