import hashlib
from pathlib import Path

import pytest

from app.core.config import Settings
from app.database.schema import initialize_database
from app.ingestion.service import (
    DocumentNotFoundError,
    DuplicateDocumentError,
    add_document,
    delete_document,
    list_documents,
)
from app.notebooks.service import (
    NotebookNotFoundError,
    create_notebook,
    delete_notebook,
)


def test_add_document_stores_file_metadata_and_hash(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    notebook = create_notebook("Research", settings=settings)
    content = b"A small research note."

    document = add_document(
        notebook.id,
        "notes.txt",
        content,
        settings,
    )

    stored_path = (
        settings.documents_dir
        / notebook.id
        / f"{document.id}.txt"
    )

    assert stored_path.read_bytes() == content
    assert document.file_hash == hashlib.sha256(content).hexdigest()
    assert document.status == "pending"
    assert list_documents(notebook.id, settings) == [document]


def test_add_document_rejects_duplicate_without_storing_second_file(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    notebook = create_notebook("Research", settings=settings)
    content = b"The same content."

    first = add_document(
        notebook.id,
        "first.txt",
        content,
        settings,
    )

    with pytest.raises(
        DuplicateDocumentError,
        match="already in this notebook",
    ):
        add_document(
            notebook.id,
            "second.txt",
            content,
            settings,
        )

    stored_directory = settings.documents_dir / notebook.id

    assert len(list_documents(notebook.id, settings)) == 1
    assert (stored_directory / f"{first.id}.txt").exists()
    assert len(list(stored_directory.iterdir())) == 1


def test_add_document_rejects_missing_notebook(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)

    with pytest.raises(NotebookNotFoundError, match="was not found"):
        add_document(
            "missing-id",
            "notes.txt",
            b"Some text",
            settings,
        )
        
def test_delete_document_removes_stored_file_and_record(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    notebook = create_notebook("Research", settings=settings)
    document = add_document(
        notebook.id,
        "notes.txt",
        b"A small note.",
        settings,
    )
    stored_path = (
        settings.documents_dir
        / notebook.id
        / f"{document.id}.txt"
    )

    delete_document(document.id, settings)

    assert not stored_path.exists()
    assert list_documents(notebook.id, settings) == []


def test_delete_document_rejects_missing_id(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)

    with pytest.raises(DocumentNotFoundError, match="was not found"):
        delete_document("missing-id", settings)


def test_delete_notebook_removes_document_files(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    notebook = create_notebook("Research", settings=settings)
    add_document(
        notebook.id,
        "notes.txt",
        b"A small note.",
        settings,
    )
    document_directory = settings.documents_dir / notebook.id

    delete_notebook(notebook.id, settings)

    assert not document_directory.exists()
    with pytest.raises(NotebookNotFoundError, match="was not found"):
        list_documents(notebook.id, settings)