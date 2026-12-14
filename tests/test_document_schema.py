import sqlite3
from pathlib import Path

import pytest

from app.core.config import Settings
from app.database.connection import get_connection
from app.database.schema import initialize_database
from app.notebooks.service import create_notebook, delete_notebook


def test_document_hash_is_unique_per_notebook_and_delete_cascades(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    notebook = create_notebook("Research", settings=settings)

    with get_connection(settings) as connection:
        connection.execute(
            """
            INSERT INTO documents (
                id, notebook_id, original_filename, file_hash,
                status, page_count, error_message, uploaded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "doc-1",
                notebook.id,
                "paper.txt",
                "same-hash",
                "ready",
                None,
                None,
                "2026-01-01T00:00:00+00:00",
            ),
        )

    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(settings) as connection:
            connection.execute(
                """
                INSERT INTO documents (
                    id, notebook_id, original_filename, file_hash,
                    status, page_count, error_message, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "doc-2",
                    notebook.id,
                    "copy.txt",
                    "same-hash",
                    "ready",
                    None,
                    None,
                    "2026-01-02T00:00:00+00:00",
                ),
            )

    delete_notebook(notebook.id, settings)

    with get_connection(settings) as connection:
        remaining_documents = connection.execute(
            "SELECT COUNT(*) FROM documents WHERE notebook_id = ?",
            (notebook.id,),
        ).fetchone()[0]

    assert remaining_documents == 0