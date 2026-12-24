from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from app.core.config import Settings
from app.database.connection import get_connection

import shutil


@dataclass(frozen=True)
class Notebook:
    id: str
    title: str
    description: str | None
    created_at: str
    updated_at: str


def create_notebook(
    title: str,
    description: str | None = None,
    settings: Settings | None = None,
) -> Notebook:
    normalized_title = title.strip()
    if not normalized_title:
        raise ValueError("Notebook title cannot be empty.")

    normalized_description = (
        description.strip() if description is not None else None
    )
    if normalized_description == "":
        normalized_description = None

    timestamp = datetime.now(timezone.utc).isoformat()
    notebook = Notebook(
        id=str(uuid4()),
        title=normalized_title,
        description=normalized_description,
        created_at=timestamp,
        updated_at=timestamp,
    )

    with get_connection(settings) as connection:
        connection.execute(
            """
            INSERT INTO notebooks (
                id, title, description, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                notebook.id,
                notebook.title,
                notebook.description,
                notebook.created_at,
                notebook.updated_at,
            ),
        )

    return notebook


def list_notebooks(settings: Settings | None = None) -> list[Notebook]:
    with get_connection(settings) as connection:
        rows = connection.execute(
            """
            SELECT id, title, description, created_at, updated_at
            FROM notebooks
            ORDER BY updated_at DESC, id ASC
            """
        ).fetchall()

    return [
        Notebook(
            id=row["id"],
            title=row["title"],
            description=row["description"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
        for row in rows
    ]
    
class NotebookNotFoundError(LookupError):
    pass


def rename_notebook(
    notebook_id: str,
    title: str,
    settings: Settings | None = None,
) -> Notebook:
    normalized_title = title.strip()
    if not normalized_title:
        raise ValueError("Notebook title cannot be empty.")

    updated_at = datetime.now(timezone.utc).isoformat()
    with get_connection(settings) as connection:
        cursor = connection.execute(
            """
            UPDATE notebooks
            SET title = ?, updated_at = ?
            WHERE id = ?
            """,
            (normalized_title, updated_at, notebook_id),
        )
        if cursor.rowcount == 0:
            raise NotebookNotFoundError(
                f"Notebook {notebook_id!r} was not found."
            )

        row = connection.execute(
            """
            SELECT id, title, description, created_at, updated_at
            FROM notebooks
            WHERE id = ?
            """,
            (notebook_id,),
        ).fetchone()

    if row is None:
        raise NotebookNotFoundError(f"Notebook {notebook_id!r} was not found.")

    return Notebook(
        id=row["id"],
        title=row["title"],
        description=row["description"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def delete_notebook(
    notebook_id: str,
    settings: Settings | None = None,
) -> None:
    active_settings = settings if settings is not None else Settings()
    document_directory = active_settings.documents_dir / notebook_id
    archived_directory = active_settings.documents_dir / (
        f".{notebook_id}.{uuid4().hex}.deleting"
    )
    archived = False
    deleted = False

    try:
        with get_connection(active_settings) as connection:
            cursor = connection.execute(
                "DELETE FROM notebooks WHERE id = ?",
                (notebook_id,),
            )
            if cursor.rowcount == 0:
                raise NotebookNotFoundError(
                    f"Notebook {notebook_id!r} was not found."
                )

            if document_directory.exists():
                document_directory.replace(archived_directory)
                archived = True
                
        from app.vector_store.service import delete_notebook_chunks

        delete_notebook_chunks(notebook_id, active_settings)
        deleted = True
    finally:
        if archived and archived_directory.exists():
            if deleted:
                shutil.rmtree(archived_directory)
            else:
                archived_directory.replace(document_directory)