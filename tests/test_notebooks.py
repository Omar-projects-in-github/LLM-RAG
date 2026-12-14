from pathlib import Path

import pytest

from app.core.config import Settings
from app.database.schema import initialize_database
from app.notebooks.service import (
    NotebookNotFoundError,
    create_notebook,
    delete_notebook,
    list_notebooks,
    rename_notebook,
)


def test_create_notebook_saves_trimmed_values(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)

    notebook = create_notebook(
        "  Research notes  ",
        "  Sources for my project  ",
        settings,
    )

    assert notebook.title == "Research notes"
    assert notebook.description == "Sources for my project"
    assert notebook.created_at == notebook.updated_at


def test_list_notebooks_returns_saved_notebooks(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    first = create_notebook("First", settings=settings)
    second = create_notebook("Second", settings=settings)

    notebooks = list_notebooks(settings)

    assert {notebook.id for notebook in notebooks} == {first.id, second.id}
    assert len(notebooks) == 2


def test_create_notebook_rejects_blank_title(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)

    with pytest.raises(ValueError, match="Notebook title cannot be empty"):
        create_notebook("   ", settings=settings)
        
def test_rename_notebook_updates_saved_notebook(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    original = create_notebook("Original", "Keep this", settings=settings)

    renamed = rename_notebook(original.id, "  Updated title  ", settings)

    assert renamed.id == original.id
    assert renamed.title == "Updated title"
    assert renamed.description == original.description
    assert renamed.created_at == original.created_at
    assert renamed.updated_at >= original.updated_at
    assert list_notebooks(settings) == [renamed]


def test_rename_notebook_rejects_blank_title(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    notebook = create_notebook("Original", settings=settings)

    with pytest.raises(ValueError, match="Notebook title cannot be empty"):
        rename_notebook(notebook.id, "   ", settings)

    assert list_notebooks(settings) == [notebook]


def test_rename_missing_notebook_raises(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)

    with pytest.raises(NotebookNotFoundError, match="was not found"):
        rename_notebook("missing-id", "New title", settings)


def test_delete_notebook_removes_saved_notebook(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    notebook = create_notebook("To delete", settings=settings)

    delete_notebook(notebook.id, settings)

    assert list_notebooks(settings) == []


def test_delete_missing_notebook_raises(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)

    with pytest.raises(NotebookNotFoundError, match="was not found"):
        delete_notebook("missing-id", settings)