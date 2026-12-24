from pathlib import Path

import pytest

from app.chat.service import (
    add_chat_message,
    list_chat_messages,
)
from app.core.config import Settings
from app.database.schema import initialize_database
from app.notebooks.service import (
    NotebookNotFoundError,
    create_notebook,
)


def test_chat_messages_are_persisted_in_order(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    notebook = create_notebook("Research", settings=settings)

    first = add_chat_message(
        notebook.id,
        "user",
        "What does the source say?",
        settings,
    )
    second = add_chat_message(
        notebook.id,
        "assistant",
        "It describes a local RAG pipeline.",
        settings,
    )

    assert list_chat_messages(notebook.id, settings) == [first, second]


def test_chat_messages_are_isolated_by_notebook(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    first_notebook = create_notebook("First", settings=settings)
    second_notebook = create_notebook("Second", settings=settings)

    add_chat_message(
        first_notebook.id,
        "user",
        "First notebook question",
        settings,
    )
    add_chat_message(
        second_notebook.id,
        "assistant",
        "Second notebook answer",
        settings,
    )

    first_messages = list_chat_messages(first_notebook.id, settings)
    second_messages = list_chat_messages(second_notebook.id, settings)

    assert len(first_messages) == 1
    assert first_messages[0].role == "user"
    assert len(second_messages) == 1
    assert second_messages[0].role == "assistant"


def test_chat_messages_reject_invalid_values(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    notebook = create_notebook("Research", settings=settings)

    with pytest.raises(ValueError, match="must be 'user' or 'assistant'"):
        add_chat_message(
            notebook.id,
            "system",
            "Invalid role",
            settings,
        )

    with pytest.raises(ValueError, match="cannot be empty"):
        add_chat_message(
            notebook.id,
            "user",
            "  ",
            settings,
        )


def test_chat_messages_reject_missing_notebook(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)

    with pytest.raises(NotebookNotFoundError, match="was not found"):
        list_chat_messages("missing-id", settings)