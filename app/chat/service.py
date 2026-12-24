import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from app.core.config import Settings
from app.database.connection import get_connection
from app.notebooks.service import NotebookNotFoundError


@dataclass(frozen=True)
class ChatMessage:
    id: str
    notebook_id: str
    role: str
    content: str
    created_at: str


def _chat_message_from_row(row: sqlite3.Row) -> ChatMessage:
    return ChatMessage(
        id=row["id"],
        notebook_id=row["notebook_id"],
        role=row["role"],
        content=row["content"],
        created_at=row["created_at"],
    )


def add_chat_message(
    notebook_id: str,
    role: str,
    content: str,
    settings: Settings | None = None,
) -> ChatMessage:
    if role not in ("user", "assistant"):
        raise ValueError("Chat role must be 'user' or 'assistant'.")

    normalized_content = content.strip()
    if not normalized_content:
        raise ValueError("Chat message cannot be empty.")

    message = ChatMessage(
        id=str(uuid4()),
        notebook_id=notebook_id,
        role=role,
        content=normalized_content,
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    with get_connection(settings) as connection:
        notebook_row = connection.execute(
            "SELECT id FROM notebooks WHERE id = ?",
            (notebook_id,),
        ).fetchone()
        if notebook_row is None:
            raise NotebookNotFoundError(
                f"Notebook {notebook_id!r} was not found."
            )

        connection.execute(
            """
            INSERT INTO chat_messages (
                id, notebook_id, role, content, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                message.id,
                message.notebook_id,
                message.role,
                message.content,
                message.created_at,
            ),
        )

        connection.execute(
            "UPDATE notebooks SET updated_at = ? WHERE id = ?",
            (message.created_at, notebook_id),
        )

    return message


def list_chat_messages(
    notebook_id: str,
    settings: Settings | None = None,
) -> list[ChatMessage]:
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
            SELECT id, notebook_id, role, content, created_at
            FROM chat_messages
            WHERE notebook_id = ?
            ORDER BY created_at ASC, id ASC
            """,
            (notebook_id,),
        ).fetchall()

    return [_chat_message_from_row(row) for row in rows]