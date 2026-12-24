from app.core.config import Settings
from app.database.connection import get_connection


def initialize_database(settings: Settings | None = None) -> None:
    with get_connection(settings) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS notebooks (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL CHECK (length(trim(title)) > 0),
                description TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                notebook_id TEXT NOT NULL,
                original_filename TEXT NOT NULL
                    CHECK (length(trim(original_filename)) > 0),
                file_hash TEXT NOT NULL,
                status TEXT NOT NULL
                    CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
                page_count INTEGER CHECK (page_count IS NULL OR page_count >= 0),
                error_message TEXT,
                uploaded_at TEXT NOT NULL,
                FOREIGN KEY (notebook_id)
                    REFERENCES notebooks(id)
                    ON DELETE CASCADE,
                UNIQUE (notebook_id, file_hash)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
                page_number INTEGER CHECK (
                    page_number IS NULL OR page_number > 0
                ),
                text TEXT NOT NULL CHECK (length(trim(text)) > 0),
                FOREIGN KEY (document_id)
                    REFERENCES documents(id)
                    ON DELETE CASCADE,
                UNIQUE (document_id, chunk_index)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id TEXT PRIMARY KEY,
                notebook_id TEXT NOT NULL,
                role TEXT NOT NULL
                    CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL
                    CHECK (length(trim(content)) > 0),
                created_at TEXT NOT NULL,
                FOREIGN KEY (notebook_id)
                    REFERENCES notebooks(id)
                    ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_chat_messages_notebook_created
            ON chat_messages(notebook_id, created_at, id)
            """
        )