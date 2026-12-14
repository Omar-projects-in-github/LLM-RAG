import sqlite3
from collections.abc import Generator
from contextlib import contextmanager

from app.core.config import Settings


@contextmanager
def get_connection(
    settings: Settings | None = None,
) -> Generator[sqlite3.Connection, None, None]:
    active_settings = settings if settings is not None else Settings()
    active_settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(active_settings.sqlite_path)
    connection.row_factory = sqlite3.Row

    try:
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()