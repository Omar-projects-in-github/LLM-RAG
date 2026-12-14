from pathlib import Path

from app.core.config import Settings
from app.database.connection import get_connection
from app.database.schema import initialize_database

def test_initialize_database_creates_notebooks_table(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)

    with get_connection(settings) as connection:
        row = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = ? AND name = ?",
            ("table", "notebooks"),
        ).fetchone()

    assert row is not None