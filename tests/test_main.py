from pathlib import Path

from app.core.config import Settings
from app.database.connection import get_connection
from app.main import main


def test_main_initializes_database(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)

    main(settings)

    with get_connection(settings) as connection:
        row = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = ? AND name = ?",
            ("table", "notebooks"),
        ).fetchone()

    assert row is not None
    assert row["name"] == "notebooks"