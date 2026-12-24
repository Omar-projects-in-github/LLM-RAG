from pathlib import Path

from app.core.config import Settings
from app.database.schema import initialize_database
from app.ingestion.service import (
    add_document,
    list_chunks,
    process_document,
)
from app.notebooks.service import create_notebook
from app.retrieval.bm25 import search_bm25_notebook


def test_bm25_search_returns_matching_notebook_chunk(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path)
    initialize_database(settings)
    notebook = create_notebook("Research", settings=settings)
    document = add_document(
        notebook.id,
        "notes.txt",
        b"The local database stores notebook metadata.",
        settings,
    )
    process_document(
        document.id,
        chunk_size=20,
        chunk_overlap=2,
        settings=settings,
    )

    results = search_bm25_notebook(
        notebook.id,
        "local database",
        top_k=3,
        settings=settings,
    )

    assert results
    assert results[0].document_id == document.id
    assert "database" in results[0].text.casefold()
    assert results[0].score > 0