from pathlib import Path

import pytest

from app.core.config import Settings
from app.retrieval import hybrid
from app.retrieval.bm25 import BM25Result
from app.vector_store.service import SearchResult


def test_hybrid_search_fuses_semantic_and_bm25_ranks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path)

    monkeypatch.setattr(
        hybrid,
        "search_notebook",
        lambda notebook_id, query, top_k, settings: [
            SearchResult(
                chunk_id="chunk-a",
                document_id="document-1",
                chunk_index=0,
                page_number=1,
                text="Semantic match",
                distance=0.10,
            ),
            SearchResult(
                chunk_id="chunk-b",
                document_id="document-1",
                chunk_index=1,
                page_number=2,
                text="Semantic only",
                distance=0.20,
            ),
        ],
    )
    monkeypatch.setattr(
        hybrid,
        "search_bm25_notebook",
        lambda notebook_id, query, top_k, settings: [
            BM25Result(
                chunk_id="chunk-a",
                document_id="document-1",
                chunk_index=0,
                page_number=1,
                text="Semantic match",
                score=4.0,
            ),
            BM25Result(
                chunk_id="chunk-c",
                document_id="document-1",
                chunk_index=2,
                page_number=3,
                text="BM25 only",
                score=3.0,
            ),
        ],
    )

    results = hybrid.hybrid_search_notebook(
        "notebook-1",
        "test query",
        top_k=3,
        settings=settings,
    )

    assert results[0].chunk_id == "chunk-a"
    assert results[0].semantic_distance == 0.10
    assert results[0].bm25_score == 4.0
    assert {result.chunk_id for result in results} == {
        "chunk-a",
        "chunk-b",
        "chunk-c",
    }


def test_hybrid_search_rejects_empty_query(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Search query cannot be empty"):
        hybrid.hybrid_search_notebook(
            "notebook-1",
            "  ",
            settings=Settings(data_dir=tmp_path),
        )