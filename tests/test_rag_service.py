from pathlib import Path

import pytest

from app.core.config import Settings
from app.rag import service as rag_service
from app.retrieval.hybrid import HybridResult


class FakeDocument:
    id = "document-1"
    original_filename = "research.pdf"


def test_build_rag_messages_contains_grounded_context(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path)

    monkeypatch.setattr(
        rag_service,
        "list_documents",
        lambda notebook_id, active_settings: [FakeDocument()],
    )
    monkeypatch.setattr(
        rag_service,
        "hybrid_search_notebook",
        lambda notebook_id, query, top_k, settings: [
            HybridResult(
                chunk_id="document-1_0",
                document_id="document-1",
                chunk_index=0,
                page_number=4,
                text="The project uses a local RAG pipeline.",
                rrf_score=0.032,
                semantic_distance=0.12,
                bm25_score=3.5,
            )
        ],
    )

    messages, context = rag_service.build_rag_messages(
        "notebook-1",
        "What architecture is used?",
        settings=settings,
    )

    assert len(context) == 1
    assert context[0].source_name == "research.pdf"
    assert context[0].page_number == 4
    assert "Answer only from the provided context" in messages[0].content
    assert "[Source: research.pdf, page 4]" in messages[1].content
    assert "The project uses a local RAG pipeline." in messages[1].content
    assert "What architecture is used?" in messages[1].content
    assert context[0].rrf_score == 0.032
    assert context[0].semantic_distance == 0.12
    assert context[0].bm25_score == 3.5


def test_build_rag_messages_handles_no_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path)

    monkeypatch.setattr(
        rag_service,
        "list_documents",
        lambda notebook_id, active_settings: [],
    )
    monkeypatch.setattr(
        rag_service,
        "hybrid_search_notebook",
        lambda notebook_id, query, top_k, settings: [],
    )

    messages, context = rag_service.build_rag_messages(
        "notebook-1",
        "Explain this project",
        settings=settings,
    )

    assert context == []
    assert "No indexed sources are available" in messages[0].content
    assert "No indexed context was retrieved." in messages[1].content