from pathlib import Path

import pytest

from app.core.config import Settings
from app.ingestion.service import StoredChunk
from app.vector_store import service as vector_service
from app.vector_store.service import SearchResult


def test_indexing_persists_chunks_and_removes_stale_vectors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(data_dir=tmp_path)

    def fake_embed_documents(texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 383 for _ in texts]

    monkeypatch.setattr(
        vector_service,
        "embed_documents",
        fake_embed_documents,
    )

    chunks = [
        StoredChunk(
            id="document-1_0",
            document_id="document-1",
            chunk_index=0,
            page_number=2,
            text="First passage.",
        ),
        StoredChunk(
            id="document-1_1",
            document_id="document-1",
            chunk_index=1,
            page_number=None,
            text="Second passage.",
        ),
    ]

    assert vector_service.index_document_chunks(
        "notebook-1",
        "document-1",
        chunks,
        settings,
    ) == 2

    collection = vector_service._get_collection(str(settings.chroma_dir))
    records = collection.get(
        where={"document_id": "document-1"},
        include=["documents", "metadatas"],
    )

    assert set(records["ids"]) == {"document-1_0", "document-1_1"}
    metadata_by_id = dict(zip(records["ids"], records["metadatas"]))
    assert metadata_by_id["document-1_0"]["notebook_id"] == "notebook-1"
    assert metadata_by_id["document-1_0"]["page_number"] == 2
    assert "page_number" not in metadata_by_id["document-1_1"]

    assert vector_service.index_document_chunks(
        "notebook-1",
        "document-1",
        chunks[:1],
        settings,
    ) == 1

    updated_records = collection.get(
        where={"document_id": "document-1"},
        include=["documents"],
    )
    assert updated_records["ids"] == ["document-1_0"]
    assert updated_records["documents"] == ["First passage."]


def test_indexing_rejects_chunks_from_another_document(
    tmp_path: Path,
) -> None:
    chunk = StoredChunk(
        id="other-document_0",
        document_id="other-document",
        chunk_index=0,
        page_number=None,
        text="Passage.",
    )

    with pytest.raises(ValueError, match="must belong"):
        vector_service.index_document_chunks(
            "notebook-1",
            "document-1",
            [chunk],
            Settings(data_dir=tmp_path),
        )
        
def test_search_returns_only_matching_notebook_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(data_dir=tmp_path)
    vector = [1.0] + [0.0] * 383

    monkeypatch.setattr(
        vector_service,
        "embed_documents",
        lambda texts: [vector for _ in texts],
    )
    monkeypatch.setattr(vector_service, "embed_query", lambda query: vector)

    notebook_one_chunk = StoredChunk(
        id="document-1_0",
        document_id="document-1",
        chunk_index=0,
        page_number=3,
        text="Notebook one passage.",
    )
    notebook_two_chunk = StoredChunk(
        id="document-2_0",
        document_id="document-2",
        chunk_index=0,
        page_number=None,
        text="Notebook two passage.",
    )

    vector_service.index_document_chunks(
        "notebook-1",
        "document-1",
        [notebook_one_chunk],
        settings,
    )
    vector_service.index_document_chunks(
        "notebook-2",
        "document-2",
        [notebook_two_chunk],
        settings,
    )

    results = vector_service.search_notebook(
        "notebook-1",
        "Find the passage.",
        top_k=5,
        settings=settings,
    )

    assert results == [
        SearchResult(
            chunk_id="document-1_0",
            document_id="document-1",
            chunk_index=0,
            page_number=3,
            text="Notebook one passage.",
            distance=0.0,
        )
    ]


def test_search_rejects_non_positive_result_count() -> None:
    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        vector_service.search_notebook(
            "notebook-1",
            "Find a passage.",
            top_k=0,
        )
        
def test_deleting_document_removes_its_vectors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(data_dir=tmp_path)
    vector = [1.0] + [0.0] * 383

    monkeypatch.setattr(
        vector_service,
        "embed_documents",
        lambda texts: [vector for _ in texts],
    )

    chunk = StoredChunk(
        id="document-1_0",
        document_id="document-1",
        chunk_index=0,
        page_number=None,
        text="A passage.",
    )

    vector_service.index_document_chunks(
        "notebook-1",
        "document-1",
        [chunk],
        settings,
    )
    vector_service.delete_document_chunks("document-1", settings)

    records = vector_service._get_collection(
        str(settings.chroma_dir)
    ).get(
        where={"document_id": "document-1"},
        include=["metadatas"],
    )
    assert records["ids"] == []


def test_deleting_notebook_removes_all_its_vectors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(data_dir=tmp_path)
    vector = [1.0] + [0.0] * 383

    monkeypatch.setattr(
        vector_service,
        "embed_documents",
        lambda texts: [vector for _ in texts],
    )

    chunk = StoredChunk(
        id="document-1_0",
        document_id="document-1",
        chunk_index=0,
        page_number=None,
        text="A passage.",
    )

    vector_service.index_document_chunks(
        "notebook-1",
        "document-1",
        [chunk],
        settings,
    )
    vector_service.delete_notebook_chunks("notebook-1", settings)

    records = vector_service._get_collection(
        str(settings.chroma_dir)
    ).get(
        where={"notebook_id": "notebook-1"},
        include=["metadatas"],
    )
    assert records["ids"] == []