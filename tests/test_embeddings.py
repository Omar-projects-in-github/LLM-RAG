import numpy as np
import pytest

from app.embeddings import service as embedding_service


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def encode(
        self,
        sentences: list[str],
        **kwargs: object,
    ) -> np.ndarray:
        self.calls.append((sentences, kwargs))
        embeddings = np.zeros(
            (len(sentences), embedding_service.EMBEDDING_DIMENSION),
            dtype=np.float32,
        )
        embeddings[:, 0] = 1.0
        return embeddings


def test_embedding_functions_use_task_prefixes_and_normalize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = FakeModel()
    monkeypatch.setattr(embedding_service, "_load_model", lambda: fake_model)

    document_vectors = embedding_service.embed_documents(["A passage."])
    query_vector = embedding_service.embed_query("A question?")

    assert len(document_vectors) == 1
    assert len(document_vectors[0]) == embedding_service.EMBEDDING_DIMENSION
    assert len(query_vector) == embedding_service.EMBEDDING_DIMENSION
    assert fake_model.calls[0][0] == ["passage: A passage."]
    assert fake_model.calls[1][0] == ["query: A question?"]
    assert fake_model.calls[0][1]["normalize_embeddings"] is True


def test_embedding_functions_reject_blank_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(embedding_service, "_load_model", lambda: FakeModel())

    with pytest.raises(ValueError, match="must not be empty"):
        embedding_service.embed_documents(["  "])

    with pytest.raises(ValueError, match="must not be empty"):
        embedding_service.embed_query("  ")


def test_embedding_documents_returns_empty_for_empty_input() -> None:
    assert embedding_service.embed_documents([]) == []