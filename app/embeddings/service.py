from collections.abc import Sequence
from functools import lru_cache

from sentence_transformers import SentenceTransformer


MODEL_NAME = "intfloat/multilingual-e5-small"
EMBEDDING_DIMENSION = 384


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME, device="cpu")


def _encode(texts: Sequence[str], prefix: str) -> list[list[float]]:
    if not texts:
        return []

    prefixed_texts: list[str] = []
    for index, text in enumerate(texts):
        if not text.strip():
            raise ValueError(f"Text at index {index} must not be empty.")
        prefixed_texts.append(f"{prefix}{text.strip()}")

    embeddings = _load_model().encode(
        prefixed_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = embeddings.tolist()

    if len(vectors) != len(prefixed_texts) or any(
        len(vector) != EMBEDDING_DIMENSION for vector in vectors
    ):
        raise RuntimeError(
            f"Expected {EMBEDDING_DIMENSION}-dimensional embeddings."
        )

    return vectors


def embed_documents(texts: Sequence[str]) -> list[list[float]]:
    return _encode(texts, "passage: ")


def embed_query(query: str) -> list[float]:
    return _encode([query], "query: ")[0]