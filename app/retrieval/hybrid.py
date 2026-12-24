from dataclasses import dataclass
from typing import Iterable

from app.core.config import Settings
from app.retrieval.bm25 import (
    BM25Result,
    search_bm25_notebook,
)
from app.vector_store.service import (
    SearchResult,
    search_notebook,
)


RRF_CONSTANT = 60


@dataclass(frozen=True)
class HybridResult:
    chunk_id: str
    document_id: str
    chunk_index: int
    page_number: int | None
    text: str
    rrf_score: float
    semantic_distance: float | None
    bm25_score: float | None


def _rrf_score(
    ranked_lists: Iterable[list[str]],
) -> dict[str, float]:
    scores: dict[str, float] = {}

    for ranked_ids in ranked_lists:
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            scores[chunk_id] = (
                scores.get(chunk_id, 0.0)
                + 1.0 / (RRF_CONSTANT + rank)
            )

    return scores

def hybrid_search_notebook(
    notebook_id: str,
    query: str,
    top_k: int = 5,
    settings: Settings | None = None,
) -> list[HybridResult]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    normalized_query = query.strip()
    if not normalized_query:
        raise ValueError("Search query cannot be empty.")

    candidate_count = max(top_k * 2, top_k)

    semantic_results: list[SearchResult] = search_notebook(
        notebook_id=notebook_id,
        query=normalized_query,
        top_k=candidate_count,
        settings=settings,
    )
    bm25_results: list[BM25Result] = search_bm25_notebook(
        notebook_id=notebook_id,
        query=normalized_query,
        top_k=candidate_count,
        settings=settings,
    )

    rrf_scores = _rrf_score(
        [
            [result.chunk_id for result in semantic_results],
            [result.chunk_id for result in bm25_results],
        ]
    )

    chunk_details: dict[str, dict[str, object]] = {}

    for result in semantic_results:
        chunk_details[result.chunk_id] = {
            "document_id": result.document_id,
            "chunk_index": result.chunk_index,
            "page_number": result.page_number,
            "text": result.text,
            "semantic_distance": result.distance,
            "bm25_score": None,
        }

    for result in bm25_results:
        details = chunk_details.setdefault(
            result.chunk_id,
            {
                "document_id": result.document_id,
                "chunk_index": result.chunk_index,
                "page_number": result.page_number,
                "text": result.text,
                "semantic_distance": None,
                "bm25_score": None,
            },
        )
        details["bm25_score"] = result.score

    results: list[HybridResult] = []

    for chunk_id, rrf_score in sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]:
        details = chunk_details[chunk_id]
        results.append(
            HybridResult(
                chunk_id=chunk_id,
                document_id=str(details["document_id"]),
                chunk_index=int(details["chunk_index"]),
                page_number=(
                    int(details["page_number"])
                    if details["page_number"] is not None
                    else None
                ),
                text=str(details["text"]),
                rrf_score=rrf_score,
                semantic_distance=(
                    float(details["semantic_distance"])
                    if details["semantic_distance"] is not None
                    else None
                ),
                bm25_score=(
                    float(details["bm25_score"])
                    if details["bm25_score"] is not None
                    else None
                ),
            )
        )

    return results