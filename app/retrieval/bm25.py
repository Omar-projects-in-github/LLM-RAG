import re
import sqlite3
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app.core.config import Settings
from app.database.connection import get_connection


@dataclass(frozen=True)
class BM25Result:
    chunk_id: str
    document_id: str
    chunk_index: int
    page_number: int | None
    text: str
    score: float


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def search_bm25_notebook(
    notebook_id: str,
    query: str,
    top_k: int = 5,
    settings: Settings | None = None,
) -> list[BM25Result]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    normalized_query = query.strip()
    if not normalized_query:
        raise ValueError("Search query cannot be empty.")

    with get_connection(settings) as connection:
        notebook_row = connection.execute(
            "SELECT id FROM notebooks WHERE id = ?",
            (notebook_id,),
        ).fetchone()
        if notebook_row is None:
            raise ValueError("Notebook was not found.")

        rows = connection.execute(
            """
            SELECT chunks.id, chunks.document_id, chunks.chunk_index,
                   chunks.page_number, chunks.text
            FROM chunks
            JOIN documents ON documents.id = chunks.document_id
            WHERE documents.notebook_id = ?
            ORDER BY chunks.document_id ASC, chunks.chunk_index ASC
            """,
            (notebook_id,),
        ).fetchall()

    if not rows:
        return []

    texts = [row["text"] for row in rows]
    tokenized_corpus = [_tokenize(text) for text in texts]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(_tokenize(normalized_query))

    ranked = sorted(
        enumerate(scores),
        key=lambda item: item[1],
        reverse=True,
    )

    results: list[BM25Result] = []
    for row_index, score in ranked[:top_k]:
        row = rows[row_index]
        results.append(
            BM25Result(
                chunk_id=row["id"],
                document_id=row["document_id"],
                chunk_index=row["chunk_index"],
                page_number=row["page_number"],
                text=row["text"],
                score=float(score),
            )
        )

    return results