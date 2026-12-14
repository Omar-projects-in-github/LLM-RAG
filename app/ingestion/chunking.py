from collections.abc import Sequence
from dataclasses import dataclass

from app.ingestion.text import ExtractedPage


@dataclass(frozen=True)
class TextChunk:
    index: int
    page_number: int | None
    text: str


def split_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size."
        )

    normalized_text = text.strip()
    if not normalized_text:
        return []

    chunks: list[str] = []
    start = 0

    while start < len(normalized_text):
        end = min(start + chunk_size, len(normalized_text))
        chunk = normalized_text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(normalized_text):
            break

        start = end - chunk_overlap

    return chunks


def chunk_pages(
    pages: Sequence[ExtractedPage],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    chunks: list[TextChunk] = []

    for page in pages:
        page_chunks = split_text(page.text, chunk_size, chunk_overlap)

        for chunk_text in page_chunks:
            chunks.append(
                TextChunk(
                    index=len(chunks),
                    page_number=page.page_number,
                    text=chunk_text,
                )
            )

    return chunks