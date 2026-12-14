import pytest

from app.ingestion.chunking import chunk_pages, split_text
from app.ingestion.text import ExtractedPage


def test_split_text_uses_configured_overlap() -> None:
    chunks = split_text("abcdefghij", chunk_size=6, chunk_overlap=2)

    assert chunks == ["abcdef", "efghij"]


def test_chunk_pages_preserves_page_numbers_and_global_indexes() -> None:
    pages = [
        ExtractedPage(page_number=3, text="abcdefghij"),
        ExtractedPage(page_number=None, text="klmnopqrst"),
    ]

    chunks = chunk_pages(pages, chunk_size=6, chunk_overlap=2)

    assert [chunk.index for chunk in chunks] == [0, 1, 2, 3]
    assert [chunk.page_number for chunk in chunks] == [3, 3, None, None]
    assert [chunk.text for chunk in chunks] == [
        "abcdef",
        "efghij",
        "klmnop",
        "opqrst",
    ]


def test_split_text_returns_empty_list_for_blank_text() -> None:
    assert split_text(" \n  ", chunk_size=10, chunk_overlap=2) == []


def test_split_text_rejects_invalid_chunk_settings() -> None:
    with pytest.raises(ValueError, match="chunk_size must be greater than zero"):
        split_text("text", chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError, match="chunk_overlap must be non-negative"):
        split_text("text", chunk_size=5, chunk_overlap=5)