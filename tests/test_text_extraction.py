import pytest

from app.ingestion.text import extract_text_document


def test_extracts_and_normalizes_markdown() -> None:
    content = (
        b"\xef\xbb\xbf# Heading  \r\n\r\n"
        b"First paragraph.\r\n\r\n\r\nSecond paragraph."
    )

    pages = extract_text_document("notes.MD", content)

    assert len(pages) == 1
    assert pages[0].page_number is None
    assert pages[0].text == (
        "# Heading\n\nFirst paragraph.\n\nSecond paragraph."
    )


def test_rejects_unsupported_document_extension() -> None:
    with pytest.raises(
        ValueError,
        match="Unsupported text document extension",
    ):
        extract_text_document("scan.pdf", b"not a PDF")


def test_rejects_empty_text_document() -> None:
    with pytest.raises(
        ValueError,
        match="contains no readable text",
    ):
        extract_text_document("empty.txt", b" \r\n \n")


def test_rejects_invalid_utf8() -> None:
    with pytest.raises(UnicodeDecodeError):
        extract_text_document("bad.txt", b"\xff\xfe\xff")