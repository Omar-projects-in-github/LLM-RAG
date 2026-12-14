import pymupdf
import pytest

from app.ingestion.pdf import extract_pdf_document


def create_pdf(*page_texts: str) -> bytes:
    document = pymupdf.open()

    try:
        for page_text in page_texts:
            page = document.new_page()
            if page_text:
                page.insert_text((72, 72), page_text)

        return document.tobytes()
    finally:
        document.close()


def test_extracts_each_pdf_page_with_real_page_numbers() -> None:
    content = create_pdf("First page text", "Second page text")

    pages = extract_pdf_document("report.PDF", content)

    assert [page.page_number for page in pages] == [1, 2]
    assert pages[0].text == "First page text"
    assert pages[1].text == "Second page text"


def test_rejects_non_pdf_filename() -> None:
    with pytest.raises(ValueError, match="filename must end with .pdf"):
        extract_pdf_document("notes.txt", b"not a PDF")


def test_rejects_malformed_pdf_bytes() -> None:
    with pytest.raises(ValueError, match="not a readable PDF"):
        extract_pdf_document("broken.pdf", b"not a PDF")


def test_rejects_pdf_without_extractable_text() -> None:
    content = create_pdf("")

    with pytest.raises(ValueError, match="contains no extractable text"):
        extract_pdf_document("blank.pdf", content)