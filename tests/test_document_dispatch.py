from io import BytesIO

from docx import Document
import pymupdf
import pytest

from app.ingestion.extractor import extract_document


def create_pdf() -> bytes:
    document = pymupdf.open()

    try:
        page = document.new_page()
        page.insert_text((72, 72), "PDF dispatcher text")
        return document.tobytes()
    finally:
        document.close()


def create_docx() -> bytes:
    document = Document()
    document.add_paragraph("DOCX dispatcher text")

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_dispatches_text_file() -> None:
    pages = extract_document("notes.TXT", b"Text dispatcher content")

    assert pages[0].text == "Text dispatcher content"
    assert pages[0].page_number is None


def test_dispatches_pdf_file() -> None:
    pages = extract_document("notes.pdf", create_pdf())

    assert pages[0].text == "PDF dispatcher text"
    assert pages[0].page_number == 1


def test_dispatches_docx_file() -> None:
    pages = extract_document("notes.docx", create_docx())

    assert pages[0].text == "DOCX dispatcher text"
    assert pages[0].page_number is None


def test_rejects_unsupported_extension() -> None:
    with pytest.raises(ValueError, match="Unsupported document extension"):
        extract_document("image.png", b"image")