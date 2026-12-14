from io import BytesIO

from docx import Document
import pytest

from app.ingestion.docx import extract_docx_document


def create_docx() -> bytes:
    document = Document()
    document.add_paragraph("Opening paragraph")

    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Item"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "GPU"
    table.cell(1, 1).text = "GTX 1650"

    document.add_paragraph("Closing paragraph")

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_extracts_docx_paragraphs_and_tables_in_order() -> None:
    pages = extract_docx_document("notes.DOCX", create_docx())

    assert len(pages) == 1
    assert pages[0].page_number is None
    assert pages[0].text == (
        "Opening paragraph\n"
        "Item | Value\n"
        "GPU | GTX 1650\n"
        "Closing paragraph"
    )


def test_rejects_non_docx_filename() -> None:
    with pytest.raises(ValueError, match="filename must end with .docx"):
        extract_docx_document("notes.txt", b"not a DOCX")


def test_rejects_malformed_docx_bytes() -> None:
    with pytest.raises(ValueError, match="not a readable DOCX"):
        extract_docx_document("broken.docx", b"not a DOCX")


def test_rejects_docx_without_extractable_text() -> None:
    buffer = BytesIO()
    Document().save(buffer)

    with pytest.raises(ValueError, match="contains no extractable text"):
        extract_docx_document("blank.docx", buffer.getvalue())