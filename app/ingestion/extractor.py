from pathlib import PurePath

from app.ingestion.docx import extract_docx_document
from app.ingestion.pdf import extract_pdf_document
from app.ingestion.text import ExtractedPage, extract_text_document


def extract_document(
    filename: str,
    content: bytes,
) -> list[ExtractedPage]:
    suffix = PurePath(filename).suffix.casefold()

    if suffix in {".txt", ".md", ".markdown"}:
        return extract_text_document(filename, content)
    if suffix == ".pdf":
        return extract_pdf_document(filename, content)
    if suffix == ".docx":
        return extract_docx_document(filename, content)

    supported = ".docx, .markdown, .md, .pdf, .txt"
    raise ValueError(
        f"Unsupported document extension {suffix!r}. "
        f"Supported extensions: {supported}."
    )