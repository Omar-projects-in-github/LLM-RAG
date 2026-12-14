from pathlib import PurePath

import pymupdf

from app.ingestion.text import ExtractedPage, normalize_text


def extract_pdf_document(
    filename: str,
    content: bytes,
) -> list[ExtractedPage]:
    if PurePath(filename).suffix.casefold() != ".pdf":
        raise ValueError("The document filename must end with .pdf.")

    try:
        with pymupdf.open(stream=content, filetype="pdf") as document:
            if document.is_encrypted:
                raise ValueError("Encrypted PDF files are not supported yet.")

            extracted_pages: list[ExtractedPage] = []

            for page_number, page in enumerate(document, start=1):
                page_text = normalize_text(page.get_text("text"))
                if page_text:
                    extracted_pages.append(
                        ExtractedPage(
                            page_number=page_number,
                            text=page_text,
                        )
                    )
    except pymupdf.FileDataError as error:
        raise ValueError("The uploaded file is not a readable PDF.") from error

    if not extracted_pages:
        raise ValueError("The PDF contains no extractable text.")

    return extracted_pages