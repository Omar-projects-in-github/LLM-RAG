from io import BytesIO
from pathlib import PurePath
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.ingestion.text import ExtractedPage, normalize_text


def _extract_table_text(table: Table) -> str:
    table_rows = [
        " | ".join(normalize_text(cell.text) for cell in row.cells)
        for row in table.rows
    ]
    return "\n".join(row for row in table_rows if row.strip())


def extract_docx_document(
    filename: str,
    content: bytes,
) -> list[ExtractedPage]:
    if PurePath(filename).suffix.casefold() != ".docx":
        raise ValueError("The document filename must end with .docx.")

    try:
        document = Document(BytesIO(content))
    except (PackageNotFoundError, BadZipFile) as error:
        raise ValueError(
            "The uploaded file is not a readable DOCX document."
        ) from error

    content_blocks: list[str] = []

    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            block_text = normalize_text(block.text)
        elif isinstance(block, Table):
            block_text = _extract_table_text(block)
        else:
            continue

        if block_text:
            content_blocks.append(block_text)

    extracted_text = normalize_text("\n".join(content_blocks))

    if not extracted_text:
        raise ValueError("The DOCX document contains no extractable text.")

    return [ExtractedPage(page_number=None, text=extracted_text)]