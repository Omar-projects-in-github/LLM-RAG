import re
from dataclasses import dataclass
from pathlib import PurePath


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int | None
    text: str


def normalize_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = "\n".join(line.rstrip() for line in normalized.split("\n"))
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def extract_text_document(filename: str, content: bytes) -> list[ExtractedPage]:
    suffix = PurePath(filename).suffix.casefold()
    supported_extensions = {".txt", ".md", ".markdown"}

    if suffix not in supported_extensions:
        allowed = ", ".join(sorted(supported_extensions))
        raise ValueError(
            f"Unsupported text document extension {suffix!r}. "
            f"Supported: {allowed}."
        )

    decoded_text = content.decode("utf-8-sig")
    normalized_text = normalize_text(decoded_text)

    if not normalized_text:
        raise ValueError("The document contains no readable text.")

    return [ExtractedPage(page_number=None, text=normalized_text)]