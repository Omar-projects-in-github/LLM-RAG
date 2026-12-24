from dataclasses import dataclass

from app.core.config import Settings
from app.ingestion.service import list_documents
from app.llm.base import ChatMessage
from app.retrieval.hybrid import HybridResult, hybrid_search_notebook


@dataclass(frozen=True)
class RetrievedContext:
    source_name: str
    document_id: str
    chunk_index: int
    page_number: int | None
    text: str
    rrf_score: float
    semantic_distance: float | None
    bm25_score: float | None


def retrieve_context(
    notebook_id: str,
    query: str,
    top_k: int = 5,
    settings: Settings | None = None,
) -> list[RetrievedContext]:
    active_settings = settings if settings is not None else Settings()
    documents = list_documents(notebook_id, active_settings)
    filename_by_document_id = {
        document.id: document.original_filename
        for document in documents
    }

    matches: list[HybridResult] = hybrid_search_notebook(
        notebook_id=notebook_id,
        query=query,
        top_k=top_k,
        settings=active_settings,
    )

    return [
        RetrievedContext(
            source_name=filename_by_document_id.get(
                match.document_id,
                match.document_id,
            ),
            document_id=match.document_id,
            chunk_index=match.chunk_index,
            page_number=match.page_number,
            text=match.text,
            rrf_score=match.rrf_score,
            semantic_distance=match.semantic_distance,
            bm25_score=match.bm25_score,
        )
        for match in matches
    ]


def build_rag_messages(
    notebook_id: str,
    query: str,
    top_k: int = 5,
    settings: Settings | None = None,
) -> tuple[list[ChatMessage], list[RetrievedContext]]:
    context = retrieve_context(
        notebook_id,
        query,
        top_k,
        settings,
    )

    if not context:
        system_content = (
            "You answer questions using local project context. "
            "No indexed sources are available for this notebook. "
            "Tell the user that they need to add and index sources."
        )
        context_text = "No indexed context was retrieved."
    else:
        system_content = (
            "Answer only from the provided context. "
            "Do not claim that something is true unless it appears in the "
            "context. If the context is insufficient, say that explicitly. "
            "Cite sources using [Source: filename, page X] or "
            "[Source: filename, chunk Y]."
        )
        context_blocks: list[str] = []

        for index, item in enumerate(context, start=1):
            if item.page_number is not None:
                location = f"page {item.page_number}"
            else:
                location = f"chunk {item.chunk_index + 1}"

            context_blocks.append(
                f"[Context {index}] "
                f"[Source: {item.source_name}, {location}]\n"
                f"{item.text}"
            )

        context_text = "\n\n".join(context_blocks)

    messages = [
        ChatMessage(role="system", content=system_content),
        ChatMessage(
            role="user",
            content=(
                f"Retrieved context:\n{context_text}\n\n"
                f"Question:\n{query}"
            ),
        ),
    ]

    return messages, context