from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import chromadb

from app.core.config import Settings
from app.embeddings.service import embed_documents, embed_query
from app.ingestion.service import StoredChunk

COLLECTION_NAME = "document_chunks"

@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    document_id: str
    chunk_index: int
    page_number: int | None
    text: str
    distance: float

@lru_cache(maxsize=4)
def _get_collection(chroma_directory: str) -> chromadb.Collection:
    from pathlib import Path

    Path(chroma_directory).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=chroma_directory)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    
def index_document_chunks(
    notebook_id: str,
    document_id: str,
    chunks: Sequence[StoredChunk],
    settings: Settings | None = None,
) -> int:
    if not chunks:
        raise ValueError("At least one chunk is required for indexing.")

    if any(chunk.document_id != document_id for chunk in chunks):
        raise ValueError("All chunks must belong to the specified document.")

    active_settings = settings if settings is not None else Settings()
    vectors = embed_documents([chunk.text for chunk in chunks])

    if len(vectors) != len(chunks):
        raise RuntimeError("The embedding service returned an unexpected count.")

    collection = _get_collection(str(active_settings.chroma_dir))
    new_ids = {chunk.id for chunk in chunks}
    metadatas: list[dict[str, str | int]] = []

    for chunk in chunks:
        metadata: dict[str, str | int] = {
            "notebook_id": notebook_id,
            "document_id": document_id,
            "chunk_index": chunk.chunk_index,
        }
        if chunk.page_number is not None:
            metadata["page_number"] = chunk.page_number
        metadatas.append(metadata)

    collection.upsert(
        ids=[chunk.id for chunk in chunks],
        embeddings=vectors,
        documents=[chunk.text for chunk in chunks],
        metadatas=metadatas,
    )

    existing = collection.get(
        where={"document_id": document_id},
        include=["metadatas"],
    )
    stale_ids = [
        chunk_id
        for chunk_id in existing["ids"]
        if chunk_id not in new_ids
    ]
    if stale_ids:
        collection.delete(ids=stale_ids)

    return len(chunks)

def search_notebook(
    notebook_id: str,
    query: str,
    top_k: int = 5,
    settings: Settings | None = None,
) -> list[SearchResult]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    active_settings = settings if settings is not None else Settings()
    query_vector = embed_query(query)
    collection = _get_collection(str(active_settings.chroma_dir))

    matches = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where={"notebook_id": notebook_id},
        include=["documents", "metadatas", "distances"],
    )

    documents = matches["documents"]
    metadatas = matches["metadatas"]
    distances = matches["distances"]

    if documents is None or metadatas is None or distances is None:
        raise RuntimeError("ChromaDB returned incomplete search results.")

    results: list[SearchResult] = []

    for chunk_id, text, metadata, distance in zip(
        matches["ids"][0],
        documents[0],
        metadatas[0],
        distances[0],
        strict=True,
    ):
        if (
            not isinstance(text, str)
            or metadata is None
            or distance is None
        ):
            raise RuntimeError("ChromaDB returned an incomplete search result.")

        document_id = metadata.get("document_id")
        chunk_index = metadata.get("chunk_index")
        page_number = metadata.get("page_number")

        if not isinstance(document_id, str) or not isinstance(chunk_index, int):
            raise RuntimeError("Search result metadata is incomplete.")
        if page_number is not None and not isinstance(page_number, int):
            raise RuntimeError("Search result page number is invalid.")

        results.append(
            SearchResult(
                chunk_id=chunk_id,
                document_id=document_id,
                chunk_index=chunk_index,
                page_number=page_number,
                text=text,
                distance=float(distance),
            )
        )

    return results

def delete_document_chunks(
    document_id: str,
    settings: Settings | None = None,
) -> None:
    active_settings = settings if settings is not None else Settings()
    collection = _get_collection(str(active_settings.chroma_dir))

    existing = collection.get(
        where={"document_id": document_id},
        include=["metadatas"],
    )
    if existing["ids"]:
        collection.delete(ids=existing["ids"])


def delete_notebook_chunks(
    notebook_id: str,
    settings: Settings | None = None,
) -> None:
    active_settings = settings if settings is not None else Settings()
    collection = _get_collection(str(active_settings.chroma_dir))

    existing = collection.get(
        where={"notebook_id": notebook_id},
        include=["metadatas"],
    )
    if existing["ids"]:
        collection.delete(ids=existing["ids"])