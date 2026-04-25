import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)


def _build_document_filter(
    document_id: str | None = None,
    filename: str | None = None,
) -> models.Filter | None:
    conditions: list[models.FieldCondition] = []

    if document_id:
        conditions.append(
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            )
        )

    if filename:
        conditions.append(
            models.FieldCondition(
                key="filename",
                match=models.MatchValue(value=filename),
            )
        )

    if not conditions:
        return None

    return models.Filter(must=conditions)


def ensure_collection() -> None:
    client = get_qdrant_client()
    collections = client.get_collections().collections
    if any(collection.name == settings.qdrant_collection for collection in collections):
        return

    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=models.VectorParams(
            size=settings.embedding_dimensions,
            distance=models.Distance.COSINE,
        ),
    )


def upsert_chunks(
    document_id: str,
    filename: str,
    chunks: list[str],
    embeddings: list[list[float]],
) -> None:
    client = get_qdrant_client()
    points: list[models.PointStruct] = []

    for index, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True)):
        payload: dict[str, Any] = {
            "document_id": document_id,
            "filename": filename,
            "chunk_index": index,
            "text": chunk,
        }
        points.append(
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding,
                payload=payload,
            )
        )

    client.upsert(collection_name=settings.qdrant_collection, points=points)


def list_documents() -> list[dict[str, Any]]:
    client = get_qdrant_client()
    records, _ = client.scroll(
        collection_name=settings.qdrant_collection,
        with_payload=True,
        with_vectors=False,
        limit=1000,
    )

    documents: dict[str, dict[str, Any]] = {}

    for record in records:
        payload = record.payload or {}
        document_id = payload.get("document_id")
        filename = payload.get("filename")
        if not document_id or not filename:
            continue

        document = documents.setdefault(
            document_id,
            {
                "document_id": document_id,
                "filename": filename,
                "chunk_count": 0,
            },
        )
        document["chunk_count"] += 1

    return sorted(documents.values(), key=lambda item: item["filename"])


def get_document_chunks(
    limit: int,
    document_id: str | None = None,
    filename: str | None = None,
) -> list[dict[str, Any]]:
    client = get_qdrant_client()
    query_filter = _build_document_filter(document_id=document_id, filename=filename)
    records, _ = client.scroll(
        collection_name=settings.qdrant_collection,
        scroll_filter=query_filter,
        with_payload=True,
        with_vectors=False,
        limit=limit,
    )

    sorted_records = sorted(
        records,
        key=lambda item: ((item.payload or {}).get("chunk_index", 0), str(item.id)),
    )

    return [
        {
            "id": str(item.id),
            "score": 1.0,
            "text": (item.payload or {}).get("text", ""),
            "metadata": {
                key: value
                for key, value in (item.payload or {}).items()
                if key != "text"
            },
        }
        for item in sorted_records
    ]


def search_chunks(
    query_embedding: list[float],
    limit: int,
    document_id: str | None = None,
    filename: str | None = None,
) -> list[dict[str, Any]]:
    client = get_qdrant_client()
    query_filter = _build_document_filter(document_id=document_id, filename=filename)
    results = client.search(
        collection_name=settings.qdrant_collection,
        query_vector=query_embedding,
        limit=limit,
        with_payload=True,
        query_filter=query_filter,
    )

    return [
        {
            "id": str(item.id),
            "score": item.score,
            "text": (item.payload or {}).get("text", ""),
            "metadata": {
                key: value
                for key, value in (item.payload or {}).items()
                if key != "text"
            },
        }
        for item in results
    ]
