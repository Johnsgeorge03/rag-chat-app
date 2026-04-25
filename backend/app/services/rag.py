import uuid

from app.config import settings
from app.services.chunker import chunk_text
from app.services.openai_client import answer_with_context, embed_query, embed_texts
from app.services.qdrant_store import get_document_chunks, search_chunks, upsert_chunks


SUMMARY_KEYWORDS = {
    "summarize",
    "summary",
    "overview",
    "main points",
    "key points",
    "high level",
    "abstract",
}


def _is_summary_request(question: str) -> bool:
    lowered = question.lower()
    return any(keyword in lowered for keyword in SUMMARY_KEYWORDS)


def index_document(filename: str, text: str) -> tuple[str, int]:
    document_id = str(uuid.uuid4())
    chunks = chunk_text(
        text=text,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    if not chunks:
        raise ValueError(
            "No extractable text was found in the PDF, even after OCR. "
            "Try a clearer scan, a text-based PDF, or a different OCR language."
        )

    embeddings = embed_texts(chunks)
    upsert_chunks(
        document_id=document_id,
        filename=filename,
        chunks=chunks,
        embeddings=embeddings,
    )
    return document_id, len(chunks)


def answer_question(
    question: str,
    top_k: int | None = None,
    document_id: str | None = None,
    filename: str | None = None,
) -> tuple[str, list[dict]]:
    limit = top_k or settings.top_k
    is_summary_request = _is_summary_request(question)

    if is_summary_request and (document_id or filename):
        sources = get_document_chunks(
            limit=max(limit, 12),
            document_id=document_id,
            filename=filename,
        )
    else:
        query_embedding = embed_query(question)
        sources = search_chunks(
            query_embedding=query_embedding,
            limit=limit,
            document_id=document_id,
            filename=filename,
        )

    if not sources:
        raise ValueError(
            "No matching chunks were found. Check the document filter or upload a PDF first."
        )

    answer = answer_with_context(
        question=question,
        sources=sources,
        is_summary_request=is_summary_request,
    )
    return answer, sources
