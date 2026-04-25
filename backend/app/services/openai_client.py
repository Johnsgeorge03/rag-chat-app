from openai import OpenAI

from app.config import settings


def get_openai_client() -> OpenAI:
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not set")
    return OpenAI(api_key=settings.openai_api_key)


def embed_texts(texts: list[str]) -> list[list[float]]:
    client = get_openai_client()
    response = client.embeddings.create(
        model=settings.openai_embedding_model,
        input=texts,
    )
    return [item.embedding for item in response.data]


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def answer_with_context(
    question: str,
    sources: list[dict],
    is_summary_request: bool = False,
) -> str:
    client = get_openai_client()
    context = "\n\n".join(
        (
            f"Source {index + 1} "
            f"(filename={source['metadata'].get('filename', 'unknown')}, "
            f"chunk_index={source['metadata'].get('chunk_index', 'unknown')}):\n"
            f"{source['text']}"
        )
        for index, source in enumerate(sources)
    )
    task_guidance = (
        "The user may ask to summarize a PDF. The excerpts below were already extracted "
        "from the uploaded PDF by the system. Treat them as your document access. "
        if is_summary_request
        else "Answer the question using the extracted PDF excerpts below."
    )
    prompt = (
        "You are a helpful RAG assistant.\n"
        f"{task_guidance}\n"
        "Use only the provided context. If the context is incomplete, say so briefly, "
        "but still give the best possible answer from the available excerpts. "
        "Cite sources inline as [Source N] when relevant.\n\n"
        f"Context:\n{context}"
    )

    response = client.chat.completions.create(
        model=settings.openai_chat_model,
        temperature=0,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": question},
        ],
    )

    return response.choices[0].message.content or ""
