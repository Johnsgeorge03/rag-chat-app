# FastAPI + Qdrant RAG Chat App

Minimal RAG backend scaffold with:

- FastAPI
- Qdrant
- OpenAI embeddings
- OpenAI chat model
- Docker Compose

## Features

- Upload PDF documents
- Extract text with `pypdf`
- Fall back to OCR for scanned/image-only PDFs
- Chunk text with overlap
- Create embeddings via OpenAI
- Store chunks and metadata in Qdrant
- Ask questions against indexed documents
- Retrieve relevant chunks
- Generate an answer with cited source chunks
- Filter chat to a specific uploaded document

## Project Structure

```text
.
├── backend
│   ├── app
│   │   ├── services
│   │   │   ├── chunker.py
│   │   │   ├── openai_client.py
│   │   │   ├── pdf.py
│   │   │   ├── qdrant_store.py
│   │   │   └── rag.py
│   │   ├── config.py
│   │   ├── main.py
│   │   └── schemas.py
│   ├── uploads
│   ├── Dockerfile
│   └── requirements.txt
├── .env.example
├── .gitignore
└── docker-compose.yml
```

## Quick Start

1. Create your env file:

```bash
cp .env.example .env
```

2. Set `OPENAI_API_KEY` in `.env`.

Optional OCR settings:

- `OCR_LANGUAGE=eng`
- `OCR_DPI=200`

3. Start the stack:

```bash
docker compose up --build
```

4. Open the API docs:

`http://localhost:8000/docs`

Docker Compose is pinned to the project name `rag-chat-app`, so renaming the parent folder will not create a second set of Compose resources. Qdrant is published on host ports `6335` and `6336` to avoid conflicts with tools already using `6333`/`6334`. The backend still talks to Qdrant internally at `http://qdrant:6333`.

## API Endpoints

### `GET /health`

Basic health check.

### `POST /documents/upload`

Upload and index a PDF.

Text-based PDFs are parsed directly. Scanned PDFs fall back to OCR automatically.

Form field:

- `file`: PDF file

### `POST /chat`

Ask a question over indexed documents.

Example body:

```json
{
  "question": "What are the main findings?",
  "top_k": 5,
  "document_id": "your-document-id"
}
```

If you want to summarize a specific PDF, pass its `document_id` or `filename` so retrieval stays focused on that document.

### `GET /documents`

List indexed documents with their `document_id`, `filename`, and chunk count.

## Notes

- This is a minimal backend-first scaffold designed to be easy to extend.
- The next natural step is adding a React frontend that hits `/documents/upload` and `/chat`.
