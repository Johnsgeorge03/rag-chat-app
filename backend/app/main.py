from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentInfo,
    HealthResponse,
    UploadResponse,
)
from app.services.pdf import ensure_pdf, extract_text_from_pdf
from app.services.qdrant_store import ensure_collection, list_documents
from app.services.rag import answer_question, index_document

app = FastAPI(title="RAG Chat API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    ensure_collection()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/documents", response_model=list[DocumentInfo])
def get_documents() -> list[DocumentInfo]:
    return [DocumentInfo(**document) for document in list_documents()]


@app.post("/documents/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    safe_filename = Path(file.filename).name

    if not safe_filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    destination = Path(settings.upload_dir) / safe_filename
    content = await file.read()
    destination.write_bytes(content)

    try:
        ensure_pdf(str(destination))
        text = extract_text_from_pdf(str(destination))
        document_id, chunk_count = index_document(safe_filename, text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return UploadResponse(
        document_id=document_id,
        filename=safe_filename,
        chunks_indexed=chunk_count,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        answer, sources = answer_question(
            question=request.question,
            top_k=request.top_k,
            document_id=request.document_id,
            filename=request.filename,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ChatResponse(answer=answer, sources=sources)
