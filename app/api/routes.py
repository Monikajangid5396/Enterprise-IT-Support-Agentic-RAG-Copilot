import logging
import secrets
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, Header
from pydantic import BaseModel, Field, field_validator
from app.core.config import get_settings
from app.rag.workflow import ask
from app.rag.vectorstore import add_documents
from app.services.ingestion import load_file, chunk_documents, SUPPORTED
from app.services.audit import write_audit

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")
settings = get_settings()

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB safety limit for 512 MB instances
INSECURE_ADMIN_KEYS = {"", "change-me", "change-me-in-production"}


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=3000)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Question must contain at least 2 non-whitespace characters")
        return cleaned


@router.get("/health")
def health():
    return {"status": "ok", "service": settings.app_name}


@router.post("/chat")
def chat(payload: ChatRequest):
    try:
        result = ask(payload.question)
        write_audit(payload.question, result["source_used"], result.get("trace", []))

        return {
            "answer": result["answer"],
            "source_used": result["source_used"],
            "trace": result.get("trace", []),
            "citations": result.get("citations", []),
            "rewritten_query": result.get("current_query", payload.question),
        }

    except RuntimeError as exc:
        logger.warning("Chat configuration/runtime error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unhandled error in /api/chat")
        raise HTTPException(status_code=500, detail="Chat request failed. Check server logs.") from exc


@router.post("/ingest")
async def ingest(file: UploadFile = File(...), x_admin_key: str = Header(default="")):
    if settings.app_env.lower() == "production" and settings.admin_api_key in INSECURE_ADMIN_KEYS:
        raise HTTPException(status_code=503, detail="ADMIN_API_KEY must be configured in production")
    if not settings.admin_api_key or not secrets.compare_digest(x_admin_key, settings.admin_api_key):
        raise HTTPException(status_code=401, detail="Invalid admin key")

    safe_name = Path(file.filename or "").name
    if not safe_name:
        raise HTTPException(status_code=400, detail="Filename is required")
    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(status_code=400, detail=f"Supported: {', '.join(sorted(SUPPORTED))}")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 10 MB upload limit")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / safe_name
    dest.write_bytes(content)

    try:
        docs = load_file(dest)
        chunks = chunk_documents(docs)
        if not chunks:
            raise HTTPException(status_code=400, detail="No readable text content found in document")
        ids = add_documents(chunks)
        return {"message": "Document indexed", "file": dest.name, "chunks": len(chunks), "ids_created": len(ids)}
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    except ValueError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        dest.unlink(missing_ok=True)
        logger.warning("Ingest configuration/runtime error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        dest.unlink(missing_ok=True)
        logger.exception("Unhandled error in /api/ingest")
        raise HTTPException(status_code=500, detail="Document ingestion failed. Check server logs.") from exc
