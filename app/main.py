from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from pathlib import Path

import pymupdf
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from app.answer import BUSY_MESSAGE, AnswerServiceBusyError, RulesAssistant
from app.ingest import CACHE_DIR, PDF_PATH, ROOT_DIR

PAGES_CACHE_DIR = CACHE_DIR / "pages"
WEB_DIR = ROOT_DIR / "web"

_state: dict[str, object] = {}
_render_lock = threading.Lock()


class AskRequest(BaseModel):
    question: str

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not (1 <= len(cleaned) <= 500):
            raise ValueError("Question must be between 1 and 500 characters.")
        return cleaned


@asynccontextmanager
async def lifespan(_: FastAPI):
    PAGES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(PDF_PATH))
    _state["total_pages"] = len(doc)
    doc.close()
    _state["assistant"] = RulesAssistant()
    yield
    _state.clear()


app = FastAPI(title="Academic Rules Assistant", lifespan=lifespan)


def _get_assistant() -> RulesAssistant:
    assistant = _state.get("assistant")
    if not isinstance(assistant, RulesAssistant):
        raise HTTPException(status_code=503, detail=BUSY_MESSAGE)
    return assistant


@app.get("/api/health")
def health() -> dict[str, object]:
    assistant = _get_assistant()
    return {
        "status": "ok",
        "index_size": assistant.retriever.index_size,
        "model": assistant.model,
        "total_pages": _state.get("total_pages", 0),
    }


@app.post("/api/ask")
def ask(request: AskRequest):
    assistant = _get_assistant()
    try:
        result = assistant.answer(request.question)
    except AnswerServiceBusyError:
        return JSONResponse(status_code=503, content={"error": BUSY_MESSAGE})
    return {
        "answerable": result.answerable,
        "answer": result.answer,
        "conflict_note": result.conflict_note,
        "sources": [
            {
                "section": src.section,
                "printed_pages": src.printed_pages,
                "pdf_pages": src.pdf_pages,
                "passage": src.passage,
            }
            for src in result.sources
        ],
    }


@app.get("/api/page/{pdf_page}")
def get_page_image(pdf_page: int) -> FileResponse:
    total_pages = int(_state.get("total_pages", 28))
    if not (1 <= pdf_page <= total_pages):
        raise HTTPException(status_code=404, detail=f"Page must be between 1 and {total_pages}.")

    PAGES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    image_path = PAGES_CACHE_DIR / f"page_{pdf_page}.png"
    if not image_path.exists():
        with _render_lock:
            if not image_path.exists():
                doc = pymupdf.open(str(PDF_PATH))
                try:
                    pix = doc[pdf_page - 1].get_pixmap(dpi=150)
                    pix.save(str(image_path))
                finally:
                    doc.close()

    return FileResponse(image_path, media_type="image/png")


app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
