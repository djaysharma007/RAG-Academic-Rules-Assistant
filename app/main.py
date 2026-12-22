from __future__ import annotations

import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pymupdf
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from app.answer import BUSY_MESSAGE, AnswerServiceBusyError, RulesAssistant, SourceCitation
from app.ingest import CACHE_DIR, FOOTER_PREFIX, HEADER_PREFIX, PDF_PATH, ROOT_DIR

PAGES_CACHE_DIR = CACHE_DIR / "pages"
WEB_DIR = ROOT_DIR / "web"

_state: dict[str, object] = {}
_render_lock = threading.Lock()
_highlight_lock = threading.Lock()


def _norm_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _line_matches_passage(
    line_tokens: list[str],
    line_norm: str,
    passage_norm: str,
    passage_trigrams: set[tuple[str, str, str]],
    passage_lines_norm: set[str],
) -> bool:
    if not line_tokens:
        return False
    if len(line_norm) >= 14 and line_norm in passage_norm:
        return True
    if len(line_tokens) >= 4:
        trigrams = [
            (line_tokens[i], line_tokens[i + 1], line_tokens[i + 2])
            for i in range(len(line_tokens) - 2)
        ]
        hits = sum(1 for g in trigrams if g in passage_trigrams)
        return trigrams and (hits / len(trigrams)) >= 0.45
    if line_norm in passage_lines_norm:
        return True
    if re.match(r"^(clause\s+\d+|penalty|note|first offense|second offense|third offense)", line_norm):
        return line_norm in passage_norm
    return False


def _extract_page_lines(page: pymupdf.Page) -> list[tuple[tuple[float, float, float, float], str]]:
    """Return reading-order (bbox, text) body lines excluding running header and footer."""
    height = float(page.rect.height)
    lines: list[tuple[tuple[float, float, float, float], str]] = []
    data = page.get_text("dict")
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            bbox = tuple(float(v) for v in line["bbox"])
            text = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
            if not text or text == "•":
                continue
            if bbox[1] < 50 and (HEADER_PREFIX in text or re.fullmatch(r"\d{1,3}", text)):
                continue
            if bbox[1] > height - 60 and FOOTER_PREFIX in text:
                continue
            lines.append((bbox, text))
    lines.sort(key=lambda item: (round(item[0][1], 1), item[0][0]))
    return lines


def _find_table_image_rects(
    page: pymupdf.Page,
    body_lines: list[tuple[tuple[float, float, float, float], str]],
    passage_norm: str,
    has_md_table: bool,
) -> list[tuple[float, float, float, float]]:
    """Find embedded table image rectangles referenced by a passage, ignoring tiny glyphs."""
    if not has_md_table:
        return []
    candidates: list[tuple[float, float, float, float]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for img in page.get_images(full=True):
        for rect in page.get_image_rects(img[0]):
            if rect.width >= 150 and rect.height >= 80:
                key = (round(rect.x0), round(rect.y0), round(rect.x1), round(rect.y1))
                if key not in seen:
                    seen.add(key)
                    candidates.append((float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)))
    if not candidates:
        return []
    candidates.sort(key=lambda r: r[1])
    if len(candidates) == 1:
        return candidates

    # When multiple rasterized tables share a page, match each table to its nearest heading line above.
    matched: list[tuple[float, float, float, float]] = []
    for r in candidates:
        above = [
            (bbox, txt)
            for bbox, txt in body_lines
            if bbox[3] <= r[1] + 12 and r[1] - bbox[1] <= 80
        ]
        # Prefer the closest heading-like line (e.g. "(i) Absolute Grading:" or colon-terminated label).
        heading_line = ""
        for _, txt in reversed(above):
            if txt.endswith(":") or re.match(r"^\([ivx]+\)", txt.strip()):
                heading_line = txt
                break
        if heading_line:
            h_norm = " ".join(_norm_tokens(heading_line))
            if h_norm and h_norm in passage_norm:
                matched.append(r)
    return matched or candidates


def compute_source_highlights(source: SourceCitation) -> tuple[list[dict[str, Any]], int | None]:
    """Locate cited passage line rectangles and table-image outlines on each PDF page."""
    if not source.pdf_pages:
        return [], None

    passage_tokens = _norm_tokens(source.passage)
    passage_norm = " ".join(passage_tokens)
    passage_trigrams = {
        (passage_tokens[i], passage_tokens[i + 1], passage_tokens[i + 2])
        for i in range(max(0, len(passage_tokens) - 2))
    }
    passage_lines_norm = {
        " ".join(_norm_tokens(line))
        for line in source.passage.splitlines()
        if line.strip() and not line.strip().startswith("|")
    }
    has_md_table = bool(re.search(r"^\|.*\|", source.passage, re.MULTILINE))

    results: list[dict[str, Any]] = []
    best_pdf_page = source.pdf_pages[0]
    best_score = -1

    with _highlight_lock:
        doc = pymupdf.open(str(PDF_PATH))
        try:
            for idx, pdf_page in enumerate(source.pdf_pages):
                if not (1 <= pdf_page <= len(doc)):
                    continue
                page = doc[pdf_page - 1]
                pw = float(page.rect.width)
                ph = float(page.rect.height)
                body_lines = _extract_page_lines(page)

                flags: list[bool] = []
                line_norms: list[str] = []
                for _, text in body_lines:
                    l_tokens = _norm_tokens(text)
                    l_norm = " ".join(l_tokens)
                    line_norms.append(l_norm)
                    flags.append(
                        _line_matches_passage(
                            l_tokens, l_norm, passage_norm, passage_trigrams, passage_lines_norm
                        )
                    )

                # Fill single-line gaps sandwiched between matched lines of the same paragraph.
                for i in range(1, len(flags) - 1):
                    if not flags[i] and flags[i - 1] and flags[i + 1]:
                        if body_lines[i + 1][0][1] - body_lines[i - 1][0][3] <= 28:
                            flags[i] = True

                rects: list[dict[str, Any]] = []
                matched_score = 0
                for (bbox, _), matched, l_norm in zip(body_lines, flags, line_norms):
                    if not matched:
                        continue
                    x0, y0, x1, y1 = bbox
                    pad_x, pad_y = 2.0, 1.0
                    rects.append(
                        {
                            "x": round(max(0.0, (x0 - pad_x) / pw * 100.0), 2),
                            "y": round(max(0.0, (y0 - pad_y) / ph * 100.0), 2),
                            "w": round(min(100.0, (x1 - x0 + 2 * pad_x) / pw * 100.0), 2),
                            "h": round(min(100.0, (y1 - y0 + 2 * pad_y) / ph * 100.0), 2),
                            "kind": "line",
                        }
                    )
                    matched_score += len(l_norm)

                table_rects = _find_table_image_rects(page, body_lines, passage_norm, has_md_table)
                for tx0, ty0, tx1, ty1 in table_rects:
                    rects.append(
                        {
                            "x": round(max(0.0, tx0 / pw * 100.0), 2),
                            "y": round(max(0.0, ty0 / ph * 100.0), 2),
                            "w": round(min(100.0, (tx1 - tx0) / pw * 100.0), 2),
                            "h": round(min(100.0, (ty1 - ty0) / ph * 100.0), 2),
                            "kind": "table",
                        }
                    )
                    matched_score += 250

                rects.sort(key=lambda r: (r["y"], r["x"]))
                printed_page = source.printed_pages[idx] if idx < len(source.printed_pages) else pdf_page + 1
                results.append(
                    {
                        "pdf_page": pdf_page,
                        "printed_page": printed_page,
                        "matched_score": matched_score,
                        "rects": rects,
                    }
                )
                if matched_score > best_score:
                    best_score = matched_score
                    best_pdf_page = pdf_page
        finally:
            doc.close()

    return results, best_pdf_page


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


@app.get("/api/contents")
def contents() -> dict[str, object]:
    """Build the document contents list strictly from indexed chunk metadata."""
    assistant = _get_assistant()
    ordered: list[str] = []
    grouped: dict[str, dict[str, set[int]]] = {}
    for chunk in assistant.retriever.chunks_by_id.values():
        sec = str(chunk["section"])
        if sec not in grouped:
            ordered.append(sec)
            grouped[sec] = {"printed": set(), "pdf": set()}
        grouped[sec]["printed"].update(int(p) for p in chunk["printed_pages"])
        grouped[sec]["pdf"].update(int(p) for p in chunk["pdf_pages"])
    sections = [
        {
            "section": sec,
            "printed_pages": sorted(grouped[sec]["printed"]),
            "pdf_pages": sorted(grouped[sec]["pdf"]),
        }
        for sec in ordered
    ]
    return {"sections": sections}


@app.post("/api/ask")
def ask(request: AskRequest):
    assistant = _get_assistant()
    try:
        result = assistant.answer(request.question)
    except AnswerServiceBusyError:
        return JSONResponse(status_code=503, content={"error": BUSY_MESSAGE})
    sources_payload = []
    for src in result.sources:
        highlights, best_pdf_page = compute_source_highlights(src)
        sources_payload.append(
            {
                "section": src.section,
                "printed_pages": src.printed_pages,
                "pdf_pages": src.pdf_pages,
                "passage": src.passage,
                "highlights": highlights,
                "best_pdf_page": best_pdf_page,
            }
        )

    return {
        "answerable": result.answerable,
        "answer": result.answer,
        "summary": result.summary,
        "points": [
            {
                "text": pt.text,
                "source_indices": pt.source_indices,
            }
            for pt in result.points
        ],
        "conflict_note": result.conflict_note,
        "sources": sources_payload,
        "trace": [
            {
                "section": entry.section,
                "printed_pages": entry.printed_pages,
                "vector_rank": entry.vector_rank,
                "bm25_rank": entry.bm25_rank,
                "is_neighbor": entry.is_neighbor,
                "used": entry.used,
            }
            for entry in result.trace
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
