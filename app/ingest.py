from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import chromadb
import pdfplumber
import pymupdf
from dotenv import load_dotenv
from fastembed import TextEmbedding
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PDF_PATH = DATA_DIR / "KLH_Document.pdf"
TABLES_DIR = DATA_DIR / "tables"
CACHE_DIR = DATA_DIR / "cache"
_fe_env = os.getenv("FASTEMBED_CACHE_PATH")
FASTEMBED_CACHE_DIR = (
    Path(_fe_env) if _fe_env and Path(_fe_env).is_absolute()
    else (ROOT_DIR / _fe_env if _fe_env else CACHE_DIR / "fastembed")
)
CHROMA_DIR = DATA_DIR / "chroma"
CHUNKS_PATH = DATA_DIR / "chunks.json"
BM25_PATH = DATA_DIR / "bm25.pkl"

COLLECTION_NAME = "academic_rules"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
IMAGE_TABLE_PAGES = (4, 15)  # 1-indexed PDF pages containing rasterized tables

HEADER_PREFIX = "Y25: B.Tech."
FOOTER_PREFIX = "Koneru Lakshmaiah Education Foundation"
H1_COLOR = 0x00008B
H2_COLOR = 0xFF4500

TARGET_MIN_WORDS = 150
TARGET_MAX_WORDS = 350


@dataclass
class Element:
    kind: str  # "heading" | "subhead" | "text" | "table"
    text: str
    pdf_page: int
    printed_page: int
    h1: str
    h2: str
    h3: str = ""


@dataclass
class Chunk:
    id: str
    section: str
    section_path: str
    section_index: int
    section_total: int
    printed_pages: list[int]
    pdf_pages: list[int]
    text: str


STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "of", "to", "in", "for",
        "on", "with", "at", "by", "from", "as", "and", "or", "but", "if",
        "that", "this", "these", "those", "it", "its", "i", "my", "me", "we",
        "our", "you", "your", "he", "his", "she", "her", "they", "their",
        "them", "what", "which", "who", "whom", "where", "when", "why", "how",
        "can", "could", "will", "would", "shall", "should", "may", "might", "am",
    }
)


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def clean_whitespace(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"\r?\n+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"([A-Za-z])-\s+([A-Za-z])", r"\1-\2", text)
    return text.strip()


def call_gemini_with_retry(
    client: genai.Client,
    model: str,
    contents: list[Any],
    config: types.GenerateContentConfig | None = None,
    retries: int = 2,
) -> str:
    """Retry rate-limited or transient Gemini calls twice with backoff."""
    delay = 4.0
    for attempt in range(retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            return response.text or ""
        except Exception as exc:
            err_text = str(exc).lower()
            is_retryable = any(
                token in err_text
                for token in ("429", "quota", "rate", "resource_exhausted", "503", "unavailable", "timeout")
            )
            if attempt >= retries or not is_retryable:
                raise
            time.sleep(delay)
            delay *= 2.5
    return ""


def _cell_lines_to_markdown(text: str) -> str:
    """Convert 'Row -> Column = Value' lines into a Markdown matrix table."""
    grid: dict[str, dict[str, str]] = {}
    cols: list[str] = []
    rows: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip("-* ").strip()
        match = re.match(r"^(.+?)\s*->\s*(.+?)\s*=\s*(.+)$", line)
        if not match:
            continue
        row_key, col_key, val = (clean_whitespace(match.group(i)) for i in (1, 2, 3))
        if row_key not in grid:
            grid[row_key] = {}
            rows.append(row_key)
        if col_key not in cols:
            cols.append(col_key)
        grid[row_key][col_key] = val
    if not rows or not cols:
        return ""
    header = "| Program Add-On / Major Flexibility | " + " | ".join(cols) + " |"
    sep = "| :--- | " + " | ".join(":---" for _ in cols) + " |"
    body = [
        "| " + row + " | " + " | ".join(grid[row].get(col, "") for col in cols) + " |"
        for row in rows
    ]
    return "\n".join([header, sep, *body])


def extract_image_tables_with_vision(
    doc: pymupdf.Document,
    pdf_page: int,
    refresh: bool = False,
) -> str:
    """Extract tables on rasterized PDF pages via Gemini vision, cached on disk."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    table_path = TABLES_DIR / f"page_{pdf_page}.md"
    cache_path = CACHE_DIR / f"vision_page_{pdf_page}.md"

    if table_path.exists() and table_path.read_text(encoding="utf-8").strip() and not refresh:
        return table_path.read_text(encoding="utf-8").strip()
    if cache_path.exists() and cache_path.read_text(encoding="utf-8").strip() and not refresh:
        content = cache_path.read_text(encoding="utf-8").strip()
        table_path.write_text(content + "\n", encoding="utf-8")
        return content

    load_dotenv(ROOT_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing from .env")
    model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

    page = doc[pdf_page - 1]
    images = page.get_images(full=True)
    if len(images) == 1:
        rects = page.get_image_rects(images[0][0])
        clip = rects[0] if rects else None
    else:
        clip = None
    pix = page.get_pixmap(dpi=200, clip=clip)
    png_bytes = pix.tobytes("png")

    prompt = (
        "Transcribe every table shown as an image on this page into clean Markdown. "
        "Keep every exact heading/title right above each table (for example '(i) Absolute Grading:'), "
        "every exact column header, every row, and every footnote line directly below a table "
        "(including Greek symbols such as μ and σ and comparison operators such as >=, <=, ≥, ≤). "
        "Do not omit any row or cell. Do not add HTML tags or commentary outside the Markdown. "
        "Preserve the letter O (not zero 0) where the grade letter O appears."
    )

    client = genai.Client(api_key=api_key)
    markdown = call_gemini_with_retry(
        client=client,
        model=model,
        contents=[
            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
            prompt,
        ],
        config=types.GenerateContentConfig(temperature=0.0),
    ).strip()

    # Fallback when full-table transcription returns empty (e.g. RECITATION filter).
    if not markdown:
        fallback_prompt = (
            "For every cell in this grid image, read the row header, the column header, "
            "and the label inside the cell. Output one line per cell using the format: "
            "Row -> Column = Value."
        )
        raw_cells = call_gemini_with_retry(
            client=client,
            model=model,
            contents=[
                types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                fallback_prompt,
            ],
            config=types.GenerateContentConfig(temperature=0.0),
        ).strip()
        markdown = _cell_lines_to_markdown(raw_cells) or raw_cells

    if not markdown:
        raise RuntimeError(f"Vision extraction returned empty content for PDF page {pdf_page}")

    markdown = re.sub(r"^```(?:markdown|md)?\s*\n", "", markdown)
    markdown = re.sub(r"\n```\s*$", "", markdown)
    markdown = re.sub(r"<br\s*/?>", "", markdown, flags=re.IGNORECASE).strip()

    cache_path.write_text(markdown + "\n", encoding="utf-8")
    table_path.write_text(markdown + "\n", encoding="utf-8")
    time.sleep(2.0)  # Gentle pacing for free-tier RPM limits
    return markdown


def _merge_multiline_header(rows: list[list[str]]) -> tuple[list[str], int]:
    """Combine one or two table header rows into flat column names."""
    if not rows:
        return [], 0
    ncols = max(len(r) for r in rows)

    def pad(row: list[str]) -> list[str]:
        return [clean_whitespace(c or "") for c in row] + [""] * (ncols - len(row))

    first = pad(rows[0])
    if len(rows) >= 2:
        second = pad(rows[1])
        # Detect grouped sub-headers where the second row leaves leading columns empty.
        if second[0] == "" and any(second):
            carried: list[str] = []
            last_label = ""
            for col in first:
                if col:
                    last_label = col
                carried.append(last_label)
            headers = [
                f"{top} {sub}".strip() if sub else top
                for top, sub in zip(carried, second)
            ]
            return headers, 2
    return first, 1


def extract_real_tables_from_page(
    plumber_page: pdfplumber.page.Page,
) -> list[tuple[tuple[float, float, float, float], str]]:
    """Extract multi-column tables as column-labelled sentences, skipping layout boxes."""
    found: list[tuple[tuple[float, float, float, float], str]] = []
    for table in plumber_page.find_tables():
        raw_rows = table.extract()
        if not raw_rows:
            continue
        ncols = max((len(r) for r in raw_rows if r), default=0)
        if ncols < 2:
            continue

        cleaned_rows: list[list[str]] = [
            [clean_whitespace(cell or "") for cell in row]
            for row in raw_rows
            if any(clean_whitespace(cell or "") for cell in row)
        ]
        if len(cleaned_rows) < 2:
            continue

        # Some bordered layout boxes place an intro paragraph in a merged top row.
        prose_prefix: list[str] = []
        while cleaned_rows:
            non_empty = [c for c in cleaned_rows[0] if c]
            if len(non_empty) == 1 and len(non_empty[0]) > 100:
                prose_prefix.append(non_empty[0])
                cleaned_rows.pop(0)
            else:
                break
        if len(cleaned_rows) < 2:
            continue

        headers, header_rows = _merge_multiline_header(cleaned_rows)
        data_rows = cleaned_rows[header_rows:]
        if not data_rows:
            continue

        sentences: list[str] = []
        for row in data_rows:
            pairs = [
                f"{headers[idx]}: {val}"
                for idx, val in enumerate(row)
                if idx < len(headers) and headers[idx] and val
            ]
            if pairs:
                sentences.append("; ".join(pairs) + ".")

        if sentences:
            block_text = "\n".join(prose_prefix + sentences) if prose_prefix else "\n".join(sentences)
            # Only exclude the table rows bbox (not prose above if we kept it in block_text).
            found.append((table.bbox, block_text))
    return found


def _bbox_overlaps(
    line_bbox: tuple[float, float, float, float],
    region_bbox: tuple[float, float, float, float],
    margin: float = 2.0,
) -> bool:
    lx0, ly0, lx1, ly1 = line_bbox
    rx0, ry0, rx1, ry1 = region_bbox
    lcx, lcy = (lx0 + lx1) / 2, (ly0 + ly1) / 2
    return (rx0 - margin) <= lcx <= (rx1 + margin) and (ry0 - margin) <= lcy <= (ry1 + margin)


def _group_visual_lines(page: pymupdf.Page) -> list[dict[str, Any]]:
    """Collect text lines from PyMuPDF dict sorted in top-to-bottom reading order."""
    raw_lines: list[dict[str, Any]] = []
    data = page.get_text("dict")
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "")]
            if not spans:
                continue
            text = clean_whitespace("".join(s["text"] for s in spans))
            if not text:
                continue
            bbox = tuple(float(v) for v in line["bbox"])
            non_bullet = [s for s in spans if s["text"].strip() not in ("", "•")]
            raw_lines.append({"bbox": bbox, "text": text, "spans": non_bullet or spans})

    # Merge fragments lying on the same horizontal baseline (e.g. bullet glyph + text).
    raw_lines.sort(key=lambda item: (round(item["bbox"][1], 1), item["bbox"][0]))
    merged: list[dict[str, Any]] = []
    for item in raw_lines:
        if merged and abs(item["bbox"][1] - merged[-1]["bbox"][1]) <= 3.5:
            prev = merged[-1]
            # Avoid joining separate header columns with huge gap unless it's the printed page header.
            if prev["text"] == "•" or item["bbox"][0] - prev["bbox"][2] < 24:
                sep = " " if not prev["text"].endswith(("-", "–")) else ""
                prev["text"] = clean_whitespace(prev["text"] + sep + item["text"])
                prev["bbox"] = (
                    min(prev["bbox"][0], item["bbox"][0]),
                    min(prev["bbox"][1], item["bbox"][1]),
                    max(prev["bbox"][2], item["bbox"][2]),
                    max(prev["bbox"][3], item["bbox"][3]),
                )
                prev["spans"] = prev["spans"] + item["spans"]
                continue
        merged.append(dict(item))
    return merged


def _detect_printed_page(lines: list[dict[str, Any]], pdf_page: int) -> int:
    """Read the printed page number from the running header and cross-check offset."""
    page_top_lines = [ln for ln in lines if ln["bbox"][1] < 55]
    for ln in page_top_lines:
        if re.fullmatch(r"\d{1,3}", ln["text"]):
            return int(ln["text"])
        match = re.search(r"(\d{1,3})$", ln["text"])
        if match and HEADER_PREFIX in ln["text"]:
            return int(match.group(1))
    return pdf_page + 1


def _split_vision_markdown_sections(markdown: str) -> list[tuple[str, str]]:
    """Split transcribed table markdown into (heading_hint, block_text) chunks."""
    parts: list[tuple[str, str]] = []
    current_head = ""
    buf: list[str] = []

    def flush() -> None:
        if buf:
            text = "\n".join(buf).strip()
            if text:
                parts.append((current_head, text))
            buf.clear()

    for line in markdown.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"<br\s*/?>", stripped, flags=re.IGNORECASE):
            continue
        heading_match = re.match(r"^(?:#{1,4}\s+)?(\([ivx]+\)\s+[^:]+:?.*|[A-Z][^|]{0,70}:)\s*$", stripped)
        if heading_match and not stripped.startswith("|") and not stripped.startswith(("μ", "σ")):
            if buf and any(b.startswith("|") for b in buf):
                flush()
            current_head = re.sub(r"^#{1,4}\s+", "", stripped).strip()
            buf.append(current_head)
        else:
            if stripped or buf:
                buf.append(line.rstrip())
    flush()
    return parts


def parse_pdf(pdf_path: Path, refresh_tables: bool = False) -> tuple[list[Element], list[dict[str, int]]]:
    """Parse all PDF pages into a flat, page-break-continuous element stream."""
    doc = pymupdf.open(str(pdf_path))
    elements: list[Element] = []
    page_map: list[dict[str, int]] = []

    vision_markdowns: dict[int, str] = {}
    for img_page in IMAGE_TABLE_PAGES:
        if img_page <= len(doc):
            vision_markdowns[img_page] = extract_image_tables_with_vision(
                doc, img_page, refresh=refresh_tables
            )

    current_h1 = ""
    current_h2 = ""
    current_h3 = ""

    with pdfplumber.open(str(pdf_path)) as plumber_pdf:
        for pdf_page in range(1, len(doc) + 1):
            page = doc[pdf_page - 1]
            p_page = plumber_pdf.pages[pdf_page - 1]
            lines = _group_visual_lines(page)
            printed_page = _detect_printed_page(lines, pdf_page)
            page_map.append({"pdf_page": pdf_page, "printed_page": printed_page})

            real_tables = extract_real_tables_from_page(p_page)
            table_bboxes = [bbox for bbox, _ in real_tables]
            emitted_tables: set[int] = set()

            # Track inline paragraph accumulation on this page.
            para_buf: list[str] = []

            def flush_para() -> None:
                if not para_buf:
                    return
                text = clean_whitespace(" ".join(para_buf))
                para_buf.clear()
                if text and text != "•":
                    elements.append(
                        Element(
                            kind="text",
                            text=text,
                            pdf_page=pdf_page,
                            printed_page=printed_page,
                            h1=current_h1,
                            h2=current_h2,
                            h3=current_h3,
                        )
                    )

            for ln in lines:
                bbox = ln["bbox"]
                text = ln["text"]

                # Strip running headers and footers using position and font size.
                if bbox[1] < 50 and (HEADER_PREFIX in text or re.fullmatch(r"\d{1,3}", text)):
                    continue
                if bbox[1] > page.rect.height - 60 and FOOTER_PREFIX in text:
                    continue

                # Emit any real pdfplumber table whose top has been reached.
                for idx, (tbbox, ttext) in enumerate(real_tables):
                    if idx not in emitted_tables and bbox[1] >= tbbox[1] - 2:
                        flush_para()
                        elements.append(
                            Element(
                                kind="table",
                                text=ttext,
                                pdf_page=pdf_page,
                                printed_page=printed_page,
                                h1=current_h1,
                                h2=current_h2,
                                h3=current_h3,
                            )
                        )
                        emitted_tables.add(idx)

                if any(_bbox_overlaps(bbox, tbbox) for tbbox in table_bboxes):
                    continue

                spans = ln["spans"]
                first_color = spans[0]["color"]
                first_size = round(float(spans[0]["size"]), 1)
                first_font = spans[0]["font"]
                all_bold = all((s["flags"] & 16) != 0 for s in spans if s["text"].strip())

                # Avoid emitting duplicate prose lines on image-table pages below their titles.
                if pdf_page == 15 and (
                    text.startswith("μ is the mean")
                    or text.startswith("is the mean mark")
                    or text.startswith("is the standard deviation")
                    or text.startswith("than or equal 40 percent")
                    or text in ("μ", "σ")
                    or text.startswith("The list of absolute grades")
                    or text.startswith("The following table lists")
                ):
                    continue

                if first_color == H1_COLOR and first_size >= 9.5 and "font0000" in first_font:
                    flush_para()
                    current_h1 = text
                    current_h2 = ""
                    current_h3 = ""
                    elements.append(
                        Element("heading", text, pdf_page, printed_page, current_h1, current_h2)
                    )
                    continue

                if first_color == H2_COLOR and "font0000" in first_font:
                    flush_para()
                    current_h2 = text
                    current_h3 = ""
                    elements.append(
                        Element("heading", text, pdf_page, printed_page, current_h1, current_h2)
                    )
                    continue

                is_subhead = (
                    all_bold
                    and len(text) <= 85
                    and text.endswith(":")
                    and not text.startswith(("•", "Note:", "Penalty:", "Clause "))
                )
                if is_subhead:
                    flush_para()
                    current_h3 = text.rstrip(":")
                    if pdf_page == 15 and text in ("(i) Absolute Grading:", "(ii) Relative Grading:"):
                        # Handled directly inside the transcribed vision markdown block.
                        continue
                    elements.append(
                        Element("subhead", text, pdf_page, printed_page, current_h1, current_h2, current_h3)
                    )
                    continue

                # Start a new paragraph block on explicit structural markers.
                starts_new = (
                    text.startswith("•")
                    or bool(re.match(r"^(Clause\s+\d+:|Penalty:|Note:|Q\s*:|A\s*:)", text))
                    or bool(re.match(r"^[A-Z][A-Za-z0-9 &()/\-]{1,48}:\s", text))
                    and current_h2 == "Terminology"
                )
                if starts_new:
                    flush_para()
                para_buf.append(text)

            flush_para()

            for idx, (_, ttext) in enumerate(real_tables):
                if idx not in emitted_tables:
                    elements.append(
                        Element(
                            kind="table",
                            text=ttext,
                            pdf_page=pdf_page,
                            printed_page=printed_page,
                            h1=current_h1,
                            h2=current_h2,
                            h3=current_h3,
                        )
                    )

            if pdf_page in vision_markdowns:
                md_text = vision_markdowns[pdf_page]
                if md_text:
                    sub_blocks = _split_vision_markdown_sections(md_text)
                    for hint, block in sub_blocks:
                        sub_h3 = hint.rstrip(":") if hint else current_h3
                        elements.append(
                            Element(
                                kind="table",
                                text=block,
                                pdf_page=pdf_page,
                                printed_page=printed_page,
                                h1=current_h1,
                                h2=current_h2,
                                h3=sub_h3,
                            )
                        )

    return elements, page_map


def _word_count(text: str) -> int:
    return len(text.split())


def _group_atomic_units(section_elements: list[Element]) -> list[list[Element]]:
    """Keep clauses with their penalties, Q&As together, and subheads with their body."""
    units: list[list[Element]] = []
    i = 0
    n = len(section_elements)
    while i < n:
        el = section_elements[i]
        if el.kind == "heading":
            i += 1
            continue

        # Merge a subhead with the immediately following text or table block.
        if el.kind == "subhead" and i + 1 < n:
            group = [el, section_elements[i + 1]]
            i += 2
            units.append(group)
            continue

        # Keep numbered Clause N together with its Penalty paragraph(s), even across pages.
        if re.match(r"^Clause\s+\d+\s*:", el.text):
            group = [el]
            i += 1
            while i < n:
                nxt = section_elements[i]
                if nxt.kind in ("heading", "subhead") or re.match(r"^Clause\s+\d+\s*:", nxt.text):
                    break
                if nxt.text.startswith("Penalty:") or (
                    len(group) == 1 and not nxt.text.startswith("•")
                ):
                    group.append(nxt)
                    i += 1
                    continue
                break
            units.append(group)
            continue

        # Keep FAQ question with its answer paragraph.
        if re.match(r"^Q\s*:", el.text):
            group = [el]
            i += 1
            while i < n and not re.match(r"^Q\s*:", section_elements[i].text) and section_elements[i].kind != "heading":
                group.append(section_elements[i])
                i += 1
                if group[-1].text.startswith("A:") or " A:" in group[-1].text:
                    break
            units.append(group)
            continue

        # Merge orphaned continuation text (starts lowercase or lacks leading marker) after prior unit.
        if (
            units
            and el.kind == "text"
            and not el.text.startswith(("•", "Note:", "Clause ", "Penalty:", "Q:"))
            and not (el.h2 == "Terminology" and re.match(r"^[A-Z][A-Za-z0-9 &()/\-]{1,48}:\s", el.text))
            and (el.text[0].islower() or el.pdf_page != units[-1][-1].pdf_page)
        ):
            if not re.match(r"^[A-Z][^:]{0,40}:", el.text) and units[-1][-1].kind == "text":
                units[-1].append(el)
                i += 1
                continue

        units.append([el])
        i += 1
    return units


def build_chunks(elements: list[Element]) -> list[Chunk]:
    """Group continuous elements by H1/H2 section, then pack atomic units into 150-350 word chunks."""
    sections: list[tuple[str, str, list[Element]]] = []
    for el in elements:
        section_name = el.h2 or el.h1 or "Document"
        section_path = f"{el.h1} > {el.h2}" if el.h1 and el.h2 else section_name
        if not sections or sections[-1][1] != section_path:
            sections.append((section_name, section_path, [el]))
        else:
            sections[-1][2].append(el)

    chunks: list[Chunk] = []
    chunk_num = 1

    for section_name, section_path, sec_els in sections:
        units = _group_atomic_units(sec_els)
        if not units:
            continue

        packed_groups: list[list[Element]] = []
        current_group: list[Element] = []
        current_words = 0

        for unit in units:
            unit_text = "\n".join(e.text for e in unit)
            unit_words = _word_count(unit_text)
            has_table = any(e.kind == "table" for e in unit)

            # Flush before a table if the current chunk is already sizable, so tables stay paired with their title.
            if current_group and (
                current_words + unit_words > TARGET_MAX_WORDS
                or (has_table and current_words >= 120)
            ):
                packed_groups.append(current_group)
                current_group = []
                current_words = 0

            current_group.extend(unit)
            current_words += unit_words

        if current_group:
            # Merge a tiny trailing tail back into the previous chunk when still within reasonable bounds.
            if (
                packed_groups
                and current_words < 80
                and _word_count("\n".join(e.text for e in packed_groups[-1])) + current_words <= 420
                and not any(e.kind == "table" for e in current_group)
            ):
                packed_groups[-1].extend(current_group)
            else:
                packed_groups.append(current_group)

        # Keep an intro heading section non-empty only if it actually has body text.
        total_in_section = len(packed_groups)
        for sec_idx, group in enumerate(packed_groups):
            body = "\n".join(e.text for e in group).strip()
            if not body:
                continue
            pdf_pages = sorted({e.pdf_page for e in group})
            printed_pages = sorted({e.printed_page for e in group})
            full_text = f"{section_path}\n{body}"
            chunks.append(
                Chunk(
                    id=f"c{chunk_num:03d}",
                    section=section_name,
                    section_path=section_path,
                    section_index=sec_idx,
                    section_total=total_in_section,
                    printed_pages=printed_pages,
                    pdf_pages=pdf_pages,
                    text=full_text,
                )
            )
            chunk_num += 1

    return chunks


def index_chunks(chunks: list[Chunk]) -> None:
    """Persist chunks JSON, BM25 index, and ChromaDB cosine vector index."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    CHUNKS_PATH.write_text(
        json.dumps([asdict(c) for c in chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    corpus_tokens = [tokenize(c.text) for c in chunks]
    bm25 = BM25Okapi(corpus_tokens)
    with BM25_PATH.open("wb") as f:
        pickle.dump({"bm25": bm25, "ids": [c.id for c in chunks]}, f)

    FASTEMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    embedder = TextEmbedding(model_name=EMBEDDING_MODEL, cache_dir=str(FASTEMBED_CACHE_DIR))
    embeddings = [vec.tolist() for vec in embedder.embed([c.text for c in chunks])]

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    existing = {col.name for col in client.list_collections()}
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embeddings,
        metadatas=[
            {
                "section": c.section,
                "section_path": c.section_path,
                "section_index": c.section_index,
                "section_total": c.section_total,
                "printed_pages": json.dumps(c.printed_pages),
                "pdf_pages": json.dumps(c.pdf_pages),
            }
            for c in chunks
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest KLH_Document.pdf into ChromaDB and BM25.")
    parser.add_argument("--refresh-tables", action="store_true", help="Re-run Gemini vision on image-table pages.")
    parser.add_argument("--dump-only", action="store_true", help="Parse and dump chunks.json without rebuilding indexes.")
    args = parser.parse_args()

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Missing PDF at {PDF_PATH}")

    elements, page_map = parse_pdf(PDF_PATH, refresh_tables=args.refresh_tables)
    mismatches = [p for p in page_map if p["printed_page"] != p["pdf_page"] + 1]
    print(f"Parsed {len(page_map)} PDF pages; page-offset mismatches: {mismatches}")

    chunks = build_chunks(elements)
    print(f"Built {len(chunks)} chunks")

    if args.dump_only:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        CHUNKS_PATH.write_text(
            json.dumps([asdict(c) for c in chunks], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return

    index_chunks(chunks)
    print(f"Indexed {len(chunks)} chunks into ChromaDB ({CHROMA_DIR}) and BM25 ({BM25_PATH})")


if __name__ == "__main__":
    main()
