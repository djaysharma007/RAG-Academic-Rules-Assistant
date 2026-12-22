# Design Note: Academic Rules Assistant

## Source Document Challenges

The sole knowledge source is `data/KLH_Document.pdf` (28 PDF pages, Y25 B.Tech AI and Data Science regulations). Four properties shaped the pipeline:

1. **Rasterized tables.** Only PDF pages 4 and 15 (printed pages 5 and 16) contain embedded images. They hold the degree combination matrix and both grading tables (including `μ`, `σ`, and inequality operators). Standard PDF text extraction omits them.
2. **Page-offset shift.** Every PDF page prints `pdf_page + 1` in its top running header (verified programmatically across all 28 pages with zero mismatches, and visually on PDF pages 1, 4, and 15).
3. **Cross-page rules.** Regulations continue across page boundaries without repeating section headings (for example, Malpractice Clause 3 starts on p. 21 and its Rs. 1000 penalty lands on p. 22; Branch Transfer spans pp. 10-11).
4. **Internal contradictions.** Different sections disagree on values such as semester length (approximately 20 weeks on p. 4 vs 15+1 weeks on p. 27), recommended credits (22-24 on p. 6 vs 20-24 on pp. 28-29), and summer term months (May to June on p. 4 vs May to July on p. 27).

## Parsing and Chunking (`app/ingest.py`)

- **Headers, footers, and page numbers.** Lines are extracted with PyMuPDF `get_text("dict")`, sorted visually, and merged across same-baseline fragments (such as bullet glyphs). The running header (`Y25: B.Tech.`) supplies the printed page number before both header and footer are stripped.
- **Tables.** `pdfplumber` identifies tables, discarding single-column layout boxes (`ncols < 2`) and leading prose-banner rows inside bordered wrappers. Multi-column data rows (PEO, PO/PSO, and the College of Engineering assessment weightage table) are flattened into sentences labelled with column headers.
- **Vision tables.** PDF pages 4 and 15 are rendered at 200 DPI and passed to the Gemini vision model (`LLM_MODEL`). If full-page Markdown transcription returns empty (page 4 triggers Gemini's `RECITATION` finish reason), a fallback cell-by-cell prompt (`Row -> Column = Value`) converts the cropped image into a Markdown table. Outputs are cached in `data/cache/` and saved to `data/tables/` so they can be checked once against the rendered pages and committed without re-spending free-tier quota.
- **Structure-aware, cross-page chunking.** Colour and font metadata separate H1 (`#00008B`), H2 (`#FF4500`), and bold subsection headers ending in `:`. Elements flow continuously across page breaks before chunking. Atomic groups keep `Clause N:` tied to its `Penalty:`, FAQ `Q:` tied to `A:`, and subheadings tied to their following text or table. Groups pack toward 150-350 words, producing 60 chunks prefixed with their heading path (for example, `Program Rules & Regulations > Grading Process`). Each chunk stores sorted unique `printed_pages` and `pdf_pages` lists alongside `section_index` and `section_total`.

## Retrieval (`app/retrieve.py`)

- **Hybrid search.** Every query runs dense cosine search on `BAAI/bge-small-en-v1.5` embeddings stored in ChromaDB (top 12, using the standard BGE query prefix) and `rank_bm25` lexical search (top 12, lowercased alphanumeric tokens with a minimal grammatical stopword list that preserves negations and comparison prepositions).
- **Fusion and neighbour expansion.** Rankings merge via Reciprocal Rank Fusion (`k = 60`), keeping the top 8 chunks. Any selected chunk belonging to a multi-chunk section pulls in its immediate previous and next chunk from the same section (deduplicated) so split tables, clauses, and policies arrive intact.

## Prompting and Citations (`app/answer.py`)

- **Grounded JSON output.** The LLM runs at `temperature=0` with a strict Pydantic `response_schema` ordered `checked_notes`, `used_chunk_ids`, `conflict_note`, `answerable`, `answer`. Putting `checked_notes` first gives the model a short internal verification pass (never shown to the user) to inspect all retrieved passages, check strict integer-interval bounds, notice adjacent clauses, and spot contradicting values before drafting the answer.
- **Metadata-only citations.** The model never supplies page numbers. The server validates every returned ID against the retrieved context map, replaces any accidental raw chunk ID references (`c007`) in prose with `Section (p. X)` metadata, and builds citation buttons from stored `section`, `printed_pages`, and `pdf_pages`.
- **Refusals and errors.** Out-of-scope or prompt-injection queries return `answerable=false` or no valid IDs, triggering the fixed refusal message with no sources. Rate-limited calls retry twice with exponential backoff before returning the fixed busy message while keeping the user's question in the input box.
