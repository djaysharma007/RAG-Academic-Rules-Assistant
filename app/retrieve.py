from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from fastembed import TextEmbedding

from app.ingest import (
    BM25_PATH,
    CHROMA_DIR,
    CHUNKS_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    FASTEMBED_CACHE_DIR,
    tokenize,
)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
VECTOR_TOP_K = 12
BM25_TOP_K = 12
FUSED_TOP_K = 8
RRF_K = 60


@dataclass
class RetrievedChunk:
    id: str
    section: str
    section_path: str
    section_index: int
    section_total: int
    printed_pages: list[int]
    pdf_pages: list[int]
    text: str
    score: float
    is_neighbor: bool = False
    vector_rank: int | None = None
    bm25_rank: int | None = None


class HybridRetriever:
    """Combines ChromaDB dense search and BM25 lexical search with RRF and neighbor expansion."""

    def __init__(
        self,
        chroma_dir: Path = CHROMA_DIR,
        chunks_path: Path = CHUNKS_PATH,
        bm25_path: Path = BM25_PATH,
    ) -> None:
        if not chunks_path.exists() or not bm25_path.exists() or not chroma_dir.exists():
            raise RuntimeError("Index files missing. Run `python -m app.ingest` first.")

        raw_chunks: list[dict[str, Any]] = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.chunks_by_id: dict[str, dict[str, Any]] = {c["id"]: c for c in raw_chunks}
        self.by_section_pos: dict[tuple[str, int], dict[str, Any]] = {
            (c["section_path"], int(c["section_index"])): c for c in raw_chunks
        }

        with bm25_path.open("rb") as f:
            bm25_bundle = pickle.load(f)
        self.bm25 = bm25_bundle["bm25"]
        self.bm25_ids: list[str] = bm25_bundle["ids"]

        FASTEMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.embedder = TextEmbedding(
            model_name=EMBEDDING_MODEL,
            cache_dir=str(FASTEMBED_CACHE_DIR),
        )
        client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = client.get_collection(name=COLLECTION_NAME)

    @property
    def index_size(self) -> int:
        return len(self.chunks_by_id)

    def _vector_search(self, query: str, top_k: int) -> list[str]:
        query_vec = [vec.tolist() for vec in self.embedder.embed([BGE_QUERY_PREFIX + query])]
        result = self.collection.query(query_embeddings=query_vec, n_results=min(top_k, self.index_size))
        ids = result.get("ids") or [[]]
        return list(ids[0])

    def _bm25_search(self, query: str, top_k: int) -> list[str]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(
            ((idx, float(score)) for idx, score in enumerate(scores) if score > 0),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [self.bm25_ids[idx] for idx, _ in ranked[:top_k]]

    def _to_chunk(
        self,
        chunk_id: str,
        score: float,
        is_neighbor: bool = False,
        vector_rank: int | None = None,
        bm25_rank: int | None = None,
    ) -> RetrievedChunk:
        raw = self.chunks_by_id[chunk_id]
        return RetrievedChunk(
            id=raw["id"],
            section=raw["section"],
            section_path=raw["section_path"],
            section_index=int(raw["section_index"]),
            section_total=int(raw["section_total"]),
            printed_pages=[int(p) for p in raw["printed_pages"]],
            pdf_pages=[int(p) for p in raw["pdf_pages"]],
            text=raw["text"],
            score=score,
            is_neighbor=is_neighbor,
            vector_rank=vector_rank,
            bm25_rank=bm25_rank,
        )

    def retrieve(
        self,
        query: str,
        vector_k: int = VECTOR_TOP_K,
        bm25_k: int = BM25_TOP_K,
        top_k: int = FUSED_TOP_K,
        expand_neighbors: bool = True,
    ) -> list[RetrievedChunk]:
        vec_ids = self._vector_search(query, vector_k)
        bm25_ids = self._bm25_search(query, bm25_k)
        vec_rank_map = {cid: rank for rank, cid in enumerate(vec_ids, start=1)}
        bm25_rank_map = {cid: rank for rank, cid in enumerate(bm25_ids, start=1)}

        rrf_scores: dict[str, float] = {}
        for rank, cid in enumerate(vec_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        for rank, cid in enumerate(bm25_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)

        fused_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]

        results: list[RetrievedChunk] = []
        seen: set[str] = set()
        for cid in fused_ids:
            if cid not in seen:
                results.append(
                    self._to_chunk(
                        cid,
                        rrf_scores[cid],
                        is_neighbor=False,
                        vector_rank=vec_rank_map.get(cid),
                        bm25_rank=bm25_rank_map.get(cid),
                    )
                )
                seen.add(cid)
            if expand_neighbors:
                raw = self.chunks_by_id[cid]
                total = int(raw["section_total"])
                if total > 1:
                    idx = int(raw["section_index"])
                    sec_path = raw["section_path"]
                    for offset in (-1, 1):
                        neighbor = self.by_section_pos.get((sec_path, idx + offset))
                        if neighbor and neighbor["id"] not in seen:
                            nid = neighbor["id"]
                            results.append(
                                self._to_chunk(
                                    nid,
                                    rrf_scores[cid] * 0.5,
                                    is_neighbor=True,
                                    vector_rank=vec_rank_map.get(nid),
                                    bm25_rank=bm25_rank_map.get(nid),
                                )
                            )
                            seen.add(nid)
        return results
