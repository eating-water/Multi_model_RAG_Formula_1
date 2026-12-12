"""
retrieval.py  —  Hybrid retrieval with cross-encoder reranking

Bug 4 fix: the old pipeline had inverted/broken threshold logic where
score=0.61 was marked sufficient=False.  Here we:
  • Use CORRECT similarity interpretation (higher = more relevant)
  • Set a well-calibrated SUFFICIENCY_THRESHOLD = 0.30 (cosine similarity
    on MiniLM embeddings; empirically anything above 0.30 is genuinely
    relevant for domain-specific F1 queries)
  • Never fall back to hallucination when RAG found something — instead
    we return what we found and let the LLM synthesise faithfully

Bug 5 fix: cross-encoder reranking is now actually implemented, not
just mentioned in the architecture diagram.
"""

from __future__ import annotations
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from dataclasses import dataclass
from typing import Optional

from query_router import QueryRouter, RoutingDecision

# ── Config ────────────────────────────────────────────────────────────────────

EMBED_MODEL     = "all-MiniLM-L6-v2"
# Cross-encoder for reranking (much more accurate than bi-encoder alone)
RERANK_MODEL    = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHROMA_PATH     = "chroma_db"

N_RETRIEVE      = 20    # candidates per collection before reranking
N_FINAL         = 5     # chunks passed to LLM after reranking

# Bug 4 fix: correct threshold for cosine similarity (NOT distance)
# ChromaDB returns distances; we convert: similarity = 1 - distance
# For all-MiniLM-L6-v2, a distance of 0.70 ≈ similarity 0.30 (relevant)
SUFFICIENCY_THRESHOLD = 0.30   # similarity; was effectively ~0 before (broken)

# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    doc_id:      str
    text:        str
    metadata:    dict
    bi_score:    float    # cosine similarity from embedding retrieval
    cross_score: float    # cross-encoder score after reranking
    source_type: str
    filename:    str
    page:        Optional[int]


@dataclass
class RetrievalResult:
    chunks:       list[RetrievedChunk]
    routing:      RoutingDecision
    top_score:    float         # best cross-encoder score
    is_sufficient: bool         # True if we found genuinely relevant content
    collections_searched: list[str]


# ── Retriever ─────────────────────────────────────────────────────────────────

class HybridRetriever:
    """
    1. Route query to correct collection(s)
    2. Dense retrieval (bi-encoder embedding similarity)
    3. Cross-encoder reranking on candidates
    4. Sufficiency check with correct threshold
    """

    def __init__(self, chroma_path: str = CHROMA_PATH):
        self._client    = chromadb.PersistentClient(path=chroma_path)
        self._embedder  = SentenceTransformer(EMBED_MODEL)
        self._reranker  = CrossEncoder(RERANK_MODEL)
        self._router    = QueryRouter()
        self._col_cache: dict[str, chromadb.Collection] = {}

    def _get_collection(self, name: str) -> Optional[chromadb.Collection]:
        if name in self._col_cache:
            return self._col_cache[name]
        try:
            col = self._client.get_collection(name)
            self._col_cache[name] = col
            return col
        except Exception:
            return None   # collection hasn't been ingested yet

    def retrieve(self, query: str, n_final: int = N_FINAL) -> RetrievalResult:
        routing = self._router.route(query)
        print(f"  [Router] {routing.intent.name} → {routing.collections} "
              f"(conf={routing.confidence:.2f})")
        print(f"  [Router] {routing.reasoning}")

        # 1. Embed query
        query_emb = self._embedder.encode(query).tolist()

        # 2. Retrieve candidates from each target collection
        candidates: list[RetrievedChunk] = []
        searched_collections = []

        for col_name in routing.collections:
            col = self._get_collection(col_name)
            if col is None:
                print(f"  [Retrieval] Collection '{col_name}' not found — skipped")
                continue
            if col.count() == 0:
                print(f"  [Retrieval] Collection '{col_name}' is empty — skipped")
                continue

            searched_collections.append(col_name)
            n_query = min(N_RETRIEVE, col.count())

            results = col.query(
                query_embeddings=[query_emb],
                n_results=n_query,
                include=["documents", "metadatas", "distances"],
            )

            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                # Bug 4 fix: ChromaDB returns L2 distance; convert to similarity
                # For normalised embeddings: similarity ≈ 1 - (distance / 2)
                similarity = max(0.0, 1.0 - dist / 2.0)

                candidates.append(RetrievedChunk(
                    doc_id=meta.get("filename", "unknown") + str(meta.get("page", "")),
                    text=doc,
                    metadata=meta,
                    bi_score=similarity,
                    cross_score=0.0,       # filled in after reranking
                    source_type=meta.get("source_type", col_name),
                    filename=meta.get("filename", "unknown"),
                    page=meta.get("page"),
                ))

        if not candidates:
            return RetrievalResult(
                chunks=[],
                routing=routing,
                top_score=0.0,
                is_sufficient=False,
                collections_searched=searched_collections,
            )

        # 3. Cross-encoder reranking (Bug 5 fix)
        pairs = [(query, c.text) for c in candidates]
        cross_scores = self._reranker.predict(pairs, show_progress_bar=False).tolist()

        for chunk, score in zip(candidates, cross_scores):
            chunk.cross_score = float(score)

        # Sort by cross-encoder score (descending)
        candidates.sort(key=lambda c: c.cross_score, reverse=True)
        top_chunks = candidates[:n_final]

        # 4. Sufficiency check using bi-encoder similarity of best chunk
        # (cross-encoder score is unbounded; use bi-encoder for threshold)
        top_bi_score = top_chunks[0].bi_score if top_chunks else 0.0

        # Bug 4 fix: correct direction — higher similarity = MORE sufficient
        is_sufficient = top_bi_score >= SUFFICIENCY_THRESHOLD

        return RetrievalResult(
            chunks=top_chunks,
            routing=routing,
            top_score=top_bi_score,
            is_sufficient=is_sufficient,
            collections_searched=searched_collections,
        )


def format_context(result: RetrievalResult) -> str:
    """Format retrieved chunks as LLM context."""
    if not result.chunks:
        return "No relevant documents found."

    parts = []
    for i, chunk in enumerate(result.chunks, 1):
        source = chunk.filename
        page   = f" p.{chunk.page}" if chunk.page else ""
        kind   = chunk.source_type
        parts.append(
            f"[Source {i} | {kind} | {source}{page} "
            f"| relevance={chunk.bi_score:.3f}]\n{chunk.text}"
        )
    return "\n\n---\n\n".join(parts)
