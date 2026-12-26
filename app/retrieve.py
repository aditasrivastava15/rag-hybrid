"""Hybrid retrieval: BM25 + dense Chroma search, RRF (k=60), and bge-reranker."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.config import Settings, get_settings, select_torch_device
from app.ingest import COLLECTION_NAME
from app.schemas import RetrievalMode, SearchHit

BM25_K1 = 1.5
BM25_B = 0.75
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

STOPWORDS = {
    "a", "an", "the", "of", "to", "and", "or", "in", "on", "for", "at", "by",
    "with", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "it", "this", "that", "these", "those", "what", "which", "who", "whom",
    "why", "how", "when", "where", "do", "does", "did", "doing", "have", "has",
    "had", "not", "no", "nor", "into", "over", "under", "than", "then", "they",
    "them", "their", "you", "your", "we", "can", "about", "also", "any", "other",
}

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")

_EMBEDDER_CACHE: dict[str, SentenceTransformer] = {}
_RERANKER_CACHE: dict[str, CrossEncoder] = {}
_RETRIEVER_CACHE: dict[tuple[str, int, int, str, str, str], "HybridRetriever"] = {}


def _stem(token: str) -> str:
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    normalized = text.lower().replace("–", " ").replace("—", " ")
    normalized = re.sub(r"(?<=\d),(?=\d)", "", normalized)
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(normalized):
        if remove_stopwords and raw in STOPWORDS:
            continue
        stemmed = _stem(raw)
        if stemmed and (not remove_stopwords or stemmed not in STOPWORDS):
            tokens.append(stemmed)
    return tokens


class IndexNotReadyError(RuntimeError):
    """Raised when the corpus or Chroma dense index is missing or uninitialized."""


def is_corpus_ready(settings: Settings) -> bool:
    return settings.chunks_path.is_file() and settings.chunks_path.stat().st_size > 0


def is_chroma_ready(settings: Settings) -> bool:
    sqlite_path = settings.chroma_dir / "chroma.sqlite3"
    if not (settings.chroma_dir.is_dir() and sqlite_path.is_file() and sqlite_path.stat().st_size > 0):
        return False
    try:
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        collection = client.get_collection(name=COLLECTION_NAME)
        return collection.count() > 0
    except Exception:
        return False


def load_chunks(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {path}")
    chunks: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if "chunk_id" not in record or "text" not in record:
                raise ValueError(f"{path}:{line_number} missing required chunk_id or text")
            chunks.append(record)
    if not chunks:
        raise ValueError(f"Corpus file is empty: {path}")
    return chunks


def _chunk_to_hit(chunk: dict[str, Any], score: float) -> SearchHit:
    return SearchHit(
        chunk_id=chunk["chunk_id"],
        doc_id=chunk["doc_id"],
        title=chunk["title"],
        section=chunk["section"],
        page=chunk.get("page"),
        source_path=chunk["source_path"],
        url=chunk["url"],
        score=round(float(score), 6),
        text=chunk["text"],
    )


class BM25Index:
    """In-memory Okapi BM25 index over chunk title, section, and text."""

    def __init__(self, chunks: list[dict[str, Any]]):
        self.chunks = chunks
        self.n = len(chunks)
        self.doc_tokens = [
            tokenize(f"{c.get('title', '')} {c.get('section', '')} {c['text']}")
            for c in chunks
        ]
        self.doc_tf = [Counter(tokens) for tokens in self.doc_tokens]
        self.doc_len = [len(tokens) for tokens in self.doc_tokens]
        self.avg_len = (sum(self.doc_len) / self.n) if self.n else 1.0
        self.df: Counter[str] = Counter()
        for counts in self.doc_tf:
            self.df.update(counts.keys())

    def _idf(self, term: str) -> float:
        df = self.df[term]
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def _score_doc(self, index: int, query_tf: Counter[str]) -> float:
        counts = self.doc_tf[index]
        length = self.doc_len[index]
        norm = BM25_K1 * (1.0 - BM25_B + BM25_B * (length / self.avg_len if self.avg_len else 1.0))
        score = 0.0
        for term, q_count in query_tf.items():
            tf = counts[term]
            if tf:
                numer = tf * (BM25_K1 + 1.0)
                score += self._idf(term) * (numer / (tf + norm)) * q_count
        return score

    def search(self, query: str, top_k: int = 25) -> list[SearchHit]:
        if not self.chunks or top_k < 1:
            return []
        tokens = tokenize(query, remove_stopwords=True)
        if not tokens:
            tokens = tokenize(query, remove_stopwords=False)
        if not tokens:
            return []
        query_tf = Counter(tokens)
        ranked: list[tuple[float, str, int]] = []
        for idx, chunk in enumerate(self.chunks):
            score = self._score_doc(idx, query_tf)
            if score > 0.0:
                ranked.append((score, chunk["chunk_id"], idx))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [_chunk_to_hit(self.chunks[idx], score) for score, _, idx in ranked[:top_k]]


def get_embedding_model(model_name: str) -> SentenceTransformer:
    model = _EMBEDDER_CACHE.get(model_name)
    if model is None:
        model = SentenceTransformer(model_name, device=select_torch_device())
        _EMBEDDER_CACHE[model_name] = model
    return model


def get_reranker_model(model_name: str) -> CrossEncoder:
    model = _RERANKER_CACHE.get(model_name)
    if model is None:
        model = CrossEncoder(model_name, device=select_torch_device())
        _RERANKER_CACHE[model_name] = model
    return model


def reciprocal_rank_fusion(
    ranked_lists: list[list[SearchHit]],
    *,
    k: int = 60,
    limit: int = 30,
) -> list[SearchHit]:
    """Merge ranked hit lists via Reciprocal Rank Fusion and deduplicate by chunk_id."""
    scores: dict[str, float] = {}
    hits_by_id: dict[str, SearchHit] = {}
    for hit_list in ranked_lists:
        for rank, hit in enumerate(hit_list, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + (1.0 / (k + rank))
            if hit.chunk_id not in hits_by_id:
                hits_by_id[hit.chunk_id] = hit

    ordered_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))[:limit]
    fused: list[SearchHit] = []
    for cid in ordered_ids:
        base = hits_by_id[cid]
        fused.append(base.model_copy(update={"score": round(scores[cid], 6)}))
    return fused


class HybridRetriever:
    """Supports bm25, dense, hybrid (RRF k=60), and hybrid_rerank (bge-reranker)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.chunks = load_chunks(settings.chunks_path)
        self.chunks_by_id = {c["chunk_id"]: c for c in self.chunks}
        self.bm25 = BM25Index(self.chunks)
        self._collection = None

    def _get_collection(self):
        if self._collection is None:
            sqlite_path = self.settings.chroma_dir / "chroma.sqlite3"
            if not (self.settings.chroma_dir.is_dir() and sqlite_path.is_file() and sqlite_path.stat().st_size > 0):
                raise IndexNotReadyError(f"Chroma index not found at {self.settings.chroma_dir}")
            try:
                client = chromadb.PersistentClient(path=str(self.settings.chroma_dir))
                collection = client.get_collection(name=COLLECTION_NAME)
                if collection.count() == 0:
                    raise IndexNotReadyError(
                        f"Chroma collection '{COLLECTION_NAME}' at {self.settings.chroma_dir} is empty."
                    )
            except IndexNotReadyError:
                raise
            except Exception as exc:
                raise IndexNotReadyError(
                    f"Chroma collection '{COLLECTION_NAME}' is unavailable at {self.settings.chroma_dir}: {exc}"
                ) from exc
            self._collection = collection
        return self._collection

    def search_bm25(self, query: str, top_k: int) -> list[SearchHit]:
        return self.bm25.search(query, top_k=top_k)

    def search_dense(self, query: str, top_k: int) -> list[SearchHit]:
        collection = self._get_collection()
        total = collection.count()
        if total == 0 or top_k < 1:
            return []
        embedder = get_embedding_model(self.settings.embedding_model)
        query_text = (
            f"{BGE_QUERY_INSTRUCTION}{query}"
            if "bge" in self.settings.embedding_model.lower()
            else query
        )
        vector = embedder.encode(
            [query_text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()
        res = collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, total),
            include=["distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]
        hits: list[SearchHit] = []
        for cid, dist in zip(ids, distances):
            chunk = self.chunks_by_id.get(cid)
            if chunk is None:
                continue
            similarity = 1.0 - float(dist)
            hits.append(_chunk_to_hit(chunk, similarity))
        return hits

    def _hybrid_candidates(self, query: str) -> list[SearchHit]:
        with ThreadPoolExecutor(max_workers=2) as pool:
            dense_fut = pool.submit(self.search_dense, query, self.settings.top_k_dense)
            bm25_fut = pool.submit(self.search_bm25, query, self.settings.top_k_bm25)
            dense_hits = dense_fut.result()
            bm25_hits = bm25_fut.result()
        return reciprocal_rank_fusion(
            [dense_hits, bm25_hits],
            k=self.settings.rrf_k,
            limit=self.settings.top_k_fused,
        )

    def search_hybrid(self, query: str, top_k: int) -> list[SearchHit]:
        fused = self._hybrid_candidates(query)
        return fused[:top_k]

    def search_hybrid_rerank(self, query: str, top_k: int) -> list[SearchHit]:
        candidates = self._hybrid_candidates(query)
        if not candidates:
            return []
        reranker = get_reranker_model(self.settings.reranker_model)
        pairs = [(query, f"{hit.title} — {hit.section}\n\n{hit.text}") for hit in candidates]
        scores = reranker.predict(pairs, show_progress_bar=False)
        scored = [
            (float(score), hit.chunk_id, hit)
            for score, hit in zip(scores, candidates)
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            hit.model_copy(update={"score": round(score, 6)})
            for score, _, hit in scored[:top_k]
        ]

    def search(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
    ) -> list[SearchHit]:
        if mode == "bm25":
            return self.search_bm25(query, top_k=top_k)
        if mode == "dense":
            return self.search_dense(query, top_k=top_k)
        if mode == "hybrid":
            return self.search_hybrid(query, top_k=top_k)
        if mode == "hybrid_rerank":
            return self.search_hybrid_rerank(query, top_k=top_k)
        raise ValueError(f"Unsupported retrieval mode: {mode}")


def get_retriever(settings: Settings | None = None) -> HybridRetriever:
    cfg = settings or get_settings()
    stat = cfg.chunks_path.stat()
    cache_key = (
        str(cfg.chunks_path.resolve()),
        stat.st_mtime_ns,
        stat.st_size,
        str(cfg.chroma_dir.resolve()),
        cfg.embedding_model,
        cfg.reranker_model,
    )
    retriever = _RETRIEVER_CACHE.get(cache_key)
    if retriever is None:
        retriever = HybridRetriever(cfg)
        _RETRIEVER_CACHE.clear()
        _RETRIEVER_CACHE[cache_key] = retriever
    return retriever
