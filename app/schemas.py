"""Request and response schemas for the FastAPI endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


def _validate_query(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("query must not be empty or whitespace-only")
    return stripped


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    corpus_ready: bool
    chroma_ready: bool
    deepseek_configured: bool
    models: dict[str, str]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=30)

    @field_validator("query")
    @classmethod
    def validate_query_non_blank(cls, value: str) -> str:
        return _validate_query(value)


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str
    page: int | None = None
    source_path: str
    url: str
    score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    mode: RetrievalMode
    hits: list[SearchHit]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)

    @field_validator("query")
    @classmethod
    def validate_query_non_blank(cls, value: str) -> str:
        return _validate_query(value)


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str
    page: int | None = None
    url: str
    quote: str
    entailment_score: float | None = None


class QueryResponse(BaseModel):
    query: str
    answer: str
    abstained: bool
    citations: list[Citation]
    retrieved_chunk_ids: list[str]
