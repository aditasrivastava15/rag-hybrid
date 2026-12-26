"""FastAPI entrypoint for the GitLab handbook hybrid RAG service."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from app.config import get_settings
from app.generate import DeepSeekNotConfiguredError, generate_grounded_answer
from app.retrieve import IndexNotReadyError, get_retriever, is_chroma_ready, is_corpus_ready
from app.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SearchRequest,
    SearchResponse,
)

app = FastAPI(
    title="RAG Pipeline with Hybrid Search",
    description=(
        "Grounded question answering over a pinned slice of GitLab's public "
        "company handbook using BM25 + dense retrieval, RRF fusion, "
        "cross-encoder reranking, and two-layer citation verification."
    ),
    version="0.1.0",
)

DEMO_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RAG Pipeline with Hybrid Search</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 760px; margin: 2rem auto; padding: 0 1rem; color: #16324f; line-height: 1.5; }
    h1 { margin-bottom: 0.25rem; }
    p.sub { color: #4d6278; margin-top: 0; }
    form { display: flex; gap: 0.5rem; margin: 1.5rem 0; }
    input[type="text"] { flex: 1; padding: 0.6rem 0.75rem; font-size: 1rem; border: 1px solid #c9d5e4; border-radius: 6px; }
    button { padding: 0.6rem 1rem; font-size: 1rem; background: #1d4e89; color: #fff; border: 0; border-radius: 6px; cursor: pointer; }
    pre { background: #f3f6fb; border: 1px solid #c9d5e4; border-radius: 6px; padding: 1rem; overflow-x: auto; }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  </style>
</head>
<body>
  <h1>RAG Pipeline with Hybrid Search</h1>
  <p class="sub">Pinned GitLab handbook slice &middot; <a href="/docs">OpenAPI docs</a> &middot; <a href="/health">Health</a></p>
  <form id="ask-form">
    <input id="query-input" type="text" placeholder="Ask a GitLab handbook policy question..." required>
    <button type="submit">Ask</button>
  </form>
  <pre id="output">Submit a question to call POST /query.</pre>
  <script>
    const form = document.getElementById("ask-form");
    const input = document.getElementById("query-input");
    const output = document.getElementById("output");
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      output.textContent = "Querying...";
      try {
        const res = await fetch("/query", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: input.value.trim() }),
        });
        const data = await res.json();
        output.textContent = JSON.stringify(data, null, 2);
      } catch (err) {
        output.textContent = String(err);
      }
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return DEMO_HTML


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        corpus_ready=is_corpus_ready(settings),
        chroma_ready=is_chroma_ready(settings),
        deepseek_configured=bool(settings.deepseek_api_key),
        models={
            "llm": settings.deepseek_model,
            "embedding": settings.embedding_model,
            "reranker": settings.reranker_model,
            "nli": settings.nli_model,
        },
    )


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    settings = get_settings()
    if not is_corpus_ready(settings):
        raise HTTPException(
            status_code=503,
            detail=(
                "Corpus is not ready. Run `python -m app.ingest` to build "
                "data/chunks.jsonl and data/chroma/ before calling /search."
            ),
        )
    if request.mode != "bm25" and not is_chroma_ready(settings):
        raise HTTPException(
            status_code=503,
            detail=(
                "Chroma dense index is not ready. Run `python -m app.ingest` "
                "to build data/chroma/ before calling /search with dense or hybrid modes."
            ),
        )

    try:
        retriever = get_retriever(settings)
        hits = retriever.search(request.query, mode=request.mode, top_k=request.top_k)
    except (FileNotFoundError, IndexNotReadyError) as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Corpus or Chroma index is not ready. Run `python -m app.ingest` "
                f"before calling /search. ({exc})"
            ),
        ) from exc
    return SearchResponse(query=request.query, mode=request.mode, hits=hits)


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    settings = get_settings()
    if not is_corpus_ready(settings) or not is_chroma_ready(settings):
        raise HTTPException(
            status_code=503,
            detail=(
                "Corpus or Chroma index is not ready. Run `python -m app.ingest` "
                "before calling /query."
            ),
        )
    if not settings.deepseek_api_key:
        raise HTTPException(
            status_code=503,
            detail=(
                "DEEPSEEK_API_KEY is not set. Configure DEEPSEEK_API_KEY in your "
                "environment or .env file before calling /query."
            ),
        )

    try:
        retriever = get_retriever(settings)
        hits = retriever.search(request.query, mode="hybrid_rerank", top_k=request.top_k)
    except (FileNotFoundError, IndexNotReadyError) as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Corpus or Chroma index is not ready. Run `python -m app.ingest` "
                f"before calling /query. ({exc})"
            ),
        ) from exc
    try:
        response, _stats = generate_grounded_answer(
            request.query,
            hits,
            settings=settings,
        )
    except DeepSeekNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return response
