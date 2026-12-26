# RAG Pipeline with Hybrid Search

Design for a grounded question-answering system over GitLab’s public company handbook.

## 1. Goal

A user asks a question about company policy or process. The system retrieves the relevant handbook passages, writes an answer from those passages, and returns citations that have been checked. If the handbook does not support an answer, the system refuses.

## 2. Corpus

The documents are a pinned slice of GitLab’s published handbook, which is the company’s public operating manual. The first version covers communication, people policies and time off, remote onboarding, travel and expenses, security awareness, and a few engineering or IT pages. The full handbook is over 2,000 pages, so the rest stays out of the first index. Handbook text is CC BY-SA 4.0 and will be credited.

Source: [handbook.gitlab.com](https://handbook.gitlab.com/handbook/)

## 3. Architecture

The system has two paths.

Offline ingest loads markdown, hashes each file with SHA-256, and skips a file that has not changed. Changed files are cleaned and split by heading, then into 512–1024 token windows with overlap. Each chunk stores `chunk_id`, `doc_id`, title, section, page when available, source path, and public URL. The same chunks are written to two indexes: dense vectors in Chroma, and a BM25 lexical index.

Online query starts at a FastAPI endpoint. Dense search and BM25 search each return their top 25 chunks. Reciprocal rank fusion with `k = 60` merges the lists. The fused list is deduplicated to the top 30. A `bge-reranker` scores those 30 against the question and keeps the top 5. DeepSeek (`deepseek-chat`) writes the answer from those 5 chunks, and each chunk is labeled with its `chunk_id`.

```mermaid
flowchart TD
  loadDocs[LoadHandbookMarkdown] --> hashFile[ComputeSHA256]
  hashFile --> changed{Changed}
  changed -->|No| skipFile[Skip]
  changed -->|Yes| chunker[StructureAwareChunker]
  chunker --> chroma[ChromaDenseIndex]
  chunker --> bm25Index[BM25Index]
  userQuery[POSTQuery] --> denseTop[DenseSearchTop25]
  userQuery --> bm25Top[BM25SearchTop25]
  denseTop --> rrf[RRFFusionK60]
  bm25Top --> rrf
  rrf --> dedupe[DeduplicateTop30]
  dedupe --> rerank[BgeRerankerTop5]
  rerank --> prompt[DeepSeekWithChunkIds]
  prompt --> idCheck[CitationIdAndQuoteCheck]
  idCheck --> nliCheck[NLIEntailmentCheck]
  nliCheck --> grounded[GroundedJSONOrRefusal]
```

## 4. Citation checks

Every answer goes through two checks before it is returned.

1. ID check: every cited `chunk_id` was in the top 5 context, and every quote appears in that chunk.
2. Entailment check: a local NLI model checks that the cited passage supports the claim.

A claim that fails either check is dropped. If no supported claim remains, the system returns a refusal. The JSON response includes the answer, verified citations, source metadata, and whether the system abstained.

## 5. Stack

- Backend: Python, FastAPI
- Retrieval: dense embeddings (`bge-small-en-v1.5`) + BM25 + `bge-reranker`
- Vector store: Chroma
- Answer model: DeepSeek (`deepseek-chat`, via DeepSeek’s OpenAI-compatible API at `https://api.deepseek.com`)
- Deploy: Docker, after the local service runs

Embeddings, BM25, reranking, and the NLI check run locally. DeepSeek is used only to write the answer.

## 6. Evaluation

About 24 questions will be written by hand, with gold chunks, including factual, multi-page, and unanswerable items. Four retrievers are scored on the same questions: BM25, dense, hybrid, and hybrid plus rerank.

Retrieval metrics: Recall@K, MRR, nDCG@K.

Generation metrics: faithfulness and citation accuracy.

Unanswerable questions are scored separately by whether the system abstains.

## 7. First-version limits

The first version searches the pinned handbook slice. It does not ingest the full 2,000-page handbook, and it does not add PDF or HTML parsers until a later corpus needs them. Docker packaging is part of the design. The first runnable path is the local FastAPI service.

## 8. Public API and CLI contracts

### HTTP endpoints

- `GET /` — returns `200` with a minimal HTML demo page that posts questions to `/query`.
- `GET /health` — returns `200` JSON:
  `{"status": "ok", "corpus_ready": bool, "chroma_ready": bool, "deepseek_configured": bool, "models": {"llm": str, "embedding": str, "reranker": str, "nli": str}}`.
- `POST /search` — request JSON:
  `{"query": str, "mode": "bm25" | "dense" | "hybrid" | "hybrid_rerank", "top_k": int}` (defaults: `mode = "hybrid_rerank"`, `top_k = 5`, `top_k` in `1..30`, non-empty `query` up to 2000 chars).
  Response `200` JSON:
  `{"query": str, "mode": str, "hits": [{"chunk_id": str, "doc_id": str, "title": str, "section": str, "page": int | null, "source_path": str, "url": str, "score": float, "text": str}]}`.
- `POST /query` — request JSON:
  `{"query": str, "top_k": int}` (default: `top_k = 5`, `top_k` in `1..10`, non-empty `query` up to 2000 chars).
  Response `200` JSON:
  `{"query": str, "answer": str, "abstained": bool, "citations": [{"chunk_id": str, "doc_id": str, "title": str, "section": str, "page": int | null, "url": str, "quote": str, "entailment_score": float | null}], "retrieved_chunk_ids": [str]}`.

### Error and edge-case behavior

- Empty, whitespace-only, or out-of-range inputs return `422`.
- Calling `/search` or `/query` before ingestion has built the corpus/index returns `503` with a clear message.
- Calling `/query` when `DEEPSEEK_API_KEY` is not set returns `503` with a clear message.
- If a query retrieves no supported evidence, or if all generated claims fail either citation verification layer, `POST /query` returns `200` with `abstained: true`, `citations: []`, and an insufficient-evidence message.

### CLI commands and project files

- `data/sources.json` — pinned GitLab handbook commit SHA and markdown file paths.
- `python -m app.ingest` — fetches pinned markdown into `data/raw/`, skips files whose SHA-256 matches `data/manifest.json`, chunks changed files, writes `data/chunks.jsonl`, and updates the Chroma index in `data/chroma/`. Supports `--local-dir <path>` to ingest local markdown files without network access.
- `python -m app.evaluate --retrieval-only` — scores `bm25`, `dense`, `hybrid`, and `hybrid_rerank` on `data/questions.jsonl` and `data/relevance.jsonl` (Recall@K, MRR, nDCG@K) without calling DeepSeek.
- `python -m app.evaluate` — runs retrieval evaluation plus generation metrics (faithfulness, citation accuracy, unanswerable abstention) when `DEEPSEEK_API_KEY` is set.
- `Dockerfile` and `docker-compose.yml` — container packaging for the FastAPI service.

## 9. How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

1. Ingest the pinned handbook slice and build the local indexes:
   ```bash
   python -m app.ingest
   ```
2. Start the API locally:
   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
3. Run retrieval evaluation (no DeepSeek key required):
   ```bash
   python -m app.evaluate --retrieval-only
   ```
4. Run full evaluation including grounded generation (requires `DEEPSEEK_API_KEY` in `.env`):
   ```bash
   python -m app.evaluate
   ```
5. Run the test suite:
   ```bash
   pytest
   ```

Docker is not installed on this machine yet, so the local `.venv` + `uvicorn` workflow is the primary verified run path; `Dockerfile` and `docker-compose.yml` are still included for deployment.
