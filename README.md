# RAG Pipeline with Hybrid Search

Grounded question-answering service over a pinned slice of GitLab's public company handbook.

- Design document: [`DESIGN.md`](DESIGN.md)
- Architecture diagram: [`architecture.svg`](architecture.svg)

## Architecture

1. **Offline ingestion:** fetch a pinned markdown slice of the GitLab handbook, skip unchanged files using SHA-256 hashes, and split changed files by heading into 512–1024 token chunks with source metadata (`chunk_id`, `doc_id`, title, section, page when available, source path, and public URL).
2. **Dual indexing:** store dense embeddings (`BAAI/bge-small-en-v1.5`) in Chroma and build a BM25 lexical index over the same chunks.
3. **Hybrid retrieval and reranking:** retrieve the top 25 dense candidates and top 25 BM25 candidates in parallel, fuse with Reciprocal Rank Fusion (`k = 60`), deduplicate to the top 30, and rerank to the top 5 with `BAAI/bge-reranker-base`.
4. **Grounded generation and citation checks:** DeepSeek (`deepseek-chat`, via DeepSeek's OpenAI-compatible API at `https://api.deepseek.com`) drafts an answer from the top 5 chunks, then a two-layer verifier checks (a) `chunk_id` and quote match against the retrieved context and (b) NLI entailment support. Unsupported claims are dropped; if nothing survives, the service abstains.

## Project status

- [x] Design document and architecture diagram
- [x] Project scaffold (`app/main.py`, `app/config.py`, `app/schemas.py`, `requirements.txt`, `.env.example`)
- [x] Handbook slice ingestion and chunking (`app/ingest.py`, `data/sources.json`)
- [x] BM25 + Chroma hybrid retrieval and `bge-reranker` (`app/retrieve.py`)
- [x] DeepSeek answering and two-layer citation verifier (`app/generate.py`)
- [x] Labeled evaluation set and metrics (`app/evaluate.py`, `data/questions.jsonl`, `data/relevance.jsonl`)
- [x] Docker packaging (`Dockerfile`, `docker-compose.yml`)

## Local setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your `DEEPSEEK_API_KEY` to `.env` when you are ready to run grounded generation. Retrieval and retrieval evaluation run locally without a DeepSeek key.

Start the FastAPI service:

```bash
uvicorn app.main:app --reload
```

Routes:

- `GET /` — minimal demo page
- `GET /health` — service status and configured models
- `POST /search` — retrieval endpoint (`bm25`, `dense`, `hybrid`, `hybrid_rerank`; returns `503` before ingestion)
- `POST /query` — grounded QA endpoint with two-layer citation verification (returns `503` before ingestion or when `DEEPSEEK_API_KEY` is unset)

## Attribution and license

The indexed corpus is drawn from [The GitLab Handbook](https://handbook.gitlab.com/handbook/) ([source repository](https://gitlab.com/gitlab-com/content-sites/handbook)), published by GitLab Inc.

GitLab Handbook content is licensed under the [Creative Commons Attribution-ShareAlike 4.0 International License (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/). Any copied or adapted handbook pages kept locally or in derivatives remain under CC BY-SA 4.0 with attribution to GitLab.
