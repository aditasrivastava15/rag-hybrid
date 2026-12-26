# RAG Pipeline with Hybrid Search

Grounded question-answering service over a pinned slice of GitLab's public company handbook.

- Design document: [`DESIGN.md`](DESIGN.md)
- Architecture diagram: [`architecture.svg`](architecture.svg)

## Architecture

![RAG Pipeline with Hybrid Search Architecture](architecture.svg)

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

## Evaluation results

Evaluated on 15 pinned GitLab handbook markdown pages (commit `3648f36ca0cbccf725678428a8d1e6a5fb123053`, 103 chunks) and 24 hand-labeled questions (`data/questions.jsonl`, `data/relevance.jsonl`: 12 factual, 6 multi-page, 6 unanswerable).

### Retrieval (18 answerable questions)

**Overall:**

| Mode | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| `bm25` | 0.9722 | 1.0000 | 0.9074 | 0.8884 | 0.8986 |
| `dense` | 0.8981 | 0.9167 | 0.9000 | 0.8828 | 0.8865 |
| `hybrid` | 0.9722 | 0.9722 | 0.9352 | 0.9128 | 0.9128 |
| `hybrid_rerank` | 0.9537 | 0.9722 | 0.9139 | 0.9080 | 0.9116 |

**Reported split only:**

| Mode | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| `bm25` | 0.9583 | 1.0000 | 0.8611 | 0.8392 | 0.8546 |
| `dense` | 0.8472 | 0.8750 | 0.8500 | 0.8243 | 0.8298 |
| `hybrid` | 0.9583 | 0.9583 | 0.9028 | 0.8692 | 0.8692 |
| `hybrid_rerank` | 0.9306 | 0.9583 | 0.8708 | 0.8619 | 0.8674 |

### Generation & two-layer citation verification (`deepseek-chat` + `nli-deberta-v3-small`)

- **Faithfulness (mean NLI entailment on verified citations):** `0.9846`
- **Citation accuracy (verified claims / drafted claims):** `0.7458` (improved from `0.1754` after replacing 1,600-character raw chunk windows with compact quote-anchored NLI premises)
- **Gold citation hit rate:** `0.8889` (16/18 answerable questions)
- **Unanswerable abstention rate:** `1.0000` (6/6 unanswerable questions refused)

Run locally with:

```bash
python -m app.evaluate --retrieval-only   # retrieval only, no API key required
python -m app.evaluate                    # full retrieval + generation evaluation
pytest                                    # 69 black-box tests
```

## Attribution and license

The indexed corpus is drawn from [The GitLab Handbook](https://handbook.gitlab.com/handbook/) ([source repository](https://gitlab.com/gitlab-com/content-sites/handbook)), published by GitLab Inc.

GitLab Handbook content is licensed under the [Creative Commons Attribution-ShareAlike 4.0 International License (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/). Any copied or adapted handbook pages kept locally or in derivatives remain under CC BY-SA 4.0 with attribution to GitLab.
