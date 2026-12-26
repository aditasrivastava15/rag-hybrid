from __future__ import annotations

import httpx
import pytest


def test_root_returns_html_demo_posting_to_query(ready_api_url: str) -> None:
    r = httpx.get(f"{ready_api_url}/", timeout=10.0)
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "").lower()
    html = r.text
    assert "/query" in html
    assert "<html" in html.lower() or "<!doctype html" in html.lower()


def test_health_contract_when_ready_and_openai_unset(ready_api_url: str) -> None:
    r = httpx.get(f"{ready_api_url}/health", timeout=10.0)
    assert r.status_code == 200
    body = r.json()

    assert set(body.keys()) == {
        "status",
        "corpus_ready",
        "chroma_ready",
        "openai_configured",
        "models",
    }
    assert body["status"] == "ok"
    assert body["corpus_ready"] is True
    assert body["chroma_ready"] is True
    assert body["openai_configured"] is False

    models = body["models"]
    assert set(models.keys()) == {"llm", "embedding", "reranker", "nli"}
    for key, val in models.items():
        assert isinstance(val, str) and val.strip(), f"models.{key} must be non-empty str"
    assert "gpt-4o" in models["llm"].lower()
    assert "bge-small-en-v1.5" in models["embedding"].lower()
    assert "bge-reranker" in models["reranker"].lower()


def test_search_defaults_and_hit_schema(ready_api_url: str) -> None:
    query = "How many working days of 100% paid sick leave does GitLab provide?"
    r = httpx.post(f"{ready_api_url}/search", json={"query": query}, timeout=60.0)
    assert r.status_code == 200, r.text
    body = r.json()

    assert set(body.keys()) == {"query", "mode", "hits"}
    assert body["query"] == query
    assert body["mode"] == "hybrid_rerank"
    hits = body["hits"]
    assert isinstance(hits, list) and 1 <= len(hits) <= 5

    expected_hit_keys = {
        "chunk_id",
        "doc_id",
        "title",
        "section",
        "page",
        "source_path",
        "url",
        "score",
        "text",
    }
    for hit in hits:
        assert set(hit.keys()) == expected_hit_keys
        for str_key in ("chunk_id", "doc_id", "title", "section", "source_path", "url", "text"):
            assert isinstance(hit[str_key], str)
        assert hit["chunk_id"].strip()
        assert hit["text"].strip()
        assert hit["page"] is None or isinstance(hit["page"], int)
        assert isinstance(hit["score"], (int, float)) and not isinstance(hit["score"], bool)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_search_all_four_modes_deduped_sorted_and_relevant(ready_api_url: str, mode: str) -> None:
    query = "What is GitLab's daily meal reimbursement limit while traveling on company business?"
    r = httpx.post(
        f"{ready_api_url}/search",
        json={"query": query, "mode": mode, "top_k": 5},
        timeout=60.0,
    )
    assert r.status_code == 200, f"mode={mode}: {r.status_code} {r.text}"
    body = r.json()

    assert body["mode"] == mode
    hits = body["hits"]
    assert len(hits) == 5

    chunk_ids = [h["chunk_id"] for h in hits]
    assert len(chunk_ids) == len(set(chunk_ids)), f"Duplicate chunk_ids in mode={mode}: {chunk_ids}"

    scores = [float(h["score"]) for h in hits]
    assert scores == sorted(scores, reverse=True), f"Hits not sorted descending in mode={mode}: {scores}"

    # Ground-truth check from the GitLab handbook slice: expenses page should appear in top 5
    assert any("expenses" in h["source_path"].lower() or "expenses" in h["doc_id"].lower() for h in hits), (
        f"Expected finance/expenses hit in top 5 for mode={mode}, got {[h['source_path'] for h in hits]}"
    )


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_search_top_k_boundaries_1_and_30(ready_api_url: str, mode: str) -> None:
    query = "password length requirements"
    r1 = httpx.post(
        f"{ready_api_url}/search",
        json={"query": query, "mode": mode, "top_k": 1},
        timeout=60.0,
    )
    assert r1.status_code == 200, r1.text
    assert len(r1.json()["hits"]) == 1

    r30 = httpx.post(
        f"{ready_api_url}/search",
        json={"query": query, "mode": mode, "top_k": 30},
        timeout=60.0,
    )
    assert r30.status_code == 200, r30.text
    hits30 = r30.json()["hits"]
    assert 1 <= len(hits30) <= 30
    ids30 = [h["chunk_id"] for h in hits30]
    assert len(ids30) == len(set(ids30)), f"Duplicate chunk_ids at top_k=30 for mode={mode}"


def test_search_max_length_2000_char_query_accepted(ready_api_url: str) -> None:
    base = "GitLab expense policy "
    q2000 = (base * (2000 // len(base) + 1))[:2000]
    assert len(q2000) == 2000
    r = httpx.post(
        f"{ready_api_url}/search",
        json={"query": q2000, "mode": "bm25", "top_k": 3},
        timeout=30.0,
    )
    assert r.status_code == 200, f"Expected 200 for 2000-char query, got {r.status_code}: {r.text}"


def test_search_zero_lexical_overlap_in_bm25_no_500(ready_api_url: str) -> None:
    r = httpx.post(
        f"{ready_api_url}/search",
        json={"query": "xyzzyplughqwerty999888777", "mode": "bm25", "top_k": 5},
        timeout=30.0,
    )
    assert r.status_code == 200, f"Expected 200 for unmatched BM25 query, got {r.status_code}: {r.text}"
    body = r.json()
    assert body["mode"] == "bm25"
    assert isinstance(body["hits"], list)


def test_search_query_with_surrounding_whitespace_accepted(ready_api_url: str) -> None:
    r = httpx.post(
        f"{ready_api_url}/search",
        json={"query": "   paid sick leave   ", "mode": "bm25", "top_k": 3},
        timeout=30.0,
    )
    assert r.status_code == 200, f"Expected 200 for query with surrounding whitespace, got {r.status_code}: {r.text}"
    assert len(r.json()["hits"]) >= 1


def test_search_hybrid_fuses_bm25_and_dense_and_rerank_rescores(ready_api_url: str) -> None:
    query = "How far in advance should team members book domestic and international flights in Navan?"
    bm25_resp = httpx.post(
        f"{ready_api_url}/search",
        json={"query": query, "mode": "bm25", "top_k": 25},
        timeout=60.0,
    )
    dense_resp = httpx.post(
        f"{ready_api_url}/search",
        json={"query": query, "mode": "dense", "top_k": 25},
        timeout=60.0,
    )
    hybrid_resp = httpx.post(
        f"{ready_api_url}/search",
        json={"query": query, "mode": "hybrid", "top_k": 30},
        timeout=60.0,
    )
    rerank_resp = httpx.post(
        f"{ready_api_url}/search",
        json={"query": query, "mode": "hybrid_rerank", "top_k": 5},
        timeout=60.0,
    )
    for resp in (bm25_resp, dense_resp, hybrid_resp, rerank_resp):
        assert resp.status_code == 200, resp.text

    bm25_ids = {h["chunk_id"] for h in bm25_resp.json()["hits"]}
    dense_ids = {h["chunk_id"] for h in dense_resp.json()["hits"]}
    union_ids = bm25_ids | dense_ids

    hybrid_hits = hybrid_resp.json()["hits"]
    hybrid_ids = [h["chunk_id"] for h in hybrid_hits]
    assert len(hybrid_ids) == len(set(hybrid_ids)), "Hybrid hits must be deduplicated"
    assert set(hybrid_ids).issubset(union_ids), (
        "Hybrid top-30 hits should come from fusing dense top-25 and BM25 top-25 candidates"
    )

    rerank_hits = rerank_resp.json()["hits"]
    rerank_ids = [h["chunk_id"] for h in rerank_hits]
    assert set(rerank_ids).issubset(set(hybrid_ids)), (
        "hybrid_rerank top-5 should be selected from the fused hybrid top-30 candidates"
    )
    # RRF scores with k=60 are tiny positive fractions (<= 2/61 ~= 0.033); bge-reranker scores differ
    hybrid_score_map = {h["chunk_id"]: h["score"] for h in hybrid_hits}
    assert all(0.0 < s <= (2.0 / 61.0) + 1e-6 for s in hybrid_score_map.values()), (
        f"Expected RRF (k=60) scores in (0, 2/61], got {list(hybrid_score_map.values())[:5]}"
    )
    assert any(
        abs(h["score"] - hybrid_score_map[h["chunk_id"]]) > 1e-4 for h in rerank_hits
    ), "Expected hybrid_rerank to rescore candidates with bge-reranker"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "   \t\n  "},
        {"query": "a" * 2001},
        {"query": "sick leave", "mode": "invalid_mode"},
        {"query": "sick leave", "mode": ""},
        {"query": "sick leave", "top_k": 0},
        {"query": "sick leave", "top_k": -1},
        {"query": "sick leave", "top_k": 31},
        {"query": "sick leave", "top_k": "five"},
    ],
)
def test_search_validation_errors_return_422(ready_api_url: str, payload: dict) -> None:
    r = httpx.post(f"{ready_api_url}/search", json=payload, timeout=10.0)
    assert r.status_code == 422, f"Expected 422 for {payload}, got {r.status_code}: {r.text}"


@pytest.mark.parametrize(
    "payload",
    [
        {"query": "What is GitLab's sick leave policy?"},
        {"query": "What is GitLab's sick leave policy?", "top_k": 1},
        {"query": "What is GitLab's sick leave policy?", "top_k": 10},
        {"query": "x" * 2000, "top_k": 5},
    ],
)
def test_query_returns_503_when_openai_api_key_unset(ready_api_url: str, payload: dict) -> None:
    r = httpx.post(f"{ready_api_url}/query", json=payload, timeout=30.0)
    assert r.status_code == 503, (
        f"Expected 503 when OPENAI_API_KEY is unset for {payload}, got {r.status_code}: {r.text}"
    )
    body_text = r.text.lower()
    assert "openai" in body_text or "api_key" in body_text or "api key" in body_text, (
        f"Expected clear OPENAI_API_KEY message in 503 response, got: {r.text}"
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "   \t\n  "},
        {"query": "a" * 2001},
        {"query": "sick leave", "top_k": 0},
        {"query": "sick leave", "top_k": -5},
        {"query": "sick leave", "top_k": 11},
        {"query": "sick leave", "top_k": "five"},
    ],
)
def test_query_validation_errors_return_422(ready_api_url: str, payload: dict) -> None:
    r = httpx.post(f"{ready_api_url}/query", json=payload, timeout=10.0)
    assert r.status_code == 422, f"Expected 422 for {payload}, got {r.status_code}: {r.text}"
