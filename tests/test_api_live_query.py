from __future__ import annotations

import json
import re
from typing import Iterator

import httpx
import pytest

from tests.conftest import PROJECT_ROOT, start_uvicorn, stop_uvicorn


def _load_chunks_by_id() -> dict[str, dict]:
    chunks_path = PROJECT_ROOT / "data" / "chunks.jsonl"
    result: dict[str, dict] = {}
    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            result[rec["chunk_id"]] = rec
    return result


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@pytest.fixture(scope="module")
def live_deepseek_api_url() -> Iterator[str]:
    """Live uvicorn server inheriting project .env so DEEPSEEK_API_KEY is active if configured."""
    proc, base_url = start_uvicorn(unset_deepseek=False)
    try:
        health = httpx.get(f"{base_url}/health", timeout=10.0)
        assert health.status_code == 200
        if not health.json().get("deepseek_configured"):
            pytest.skip("DEEPSEEK_API_KEY is not configured in environment/.env")
        yield base_url
    finally:
        stop_uvicorn(proc)


@pytest.mark.parametrize(
    "query",
    [
        "How many working days of 100% paid sick leave does GitLab's Sick Time policy provide?",
        "What is GitLab's daily meal reimbursement limit while traveling on company business?",
    ],
)
def test_live_query_answerable_returns_verified_grounded_citations(
    live_deepseek_api_url: str, query: str
) -> None:
    chunks_by_id = _load_chunks_by_id()

    r = httpx.post(
        f"{live_deepseek_api_url}/query",
        json={"query": query},
        timeout=120.0,
    )
    assert r.status_code == 200, f"Expected 200 from live /query, got {r.status_code}: {r.text}"
    body = r.json()

    assert set(body.keys()) == {
        "query",
        "answer",
        "abstained",
        "citations",
        "retrieved_chunk_ids",
    }
    assert body["query"] == query
    assert isinstance(body["answer"], str) and body["answer"].strip()
    assert body["abstained"] is False, f"Expected grounded answer (not abstention) for {query!r}: {body}"

    retrieved_ids = body["retrieved_chunk_ids"]
    assert isinstance(retrieved_ids, list) and 1 <= len(retrieved_ids) <= 5
    assert all(isinstance(cid, str) and cid in chunks_by_id for cid in retrieved_ids)

    citations = body["citations"]
    assert isinstance(citations, list) and len(citations) >= 1, (
        f"Expected >=1 verified citation when abstained=false: {body}"
    )

    expected_citation_keys = {
        "chunk_id",
        "doc_id",
        "title",
        "section",
        "page",
        "url",
        "quote",
        "entailment_score",
    }
    for cit in citations:
        assert set(cit.keys()) == expected_citation_keys
        for str_key in ("chunk_id", "doc_id", "title", "section", "url", "quote"):
            assert isinstance(cit[str_key], str)
        assert cit["chunk_id"] in retrieved_ids, (
            f"Cited chunk_id {cit['chunk_id']!r} not in retrieved_chunk_ids {retrieved_ids}"
        )
        assert cit["page"] is None or isinstance(cit["page"], int)
        ent = cit["entailment_score"]
        assert ent is None or (isinstance(ent, (int, float)) and not isinstance(ent, bool))
        if ent is not None:
            assert 0.0 <= float(ent) <= 1.0, f"entailment_score out of [0, 1]: {ent}"

        chunk = chunks_by_id[cit["chunk_id"]]
        assert cit["doc_id"] == chunk["doc_id"]
        assert cit["url"] == chunk["url"]

        quote = cit["quote"].strip()
        assert quote, f"Citation quote must be non-empty: {cit}"
        assert quote in chunk["text"] or _normalize_ws(quote) in _normalize_ws(chunk["text"]), (
            f"Citation quote not found in cited chunk {cit['chunk_id']}:\n"
            f"QUOTE: {quote!r}\nCHUNK: {chunk['text'][:400]!r}"
        )


def test_live_query_unanswerable_abstains_with_empty_citations(
    live_deepseek_api_url: str,
) -> None:
    query = "What is GitLab's 401(k) employer matching percentage and annual contribution limit for US employees?"
    r = httpx.post(
        f"{live_deepseek_api_url}/query",
        json={"query": query},
        timeout=120.0,
    )
    assert r.status_code == 200, f"Expected 200 from live /query, got {r.status_code}: {r.text}"
    body = r.json()

    assert set(body.keys()) == {
        "query",
        "answer",
        "abstained",
        "citations",
        "retrieved_chunk_ids",
    }
    assert body["query"] == query
    assert body["abstained"] is True, f"Expected abstained=true for unanswerable query, got: {body}"
    assert body["citations"] == [], f"Expected empty citations on abstention, got: {body['citations']}"
    assert isinstance(body["answer"], str) and body["answer"].strip()
    assert isinstance(body["retrieved_chunk_ids"], list)
