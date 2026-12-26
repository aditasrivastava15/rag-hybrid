from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from tests.conftest import start_uvicorn, stop_uvicorn


def test_unready_root_returns_html_demo(unready_api_url: str) -> None:
    r = httpx.get(f"{unready_api_url}/", timeout=10.0)
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "").lower()
    assert "/query" in r.text


def test_unready_health_reports_not_ready(unready_api_url: str) -> None:
    r = httpx.get(f"{unready_api_url}/health", timeout=10.0)
    assert r.status_code == 200
    body = r.json()

    assert body["status"] == "ok"
    assert body["corpus_ready"] is False
    assert body["chroma_ready"] is False
    assert body["deepseek_configured"] is False
    assert "openai_configured" not in body

    models = body["models"]
    assert isinstance(models, dict)
    for key in ("llm", "embedding", "reranker", "nli"):
        assert key in models and isinstance(models[key], str) and models[key].strip()
    assert models["llm"] == "deepseek-chat"


def test_unready_search_returns_503_with_clear_message(unready_api_url: str) -> None:
    r = httpx.post(
        f"{unready_api_url}/search",
        json={"query": "What is the time off policy?"},
        timeout=10.0,
    )
    assert r.status_code == 503, f"Expected 503 when corpus/index missing, got {r.status_code}: {r.text}"
    msg = r.text.strip()
    assert msg and len(msg) > 5


def test_unready_query_returns_503_with_clear_message(unready_api_url: str) -> None:
    r = httpx.post(
        f"{unready_api_url}/query",
        json={"query": "What is the time off policy?"},
        timeout=10.0,
    )
    assert r.status_code == 503, f"Expected 503 when corpus/index missing, got {r.status_code}: {r.text}"
    msg = r.text.strip()
    assert msg and len(msg) > 5


@pytest.mark.parametrize(
    "endpoint,payload",
    [
        ("/search", {"query": ""}),
        ("/search", {"query": "   "}),
        ("/search", {"query": "ok", "top_k": 0}),
        ("/search", {"query": "ok", "top_k": 31}),
        ("/query", {"query": ""}),
        ("/query", {"query": "   "}),
        ("/query", {"query": "ok", "top_k": 0}),
        ("/query", {"query": "ok", "top_k": 11}),
    ],
)
def test_unready_validation_errors_still_return_422(
    unready_api_url: str, endpoint: str, payload: dict
) -> None:
    r = httpx.post(f"{unready_api_url}{endpoint}", json=payload, timeout=10.0)
    assert r.status_code == 422, f"Expected 422 for {endpoint} {payload}, got {r.status_code}: {r.text}"


def test_empty_uninitialized_chroma_dir_reports_not_ready_and_503(tmp_path: Path) -> None:
    """An existing empty data/chroma/ directory must still report chroma_ready=false and 503."""
    data_dir = tmp_path / "partial_data"
    chroma_dir = data_dir / "chroma"
    chroma_dir.mkdir(parents=True)

    chunks_path = data_dir / "chunks.jsonl"
    sample_chunk = {
        "chunk_id": "sample__c0001",
        "doc_id": "sample",
        "title": "Sample Policy",
        "section": "Overview",
        "page": None,
        "source_path": "sample.md",
        "url": "https://handbook.gitlab.com/handbook/sample/",
        "text": "Sample Policy — Overview\n\nTeam members receive 100% paid sick leave for short-term illness.",
    }
    chunks_path.write_text(json.dumps(sample_chunk) + "\n", encoding="utf-8")

    proc, url = start_uvicorn(
        extra_env={
            "DATA_DIR": str(data_dir),
            "RAW_DIR": str(data_dir / "raw"),
            "CHROMA_DIR": str(chroma_dir),
            "CHUNKS_PATH": str(chunks_path),
        }
    )
    try:
        health = httpx.get(f"{url}/health", timeout=10.0)
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["corpus_ready"] is True
        assert body["chroma_ready"] is False, (
            f"Expected chroma_ready=False for empty uninitialized chroma dir, got {body}"
        )

        for mode in ("dense", "hybrid", "hybrid_rerank"):
            r = httpx.post(
                f"{url}/search",
                json={"query": "paid sick leave", "mode": mode, "top_k": 3},
                timeout=15.0,
            )
            assert r.status_code == 503, (
                f"Expected 503 for mode={mode} with uninitialized chroma dir, got {r.status_code}: {r.text}"
            )
            assert r.text.strip()

        rq = httpx.post(
            f"{url}/query",
            json={"query": "paid sick leave"},
            timeout=15.0,
        )
        assert rq.status_code == 503, (
            f"Expected 503 for /query with uninitialized chroma dir, got {rq.status_code}: {rq.text}"
        )
        assert rq.text.strip()
    finally:
        stop_uvicorn(proc)


def test_health_reports_deepseek_configured_when_env_set(tmp_path: Path) -> None:
    empty = tmp_path / "empty_for_key_check"
    empty.mkdir()
    proc, url = start_uvicorn(
        extra_env={
            "DEEPSEEK_API_KEY": "sk-test-placeholder",
            "DATA_DIR": str(empty),
            "RAW_DIR": str(empty / "raw"),
            "CHROMA_DIR": str(empty / "chroma"),
            "CHUNKS_PATH": str(empty / "chunks.jsonl"),
        }
    )
    try:
        r = httpx.get(f"{url}/health", timeout=10.0)
        assert r.status_code == 200
        body = r.json()
        assert body["deepseek_configured"] is True
        assert body["models"]["llm"] == "deepseek-chat"
    finally:
        stop_uvicorn(proc)
