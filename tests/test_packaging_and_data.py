from __future__ import annotations

import json
import re
from pathlib import Path

import tiktoken

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_jsonl(path: Path) -> list[dict]:
    records = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        rec = json.loads(stripped)
        assert isinstance(rec, dict), f"{path.name}:{lineno} must be a JSON object"
        records.append(rec)
    return records


def test_required_project_and_docker_files_present() -> None:
    expected = [
        "DESIGN.md",
        "requirements.txt",
        ".env.example",
        "Dockerfile",
        "docker-compose.yml",
        "data/sources.json",
        "data/questions.jsonl",
        "data/relevance.jsonl",
    ]
    for rel in expected:
        p = PROJECT_ROOT / rel
        assert p.is_file(), f"Missing required file: {rel}"
        assert p.stat().st_size > 0, f"Required file is empty: {rel}"


def test_docker_packaging_targets_fastapi_service() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    assert "requirements.txt" in dockerfile
    assert "uvicorn" in dockerfile and "app.main:app" in dockerfile
    assert "8000" in dockerfile

    assert "8000:8000" in compose or "8000" in compose
    assert "data" in compose


def test_env_example_and_compose_configure_deepseek() -> None:
    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    for content, label in ((env_example, ".env.example"), (compose, "docker-compose.yml")):
        assert "DEEPSEEK_API_KEY" in content, f"{label} missing DEEPSEEK_API_KEY"
        assert "deepseek-chat" in content, f"{label} missing deepseek-chat"
        assert "https://api.deepseek.com" in content, f"{label} missing https://api.deepseek.com"
        assert "OPENAI_API_KEY" not in content, f"{label} still references stale OPENAI_API_KEY"


def test_sources_json_pinned_gitlab_slice() -> None:
    sources = json.loads((PROJECT_ROOT / "data" / "sources.json").read_text(encoding="utf-8"))
    assert isinstance(sources, dict)

    commit_sha = sources.get("commit_sha", "")
    assert isinstance(commit_sha, str) and re.fullmatch(r"[0-9a-f]{40}", commit_sha), (
        f"Expected 40-char pinned commit SHA, got {commit_sha!r}"
    )

    files = sources.get("files")
    assert isinstance(files, list) and 5 <= len(files) <= 100, (
        "Expected a pinned slice of handbook markdown files (not empty and not full 2,000+ pages)"
    )
    assert all(isinstance(f, str) and f.endswith(".md") for f in files)

    # CC BY-SA 4.0 attribution per Section 2
    serialized = json.dumps(sources)
    assert "CC BY-SA 4.0" in serialized


def test_evaluation_dataset_structure_and_gold_consistency() -> None:
    questions = _load_jsonl(PROJECT_ROOT / "data" / "questions.jsonl")
    relevance = _load_jsonl(PROJECT_ROOT / "data" / "relevance.jsonl")

    # Section 6: "About 24 questions will be written by hand, with gold chunks,
    # including factual, multi-page, and unanswerable items."
    assert 20 <= len(questions) <= 30, f"Expected ~24 questions, got {len(questions)}"

    qids = [q["qid"] for q in questions]
    assert len(qids) == len(set(qids)), "Duplicate qids in data/questions.jsonl"

    categories = set()
    answerable_qids = set()
    unanswerable_qids = set()
    for q in questions:
        assert isinstance(q.get("qid"), str) and q["qid"].strip()
        assert isinstance(q.get("query"), str) and q["query"].strip()
        cat = str(q.get("category", "")).lower().replace("-", "_")
        categories.add(cat)
        if cat == "unanswerable":
            unanswerable_qids.add(q["qid"])
        else:
            answerable_qids.add(q["qid"])

    assert "factual" in categories
    assert "multi_page" in categories
    assert "unanswerable" in categories
    assert len(unanswerable_qids) >= 3

    rel_by_qid: dict[str, list[str]] = {}
    for r in relevance:
        qid = r["qid"]
        chunk_id = r["chunk_id"]
        assert qid in set(qids), f"Relevance references unknown qid {qid}"
        assert isinstance(chunk_id, str) and chunk_id.strip()
        rel_by_qid.setdefault(qid, []).append(chunk_id)

    for qid in answerable_qids:
        assert qid in rel_by_qid and len(rel_by_qid[qid]) >= 1, (
            f"Answerable question {qid} has no gold chunks in relevance.jsonl"
        )
    for qid in unanswerable_qids:
        assert qid not in rel_by_qid, (
            f"Unanswerable question {qid} should not have positive gold chunks in relevance.jsonl"
        )

    # Verify gold chunk IDs actually exist in the ingested production corpus
    chunks_path = PROJECT_ROOT / "data" / "chunks.jsonl"
    assert chunks_path.is_file(), "Expected ingested production data/chunks.jsonl to exist"
    chunks = _load_jsonl(chunks_path)
    assert len(chunks) > 0

    chunk_ids = {c["chunk_id"] for c in chunks}
    assert len(chunk_ids) == len(chunks), "Duplicate chunk_id in data/chunks.jsonl"

    missing_gold = [
        (r["qid"], r["chunk_id"])
        for r in relevance
        if r["chunk_id"] not in chunk_ids
    ]
    assert not missing_gold, f"Gold relevance chunk_ids missing from chunks.jsonl: {missing_gold}"


def test_production_chunks_metadata_contract() -> None:
    chunks_path = PROJECT_ROOT / "data" / "chunks.jsonl"
    assert chunks_path.is_file()
    chunks = _load_jsonl(chunks_path)
    assert len(chunks) > 0

    required_str_fields = ("chunk_id", "doc_id", "title", "section", "source_path", "url", "text")
    for c in chunks:
        for field in required_str_fields:
            assert field in c, f"Chunk missing required field {field!r}"
            assert isinstance(c[field], str), f"Chunk field {field!r} must be str"
        assert c["chunk_id"].strip()
        assert c["doc_id"].strip()
        assert c["text"].strip()
        assert "page" in c and (c["page"] is None or isinstance(c["page"], int))
        assert c["url"].startswith("https://handbook.gitlab.com/")


def test_production_chunks_no_degenerate_tiny_or_oversized_chunks() -> None:
    chunks_path = PROJECT_ROOT / "data" / "chunks.jsonl"
    assert chunks_path.is_file()
    chunks = _load_jsonl(chunks_path)
    assert len(chunks) > 0

    enc = tiktoken.get_encoding("cl100k_base")
    tiny_or_heading_only: list[tuple[str, int, str]] = []
    oversized: list[tuple[str, int]] = []

    for c in chunks:
        text = c["text"].strip()
        non_empty_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        # Heading-only check: every line is a markdown heading
        all_headings = all(ln.startswith("#") for ln in non_empty_lines)
        tok_count = len(enc.encode(text))
        if all_headings or tok_count < 20:
            tiny_or_heading_only.append((c["chunk_id"], tok_count, text[:80]))
        if tok_count > 1150:
            oversized.append((c["chunk_id"], tok_count))

    assert not tiny_or_heading_only, (
        f"Found degenerate tiny or heading-only chunks in data/chunks.jsonl: {tiny_or_heading_only[:5]}"
    )
    assert not oversized, (
        f"Found oversized chunks exceeding ~1024-token window ceiling: {oversized[:5]}"
    )
