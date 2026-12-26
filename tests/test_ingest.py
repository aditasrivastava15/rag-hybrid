from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import httpx
import tiktoken

from tests.conftest import PROJECT_ROOT, PYTHON_BIN, base_env, start_uvicorn, stop_uvicorn


def _run_ingest(args: list[str], out_dir: Path) -> subprocess.CompletedProcess[str]:
    env = base_env(
        {
            "DATA_DIR": str(out_dir),
            "RAW_DIR": str(out_dir / "raw"),
            "CHROMA_DIR": str(out_dir / "chroma"),
            "CHUNKS_PATH": str(out_dir / "chunks.jsonl"),
        }
    )
    return subprocess.run(
        [PYTHON_BIN, "-m", "app.ingest", *args],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _make_long_section_md() -> str:
    # ~1400 tokens in a single section to trigger 512-1024 token windowing with overlap.
    paragraphs = []
    for i in range(1, 36):
        paragraphs.append(
            f"Paragraph {i}: During remote onboarding at Acme Handbook Corp, every new engineer "
            f"completes security orientation milestone number {i}, verifies hardware encryption key "
            f"escrow, confirms two-factor authenticator recovery codes, and records progress in the "
            f"shared onboarding checklist before requesting production environment credentials."
        )
    return (
        "---\n"
        'title: "Remote Onboarding Guide"\n'
        "---\n\n"
        "# Remote Onboarding Guide\n\n"
        "## Detailed Security Orientation\n\n"
        + "\n\n".join(paragraphs)
        + "\n"
    )


def _make_multi_heading_md(extra_policy: str = "") -> str:
    body = (
        "---\n"
        'title: "Expense Policy"\n'
        "---\n\n"
        "# Expense Policy\n\n"
        "## Meals and Lodging\n\n"
        "Team members traveling on company business may expense up to $75 per day for meals. "
        "Alcohol should not be expensed unless part of an approved team dinner.\n\n"
        "## Home Office Equipment\n\n"
        "New hires receive a one-time $1,200 workstation stipend for ergonomic chairs, desks, "
        "and external monitors. Receipts must be submitted within 30 days.\n"
    )
    if extra_policy:
        body += f"\n## Addendum\n\n{extra_policy}\n"
    return body


def test_local_dir_ingest_sha256_skip_and_incremental_update(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out_data"
    src_dir.mkdir()

    expenses_md = src_dir / "expenses.md"
    onboarding_md = src_dir / "onboarding.md"
    # Non-markdown files should be ignored in v1 (Section 7: no PDF/HTML parsers)
    ignored_txt = src_dir / "notes.txt"
    ignored_html = src_dir / "page.html"
    ignored_pdf = src_dir / "manual.pdf"

    expenses_md.write_text(_make_multi_heading_md(), encoding="utf-8")
    onboarding_md.write_text(_make_long_section_md(), encoding="utf-8")
    ignored_txt.write_text("Plain text file that must be ignored.", encoding="utf-8")
    ignored_html.write_text("<html><body>HTML that must be ignored.</body></html>", encoding="utf-8")
    ignored_pdf.write_bytes(b"%PDF-1.4 fake pdf bytes")

    # 1. Initial offline ingest via --local-dir
    res1 = _run_ingest(["--local-dir", str(src_dir), "--data-dir", str(out_dir)], out_dir)
    assert res1.returncode == 0, f"Initial ingest failed:\nSTDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}"

    manifest_path = out_dir / "manifest.json"
    chunks_path = out_dir / "chunks.jsonl"
    chroma_dir = out_dir / "chroma"

    assert manifest_path.is_file(), "Expected manifest.json after ingest"
    assert chunks_path.is_file(), "Expected chunks.jsonl after ingest"
    assert chroma_dir.is_dir() and any(chroma_dir.iterdir()), "Expected populated chroma/ directory"

    manifest1 = json.loads(manifest_path.read_text(encoding="utf-8"))
    exp_sha = hashlib.sha256(expenses_md.read_bytes()).hexdigest()
    onb_sha = hashlib.sha256(onboarding_md.read_bytes()).hexdigest()

    # Check manifest contains SHA-256 hashes for both markdown files and ignores non-markdown files
    manifest_text = json.dumps(manifest1)
    assert exp_sha in manifest_text, "expenses.md SHA-256 missing from manifest.json"
    assert onb_sha in manifest_text, "onboarding.md SHA-256 missing from manifest.json"
    for non_md in ("notes.txt", "page.html", "manual.pdf"):
        assert non_md not in manifest_text, f"Non-markdown file {non_md} should be ignored"

    chunks1 = _load_jsonl(chunks_path)
    assert len(chunks1) >= 3, "Expected multiple chunks across headings and long-section windows"

    # Check required chunk metadata fields (Section 3)
    seen_ids: set[str] = set()
    for c in chunks1:
        for field in ("chunk_id", "doc_id", "title", "section", "source_path", "url", "text"):
            assert field in c and isinstance(c[field], str), f"Missing/invalid field {field}: {c}"
        assert "page" in c and (c["page"] is None or isinstance(c["page"], int))
        assert c["chunk_id"] not in seen_ids, f"Duplicate chunk_id: {c['chunk_id']}"
        seen_ids.add(c["chunk_id"])
        assert not any(c["source_path"].endswith(ext) for ext in (".txt", ".html", ".pdf"))

    # Check long section was split into overlapping windows within ~1024-token ceiling
    onb_chunks = [c for c in chunks1 if "onboarding" in c["source_path"].lower()]
    assert len(onb_chunks) >= 2, f"Expected long onboarding section to split into >=2 windows, got {len(onb_chunks)}"
    enc = tiktoken.get_encoding("cl100k_base")
    for oc in onb_chunks:
        tok_count = len(enc.encode(oc["text"]))
        assert tok_count <= 1150, f"Chunk exceeds ~1024-token window ceiling: {tok_count} tokens"

    # Verify consecutive windows of the long section overlap
    overlap_found = False
    for a, b in zip(onb_chunks, onb_chunks[1:]):
        a_words = set(a["text"].split())
        b_words = set(b["text"].split())
        # Check for actual shared substring (e.g., at least one shared Paragraph marker)
        for p_num in range(1, 36):
            marker = f"Paragraph {p_num}:"
            if marker in a["text"] and marker in b["text"]:
                overlap_found = True
                break
        if overlap_found or len(a_words & b_words) >= 25:
            overlap_found = True
            break
    assert overlap_found, "Expected overlapping content between consecutive long-section chunk windows"

    # 2. Second run with unchanged files must skip all files via SHA-256
    chunks_before = chunks_path.read_text(encoding="utf-8")
    res2 = _run_ingest(["--local-dir", str(src_dir), "--data-dir", str(out_dir)], out_dir)
    assert res2.returncode == 0, f"Second ingest failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}"
    chunks_after_skip = chunks_path.read_text(encoding="utf-8")
    assert chunks_after_skip == chunks_before, "Unchanged ingest run should preserve identical chunks.jsonl"
    combined_out2 = (res2.stdout + res2.stderr).lower()
    assert "skip" in combined_out2 or "unchanged" in combined_out2, (
        f"Expected skip/unchanged indication on second run, got:\n{res2.stdout}\n{res2.stderr}"
    )

    # 3. Modify one file -> only changed file re-ingested; unchanged file skipped & preserved
    unique_phrase = "Zephyr quantum bicycle voucher limit is $412 per quarter."
    expenses_md.write_text(_make_multi_heading_md(extra_policy=unique_phrase), encoding="utf-8")
    new_exp_sha = hashlib.sha256(expenses_md.read_bytes()).hexdigest()
    assert new_exp_sha != exp_sha

    res3 = _run_ingest(["--local-dir", str(src_dir), "--data-dir", str(out_dir)], out_dir)
    assert res3.returncode == 0, f"Incremental ingest failed:\nSTDOUT:\n{res3.stdout}\nSTDERR:\n{res3.stderr}"

    manifest3 = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest3_text = json.dumps(manifest3)
    assert new_exp_sha in manifest3_text, "Updated SHA-256 for modified expenses.md missing from manifest.json"
    assert onb_sha in manifest3_text, "Unchanged onboarding.md SHA-256 should remain in manifest.json"

    chunks3 = _load_jsonl(chunks_path)
    assert any(unique_phrase in c["text"] for c in chunks3), (
        "Updated text from modified expenses.md missing from chunks.jsonl"
    )
    onb_chunks3 = [c for c in chunks3 if "onboarding" in c["source_path"].lower()]
    assert [c["chunk_id"] for c in onb_chunks3] == [c["chunk_id"] for c in onb_chunks], (
        "Unchanged onboarding.md chunks should be preserved across incremental re-ingest"
    )

    # 4. Verify updated isolated corpus is searchable across BOTH BM25 and dense Chroma indexes
    proc, url = start_uvicorn(
        extra_env={
            "DATA_DIR": str(out_dir),
            "RAW_DIR": str(out_dir / "raw"),
            "CHROMA_DIR": str(out_dir / "chroma"),
            "CHUNKS_PATH": str(out_dir / "chunks.jsonl"),
        }
    )
    try:
        for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
            r = httpx.post(
                f"{url}/search",
                json={"query": "Zephyr quantum bicycle voucher limit", "mode": mode, "top_k": 3},
                timeout=30.0,
            )
            assert r.status_code == 200, f"Search mode {mode} failed: {r.status_code} {r.text}"
            hits = r.json()["hits"]
            assert any("Zephyr quantum bicycle voucher" in h["text"] for h in hits), (
                f"Modified chunk not found via {mode} search after incremental ingest"
            )
    finally:
        stop_uvicorn(proc)


def test_local_dir_nonexistent_path_fails_cleanly(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    out_dir = tmp_path / "out_data"
    res = _run_ingest(["--local-dir", str(missing), "--data-dir", str(out_dir)], out_dir)
    assert res.returncode != 0, "Expected non-zero exit code for non-existent --local-dir"
    assert (res.stdout + res.stderr).strip(), "Expected a clear error message on stderr/stdout"


def test_local_dir_empty_directory_handles_cleanly(tmp_path: Path) -> None:
    empty_src = tmp_path / "empty_src"
    empty_src.mkdir()
    out_dir = tmp_path / "out_data"
    res = _run_ingest(["--local-dir", str(empty_src), "--data-dir", str(out_dir)], out_dir)
    combined = (res.stdout + res.stderr).strip()
    assert res.returncode != 0, "Expected non-zero exit when --local-dir has no markdown files"
    assert combined, "Expected a clear error message when --local-dir has no markdown files"
    assert not (out_dir / "chunks.jsonl").exists(), "Should not write chunks.jsonl for empty --local-dir"


def test_local_dir_consecutive_empty_headings_do_not_create_tiny_heading_chunks(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_headings"
    out_dir = tmp_path / "out_headings"
    src_dir.mkdir()

    md = src_dir / "policy.md"
    md.write_text(
        "---\n"
        'title: "Travel Guidelines"\n'
        "---\n\n"
        "# Travel Guidelines\n\n"
        "## Booking\n\n"
        "### Domestic Flights\n\n"
        "Team members should book domestic flights at least 14 days in advance using Navan "
        "to secure reasonable fares and ensure manager visibility on upcoming travel plans.\n\n"
        "## Empty Trailing Section\n\n"
        "### Receipts\n\n"
        "Submit itemized receipts for all travel expenses within 30 calendar days of trip completion.\n",
        encoding="utf-8",
    )

    res = _run_ingest(["--local-dir", str(src_dir), "--data-dir", str(out_dir)], out_dir)
    assert res.returncode == 0, f"Ingest failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    chunks = _load_jsonl(out_dir / "chunks.jsonl")
    assert len(chunks) >= 1
    enc = tiktoken.get_encoding("cl100k_base")
    for c in chunks:
        lines = [ln.strip() for ln in c["text"].splitlines() if ln.strip()]
        assert not all(ln.startswith("#") for ln in lines), f"Degenerate heading-only chunk: {c}"
        assert len(enc.encode(c["text"])) >= 15, f"Degenerate tiny chunk: {c}"
