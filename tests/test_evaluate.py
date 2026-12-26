from __future__ import annotations

import json
import subprocess
from pathlib import Path

from tests.conftest import PROJECT_ROOT, PYTHON_BIN, base_env


def _run_evaluate(
    args: list[str], extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PYTHON_BIN, "-m", "app.evaluate", *args],
        cwd=str(PROJECT_ROOT),
        env=base_env(extra_env),
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_evaluate_retrieval_only_formatted_output() -> None:
    res = _run_evaluate(["--retrieval-only"])
    assert res.returncode == 0, f"evaluate --retrieval-only failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    out = res.stdout
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        assert mode in out, f"Expected retriever {mode!r} in evaluation output:\n{out}"
    low = out.lower()
    assert "recall" in low, f"Expected Recall@K metric in output:\n{out}"
    assert "mrr" in low, f"Expected MRR metric in output:\n{out}"
    assert "ndcg" in low, f"Expected nDCG@K metric in output:\n{out}"


def test_evaluate_retrieval_only_json_metrics_bounded() -> None:
    res = _run_evaluate(["--retrieval-only", "--json"])
    assert res.returncode == 0, f"evaluate --retrieval-only --json failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    report = json.loads(res.stdout)
    assert isinstance(report, dict)

    # Locate the per-mode retrieval metrics mapping (DESIGN.md does not fix JSON nesting)
    retrieval_section = report.get("retrieval", report)
    assert isinstance(retrieval_section, dict)
    modes_section = retrieval_section.get("modes", retrieval_section)
    assert isinstance(modes_section, dict)

    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        assert mode in modes_section, f"Mode {mode!r} missing from JSON report keys: {list(modes_section.keys())}"
        metrics = modes_section[mode]
        assert isinstance(metrics, dict) and metrics, f"Empty metrics for mode {mode!r}"

        # Collect numeric metrics across flat or nested split structures
        numeric_values: dict[str, float] = {}

        def _collect(obj: object, prefix: str = "") -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    _collect(v, f"{prefix}.{k}" if prefix else str(k))
            elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
                numeric_values[prefix.lower()] = float(obj)

        _collect(metrics)
        assert any("recall" in k for k in numeric_values), f"No recall metric for {mode}: {numeric_values}"
        assert any("mrr" in k for k in numeric_values), f"No MRR metric for {mode}: {numeric_values}"
        assert any("ndcg" in k for k in numeric_values), f"No nDCG metric for {mode}: {numeric_values}"

        for k, v in numeric_values.items():
            if any(tok in k for tok in ("recall", "mrr", "ndcg")):
                assert 0.0 <= v <= 1.0, f"Metric {mode}.{k} out of [0, 1]: {v}"

        # Sanity check: real retrieval on the handbook slice should achieve > 0 MRR
        mrr_vals = [v for k, v in numeric_values.items() if "mrr" in k]
        assert any(v > 0.0 for v in mrr_vals), f"Expected non-zero MRR for {mode}, got {mrr_vals}"


def test_evaluate_retrieval_only_fails_cleanly_without_corpus(tmp_path: Path) -> None:
    empty = tmp_path / "empty_data"
    empty.mkdir()
    res = _run_evaluate(
        ["--retrieval-only"],
        extra_env={
            "DATA_DIR": str(empty),
            "RAW_DIR": str(empty / "raw"),
            "CHROMA_DIR": str(empty / "chroma"),
            "CHUNKS_PATH": str(empty / "chunks.jsonl"),
        },
    )
    assert res.returncode != 0, "Expected non-zero exit when corpus/index is missing"
    assert (res.stdout + res.stderr).strip(), "Expected a clear error message when corpus/index is missing"


def test_evaluate_full_without_openai_key_handles_gracefully() -> None:
    res = _run_evaluate([])
    combined = res.stdout + res.stderr
    assert "Traceback (most recent call last):" not in combined, (
        f"Full evaluate without OPENAI_API_KEY should not crash with unhandled traceback:\n{combined}"
    )
    # Per DESIGN.md Section 8: runs generation metrics when OPENAI_API_KEY is set.
    # Without OPENAI_API_KEY, either skips generation cleanly (exit 0 with message) or exits non-zero with clear message.
    assert "openai" in combined.lower() or "api_key" in combined.lower() or "api key" in combined.lower(), (
        f"Expected clear mention of OPENAI_API_KEY when running full evaluate without key:\n{combined}"
    )
