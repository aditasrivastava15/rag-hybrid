"""Offline retrieval and generation evaluation harness for the GitLab handbook RAG pipeline.

Usage:
    python -m app.evaluate --retrieval-only
    python -m app.evaluate
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.generate import generate_grounded_answer
from app.retrieve import get_retriever, is_chroma_ready, is_corpus_ready
from app.schemas import RetrievalMode

RETRIEVAL_MODES: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")


def load_questions(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Questions file not found: {path}")
    items: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if "qid" not in record or "query" not in record:
                raise ValueError(f"{path}:{line_number} missing qid or query")
            items.append(record)
    return items


def load_relevance(path: Path) -> dict[str, dict[str, float]]:
    if not path.is_file():
        raise FileNotFoundError(f"Relevance file not found: {path}")
    rel_map: dict[str, dict[str, float]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            qid = record.get("qid")
            cid = record.get("chunk_id")
            grade = float(record.get("relevance", 1.0))
            if not qid or not cid:
                raise ValueError(f"{path}:{line_number} missing qid or chunk_id")
            if grade > 0:
                rel_map.setdefault(qid, {})[cid] = grade
    return rel_map


def recall_at_k(retrieved_ids: list[str], gold: dict[str, float], k: int) -> float:
    if not gold:
        return 0.0
    hits = sum(1 for cid in retrieved_ids[:k] if cid in gold)
    return hits / len(gold)


def reciprocal_rank(retrieved_ids: list[str], gold: dict[str, float], k: int | None = None) -> float:
    window = retrieved_ids if k is None else retrieved_ids[:k]
    for rank, cid in enumerate(window, start=1):
        if cid in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], gold: dict[str, float], k: int) -> float:
    if not gold:
        return 0.0
    dcg = 0.0
    for idx, cid in enumerate(retrieved_ids[:k], start=1):
        rel = gold.get(cid, 0.0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(idx + 1.0)
    ideal_rels = sorted(gold.values(), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(idx + 1.0) for idx, rel in enumerate(ideal_rels, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_retrieval(
    questions: list[dict[str, Any]],
    relevance: dict[str, dict[str, float]],
    *,
    settings: Settings | None = None,
    ks: tuple[int, ...] = (5, 10),
    modes: tuple[RetrievalMode, ...] = RETRIEVAL_MODES,
) -> dict[str, Any]:
    cfg = settings or get_settings()
    if not is_corpus_ready(cfg) or not is_chroma_ready(cfg):
        raise RuntimeError(
            "Corpus or Chroma index is not ready. Run `python -m app.ingest` first."
        )

    retriever = get_retriever(cfg)
    max_k = max(ks)
    answerable = [
        q for q in questions
        if q.get("category") != "unanswerable" and bool(relevance.get(q["qid"]))
    ]
    unanswerable = [
        q for q in questions
        if q.get("category") == "unanswerable" or not relevance.get(q["qid"])
    ]

    results_by_mode: dict[str, Any] = {}
    for mode in modes:
        per_question: list[dict[str, Any]] = []
        for q in answerable:
            qid = q["qid"]
            gold = relevance[qid]
            hits = retriever.search(q["query"], mode=mode, top_k=max_k)
            retrieved_ids = [h.chunk_id for h in hits]
            entry: dict[str, Any] = {
                "qid": qid,
                "category": q.get("category", "factual"),
                "split": q.get("split", "reported"),
                "mrr": reciprocal_rank(retrieved_ids, gold, k=max_k),
            }
            for k in ks:
                entry[f"recall@{k}"] = recall_at_k(retrieved_ids, gold, k)
                entry[f"ndcg@{k}"] = ndcg_at_k(retrieved_ids, gold, k)
            per_question.append(entry)

        def aggregate(subset: list[dict[str, Any]]) -> dict[str, float]:
            if not subset:
                return {}
            n = len(subset)
            agg: dict[str, float] = {
                "count": n,
                "mrr": round(sum(r["mrr"] for r in subset) / n, 4),
            }
            for k in ks:
                agg[f"recall@{k}"] = round(sum(r[f"recall@{k}"] for r in subset) / n, 4)
                agg[f"ndcg@{k}"] = round(sum(r[f"ndcg@{k}"] for r in subset) / n, 4)
            return agg

        splits = sorted({r["split"] for r in per_question})
        by_split = {
            split_name: aggregate([r for r in per_question if r["split"] == split_name])
            for split_name in splits
        }
        results_by_mode[mode] = {
            "overall": aggregate(per_question),
            "by_split": by_split,
        }

    return {
        "total_questions": len(questions),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "ks": list(ks),
        "modes": results_by_mode,
    }


def evaluate_generation(
    questions: list[dict[str, Any]],
    relevance: dict[str, dict[str, float]],
    *,
    settings: Settings | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    cfg = settings or get_settings()
    if not cfg.deepseek_api_key:
        return {
            "skipped": True,
            "reason": "DEEPSEEK_API_KEY is not set; skipping generation evaluation.",
        }

    retriever = get_retriever(cfg)
    answerable = [
        q for q in questions
        if q.get("category") != "unanswerable" and bool(relevance.get(q["qid"]))
    ]
    unanswerable = [
        q for q in questions
        if q.get("category") == "unanswerable" or not relevance.get(q["qid"])
    ]

    total_drafted = 0
    total_passed_l1 = 0
    total_passed_l2 = 0
    entailment_scores: list[float] = []
    answerable_answered = 0
    gold_cited_answers = 0

    for q in answerable:
        hits = retriever.search(q["query"], mode="hybrid_rerank", top_k=top_k)
        response, stats = generate_grounded_answer(q["query"], hits, settings=cfg)
        total_drafted += stats.total_claims
        total_passed_l1 += stats.passed_id_quote_check
        total_passed_l2 += stats.passed_entailment_check
        if not response.abstained:
            answerable_answered += 1
            gold = relevance[q["qid"]]
            if any(c.chunk_id in gold for c in response.citations):
                gold_cited_answers += 1
            for citation in response.citations:
                if citation.entailment_score is not None:
                    entailment_scores.append(citation.entailment_score)

    unanswerable_abstained = 0
    for q in unanswerable:
        hits = retriever.search(q["query"], mode="hybrid_rerank", top_k=top_k)
        response, _stats = generate_grounded_answer(q["query"], hits, settings=cfg)
        if response.abstained:
            unanswerable_abstained += 1

    citation_accuracy = (total_passed_l2 / total_drafted) if total_drafted > 0 else 0.0
    faithfulness = (
        sum(entailment_scores) / len(entailment_scores) if entailment_scores else 0.0
    )
    abstention_rate = (
        unanswerable_abstained / len(unanswerable) if unanswerable else 0.0
    )

    return {
        "skipped": False,
        "answerable_evaluated": len(answerable),
        "answerable_answered": answerable_answered,
        "gold_citation_hit_rate": round(
            gold_cited_answers / len(answerable) if answerable else 0.0, 4
        ),
        "total_drafted_claims": total_drafted,
        "passed_id_quote_check": total_passed_l1,
        "passed_entailment_check": total_passed_l2,
        "citation_accuracy": round(citation_accuracy, 4),
        "faithfulness": round(faithfulness, 4),
        "unanswerable_evaluated": len(unanswerable),
        "unanswerable_abstained": unanswerable_abstained,
        "unanswerable_abstention_rate": round(abstention_rate, 4),
    }


def _format_table(report: dict[str, Any]) -> str:
    retrieval = report["retrieval"]
    ks = retrieval["ks"]
    lines = [
        f"Evaluation Summary ({retrieval['total_questions']} questions: "
        f"{retrieval['answerable_questions']} answerable, "
        f"{retrieval['unanswerable_questions']} unanswerable)",
        "",
    ]

    header_cols = ["Mode"]
    for k in ks:
        header_cols.append(f"Recall@{k}")
    header_cols.append("MRR")
    for k in ks:
        header_cols.append(f"nDCG@{k}")

    header = " | ".join(f"{col:<14}" for col in header_cols)
    lines.append(header)
    lines.append("-" * len(header))

    for mode in RETRIEVAL_MODES:
        overall = retrieval["modes"][mode]["overall"]
        row = [f"{mode:<14}"]
        for k in ks:
            row.append(f"{overall.get(f'recall@{k}', 0.0):<14.4f}")
        row.append(f"{overall.get('mrr', 0.0):<14.4f}")
        for k in ks:
            row.append(f"{overall.get(f'ndcg@{k}', 0.0):<14.4f}")
        lines.append(" | ".join(row))

    # Print reported split if present
    sample_splits = retrieval["modes"][RETRIEVAL_MODES[0]].get("by_split", {})
    if "reported" in sample_splits and len(sample_splits) > 1:
        lines.append("")
        lines.append("Reported Split Only:")
        lines.append(header)
        lines.append("-" * len(header))
        for mode in RETRIEVAL_MODES:
            rep = retrieval["modes"][mode]["by_split"].get("reported", {})
            row = [f"{mode:<14}"]
            for k in ks:
                row.append(f"{rep.get(f'recall@{k}', 0.0):<14.4f}")
            row.append(f"{rep.get('mrr', 0.0):<14.4f}")
            for k in ks:
                row.append(f"{rep.get(f'ndcg@{k}', 0.0):<14.4f}")
            lines.append(" | ".join(row))

    generation = report.get("generation")
    if generation is not None:
        lines.append("")
        if generation.get("skipped"):
            lines.append(f"Generation Evaluation: SKIPPED ({generation['reason']})")
        else:
            lines.append("Generation Evaluation:")
            lines.append(f"  Faithfulness (mean NLI score):  {generation['faithfulness']:.4f}")
            lines.append(f"  Citation accuracy (verified):   {generation['citation_accuracy']:.4f}")
            lines.append(f"  Gold citation hit rate:         {generation['gold_citation_hit_rate']:.4f}")
            lines.append(
                f"  Unanswerable abstention rate:   {generation['unanswerable_abstention_rate']:.4f} "
                f"({generation['unanswerable_abstained']}/{generation['unanswerable_evaluated']})"
            )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and grounded generation.")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Evaluate only bm25, dense, hybrid, and hybrid_rerank without calling DeepSeek.",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Path to questions.jsonl (defaults to data/questions.jsonl).",
    )
    parser.add_argument(
        "--relevance",
        type=Path,
        default=None,
        help="Path to relevance.jsonl (defaults to data/relevance.jsonl).",
    )
    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[5, 10],
        help="Cutoff values for Recall@K and nDCG@K (default: 5 10).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print full JSON report instead of formatted summary table.",
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    questions_path = args.questions or (settings.data_dir / "questions.jsonl")
    relevance_path = args.relevance or (settings.data_dir / "relevance.jsonl")

    questions = load_questions(questions_path)
    relevance = load_relevance(relevance_path)

    report: dict[str, Any] = {
        "retrieval": evaluate_retrieval(
            questions,
            relevance,
            settings=settings,
            ks=tuple(args.ks),
        )
    }
    if not args.retrieval_only:
        report["generation"] = evaluate_generation(
            questions,
            relevance,
            settings=settings,
            top_k=settings.top_k_rerank,
        )

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_table(report))


if __name__ == "__main__":
    main()
