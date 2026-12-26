"""Grounded answer generation with DeepSeek and two-layer citation verification."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable

import torch

if not hasattr(torch.jit, "script"):
    # PyTorch 2.16 removed torch.jit.script, which transformers' deberta_v2 still references.
    torch.jit.script = lambda fn=None, *args, **kwargs: (
        fn if fn is not None else (lambda f: f)
    )

from openai import OpenAI
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import Settings, get_settings, select_torch_device
from app.schemas import Citation, QueryResponse, SearchHit

REFUSAL_MESSAGE = (
    "I cannot answer this question because the retrieved GitLab handbook "
    "passages do not provide sufficient verified evidence."
)

DEFAULT_ENTAILMENT_THRESHOLD = 0.50

_NLI_CACHE: dict[str, "NLIEntailmentChecker"] = {}
_WS_RE = re.compile(r"\s+")


class DeepSeekNotConfiguredError(RuntimeError):
    """Raised when DEEPSEEK_API_KEY is missing for DeepSeek generation."""


@dataclass(frozen=True)
class DraftClaim:
    statement: str
    chunk_id: str
    quote: str


@dataclass(frozen=True)
class VerifiedClaim:
    statement: str
    citation: Citation


@dataclass(frozen=True)
class VerificationStats:
    total_claims: int
    passed_id_quote_check: int
    passed_entailment_check: int


def _normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def check_citation_id_and_quote(
    claim: DraftClaim,
    context_by_id: dict[str, SearchHit],
) -> tuple[bool, SearchHit | None, str]:
    """Layer 1 check: chunk_id must be in top-k context and quote must appear verbatim in it."""
    if not claim.statement or not claim.statement.strip():
        return False, None, ""
    hit = context_by_id.get(claim.chunk_id)
    if hit is None:
        return False, None, ""
    quote = claim.quote.strip()
    if len(quote) < 3:
        return False, None, ""
    if quote in hit.text:
        return True, hit, quote
    norm_quote = _normalize_ws(quote)
    norm_text = _normalize_ws(hit.text)
    if norm_quote and norm_quote in norm_text:
        return True, hit, quote
    return False, None, ""


def _extract_premise_window(chunk_text: str, quote: str, max_chars: int = 1600) -> str:
    """Keep the cited quote and surrounding context inside the NLI model's token budget."""
    if len(chunk_text) <= max_chars:
        return chunk_text
    pos = chunk_text.find(quote)
    if pos == -1:
        norm_text = _normalize_ws(chunk_text)
        norm_quote = _normalize_ws(quote)
        pos = norm_text.find(norm_quote)
        if pos == -1:
            return chunk_text[:max_chars]
        half = max(0, (max_chars - len(norm_quote)) // 2)
        start = max(0, pos - half)
        end = min(len(norm_text), start + max_chars)
        return norm_text[start:end]

    half = max(0, (max_chars - len(quote)) // 2)
    start = max(0, pos - half)
    end = min(len(chunk_text), start + max_chars)
    return chunk_text[start:end]


class NLIEntailmentChecker:
    """Layer 2 check: local NLI cross-encoder verifying that the cited passage entails the claim."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.device = select_torch_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.entailment_idx, self.contradiction_idx = self._resolve_label_indices()

    def _resolve_label_indices(self) -> tuple[int, int | None]:
        id2label = getattr(self.model.config, "id2label", None) or {}
        entail_idx: int | None = None
        contra_idx: int | None = None
        for idx, label in id2label.items():
            lower = str(label).lower()
            if "entail" in lower:
                entail_idx = int(idx)
            elif "contra" in lower:
                contra_idx = int(idx)
        if entail_idx is None:
            # Standard DeBERTa MNLI fallback: 0=contradiction, 1=entailment, 2=neutral
            entail_idx = 1
            contra_idx = 0
        return entail_idx, contra_idx

    def score_entailment(self, premise: str, hypothesis: str) -> tuple[float, float]:
        """Return (entailment_prob, contradiction_prob) in [0, 1]."""
        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1)
        entail_prob = float(probs[self.entailment_idx].item())
        contra_prob = (
            float(probs[self.contradiction_idx].item())
            if self.contradiction_idx is not None
            else 0.0
        )
        return entail_prob, contra_prob


def get_nli_checker(model_name: str) -> NLIEntailmentChecker:
    checker = _NLI_CACHE.get(model_name)
    if checker is None:
        checker = NLIEntailmentChecker(model_name)
        _NLI_CACHE[model_name] = checker
    return checker


def verify_claims(
    claims: list[DraftClaim],
    context_hits: list[SearchHit],
    *,
    nli_checker: NLIEntailmentChecker | None = None,
    nli_model_name: str | None = None,
    entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
) -> tuple[list[VerifiedClaim], VerificationStats]:
    """Run two-layer verification (ID+quote, then local NLI entailment), dropping failed claims."""
    context_by_id = {hit.chunk_id: hit for hit in context_hits}
    passed_l1: list[tuple[DraftClaim, SearchHit, str]] = []

    for claim in claims:
        ok, hit, quote = check_citation_id_and_quote(claim, context_by_id)
        if ok and hit is not None:
            passed_l1.append((claim, hit, quote))

    verified: list[VerifiedClaim] = []
    if passed_l1:
        checker = nli_checker or get_nli_checker(nli_model_name or get_settings().nli_model)
        for claim, hit, quote in passed_l1:
            premise = _extract_premise_window(hit.text, quote)
            entail_prob, contra_prob = checker.score_entailment(premise, claim.statement.strip())
            if entail_prob >= entailment_threshold and entail_prob > contra_prob:
                citation = Citation(
                    chunk_id=hit.chunk_id,
                    doc_id=hit.doc_id,
                    title=hit.title,
                    section=hit.section,
                    page=hit.page,
                    url=hit.url,
                    quote=quote,
                    entailment_score=round(entail_prob, 4),
                )
                verified.append(
                    VerifiedClaim(
                        statement=claim.statement.strip(),
                        citation=citation,
                    )
                )

    stats = VerificationStats(
        total_claims=len(claims),
        passed_id_quote_check=len(passed_l1),
        passed_entailment_check=len(verified),
    )
    return verified, stats


def build_grounded_prompt(query: str, context_hits: list[SearchHit]) -> tuple[str, str]:
    system_prompt = (
        "You are a strict grounded question-answering assistant for GitLab's public handbook. "
        "Answer ONLY using the provided handbook passages. Never use outside knowledge or guess. "
        "Return a JSON object with this exact shape:\n"
        '{"abstain": boolean, "claims": [{"statement": string, "chunk_id": string, "quote": string}]}\n'
        "Rules:\n"
        "1. If the provided passages do not directly answer the question, return "
        '{"abstain": true, "claims": []}.\n'
        "2. Otherwise set \"abstain\": false and write 1 to 5 concise, atomic factual statements.\n"
        "3. Every claim MUST cite one chunk_id from the provided context blocks.\n"
        "4. Every quote MUST be an exact, verbatim substring copied directly from that chunk's text "
        "that directly supports the statement.\n"
        "5. Do not include inline bracket tags inside \"statement\"; put the citation in chunk_id and quote."
    )

    blocks: list[str] = []
    for hit in context_hits:
        blocks.append(
            f"[{hit.chunk_id}]\n"
            f"Title: {hit.title}\n"
            f"Section: {hit.section}\n"
            f"URL: {hit.url}\n"
            f"Content:\n{hit.text}"
        )
    context_text = "\n\n---\n\n".join(blocks)
    user_prompt = f"Question:\n{query}\n\nHandbook Passages:\n\n{context_text}"
    return system_prompt, user_prompt


def draft_claims_with_deepseek(
    query: str,
    context_hits: list[SearchHit],
    settings: Settings,
) -> tuple[bool, list[DraftClaim]]:
    """Call DeepSeek (OpenAI-compatible API) to draft grounded claim + citation pairs."""
    if not settings.deepseek_api_key:
        raise DeepSeekNotConfiguredError(
            "DEEPSEEK_API_KEY is not configured. Set DEEPSEEK_API_KEY in your environment "
            "or .env file to enable grounded answer generation."
        )

    system_prompt, user_prompt = build_grounded_prompt(query, context_hits)
    client = OpenAI(
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
    )
    completion = client.chat.completions.create(
        model=settings.deepseek_model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw_content = (completion.choices[0].message.content or "").strip()
    if not raw_content:
        return True, []

    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError:
        return True, []

    if not isinstance(payload, dict) or payload.get("abstain") is True:
        return True, []

    raw_claims = payload.get("claims")
    if not isinstance(raw_claims, list):
        return True, []

    claims: list[DraftClaim] = []
    for item in raw_claims:
        if not isinstance(item, dict):
            continue
        statement = str(item.get("statement") or "").strip()
        chunk_id = str(item.get("chunk_id") or "").strip()
        quote = str(item.get("quote") or "").strip()
        if statement:
            claims.append(DraftClaim(statement=statement, chunk_id=chunk_id, quote=quote))
    return False, claims


DraftFn = Callable[[str, list[SearchHit], Settings], tuple[bool, list[DraftClaim]]]


def generate_grounded_answer(
    query: str,
    context_hits: list[SearchHit],
    *,
    settings: Settings | None = None,
    nli_checker: NLIEntailmentChecker | None = None,
    draft_fn: DraftFn | None = None,
    entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
) -> tuple[QueryResponse, VerificationStats]:
    """Generate a grounded answer, verify all citations, and abstain if nothing survives."""
    cfg = settings or get_settings()
    retrieved_ids = [hit.chunk_id for hit in context_hits]

    if not context_hits:
        empty_stats = VerificationStats(0, 0, 0)
        return (
            QueryResponse(
                query=query,
                answer=REFUSAL_MESSAGE,
                abstained=True,
                citations=[],
                retrieved_chunk_ids=retrieved_ids,
            ),
            empty_stats,
        )

    drafter = draft_fn or draft_claims_with_deepseek
    llm_abstained, draft_claims = drafter(query, context_hits, cfg)
    if llm_abstained or not draft_claims:
        empty_stats = VerificationStats(len(draft_claims), 0, 0)
        return (
            QueryResponse(
                query=query,
                answer=REFUSAL_MESSAGE,
                abstained=True,
                citations=[],
                retrieved_chunk_ids=retrieved_ids,
            ),
            empty_stats,
        )

    verified, stats = verify_claims(
        draft_claims,
        context_hits,
        nli_checker=nli_checker,
        nli_model_name=cfg.nli_model,
        entailment_threshold=entailment_threshold,
    )
    if not verified:
        return (
            QueryResponse(
                query=query,
                answer=REFUSAL_MESSAGE,
                abstained=True,
                citations=[],
                retrieved_chunk_ids=retrieved_ids,
            ),
            stats,
        )

    answer = " ".join(v.statement for v in verified)
    citations = [v.citation for v in verified]
    return (
        QueryResponse(
            query=query,
            answer=answer,
            abstained=False,
            citations=citations,
            retrieved_chunk_ids=retrieved_ids,
        ),
        stats,
    )
