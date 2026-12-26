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
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_ATTR_RE = re.compile(r"\{[^{}]*\}")
_MD_HEADING_PREFIX_RE = re.compile(r"^\s*#{1,6}\s+")
_MD_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")
_MD_BOLD_ITALIC_RE = re.compile(r"\*{1,3}([^*]+)\*{1,3}")
_MD_UNDER_EMPH_RE = re.compile(r"(?<!\w)_{1,3}([^_]+)_{1,3}(?!\w)")
_MAX_PREMISE_CHARS = 750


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


def _clean_for_nli(text: str) -> str:
    """Strip noisy markdown syntax for NLI while preserving identifiers like a_XYZ-internal."""
    cleaned = _MD_LINK_RE.sub(r"\1", text)
    cleaned = _MD_ATTR_RE.sub("", cleaned)
    parts: list[str] = []
    for raw in cleaned.splitlines():
        line = raw.strip()
        if not line:
            continue
        line = _MD_HEADING_PREFIX_RE.sub("", line)
        line = _MD_BULLET_PREFIX_RE.sub("", line)
        line = line.replace("`", "")
        line = _MD_BOLD_ITALIC_RE.sub(r"\1", line)
        line = _MD_UNDER_EMPH_RE.sub(r"\1", line)
        line = _normalize_ws(line)
        if line:
            parts.append(line)
    return " ".join(parts)


def _locate_quote_span(chunk_text: str, quote: str) -> tuple[int, int] | None:
    """Find the character span of a Layer-1-verified quote inside chunk_text."""
    if not chunk_text or not quote.strip():
        return None
    pos = chunk_text.find(quote)
    if pos != -1:
        return pos, pos + len(quote)
    tokens = quote.split()
    if not tokens:
        return None
    pattern = re.compile(r"\s+".join(re.escape(tok) for tok in tokens))
    match = pattern.search(chunk_text)
    if match is not None:
        return match.start(), match.end()
    return None


def _build_nli_premises(
    chunk_text: str,
    quote: str,
    *,
    title: str = "",
    section: str = "",
    max_chars: int = _MAX_PREMISE_CHARS,
) -> list[str]:
    """Build compact, sentence-level NLI premises anchored on the verified quote.

    Short MNLI-style premises prevent cross-encoder/nli-deberta-v3-small from
    collapsing to neutral on long multi-bullet markdown chunks, while tight
    local context (heading, document title, parent lead-in line, or immediately
    preceding line in the same section) supplies subjects omitted by short
    bullet quotes.
    """
    clean_quote = _clean_for_nli(quote)
    candidates: list[str] = []

    def add_candidate(text: str) -> None:
        normalized = _normalize_ws(text)
        if normalized and len(normalized) <= max_chars and normalized not in candidates:
            candidates.append(normalized)

    if clean_quote:
        add_candidate(clean_quote[:max_chars])

    span = _locate_quote_span(chunk_text, quote)
    if span is None:
        return candidates

    start_pos, end_pos = span
    lines = chunk_text.splitlines()
    if not lines:
        return candidates
    quote_start_line = min(len(lines) - 1, chunk_text[:start_pos].count("\n"))
    quote_end_line = min(len(lines) - 1, chunk_text[:end_pos].count("\n"))

    quote_line = lines[quote_start_line]
    quote_indent = len(quote_line) - len(quote_line.lstrip(" "))
    is_bullet = bool(_MD_BULLET_PREFIX_RE.match(quote_line))

    nearest_heading: str | None = None
    parent_lines: list[str] = []
    prev_non_empty: str | None = None
    min_indent_seen = quote_indent
    collecting_parents = True

    for idx in range(quote_start_line - 1, -1, -1):
        line = lines[idx]
        stripped = line.strip()
        if not stripped:
            continue
        if _MD_HEADING_PREFIX_RE.match(line):
            nearest_heading = _clean_for_nli(line)
            break
        cleaned_line = _clean_for_nli(line)
        if prev_non_empty is None and cleaned_line:
            prev_non_empty = cleaned_line
        if collecting_parents:
            line_indent = len(line) - len(line.lstrip(" "))
            line_is_bullet = bool(_MD_BULLET_PREFIX_RE.match(line))
            if is_bullet and line_indent < min_indent_seen and cleaned_line:
                parent_lines.append(cleaned_line)
                min_indent_seen = line_indent
            elif not line_is_bullet and stripped.endswith(":") and cleaned_line:
                parent_lines.append(cleaned_line)
                collecting_parents = False

    parent_lines.reverse()

    # Expand a partial-line quote to its full containing line(s) when compact.
    full_quote_block = _clean_for_nli("\n".join(lines[quote_start_line : quote_end_line + 1]))
    base_quote = (
        full_quote_block
        if (
            clean_quote
            and len(clean_quote) < len(full_quote_block) <= max_chars - 120
            and clean_quote in full_quote_block
        )
        else clean_quote
    )
    add_candidate(base_quote)

    # Tight parent/lead-in + quote (handles nested bullets like "Domestic: At least 14 days").
    if parent_lines:
        add_candidate(" ".join(parent_lines + [base_quote]))

    # Heading / title prefix + parent lead-in + quote (supplies topic & organization subject).
    heading_label = nearest_heading
    if not heading_label and section:
        leaf = section.split("/")[0].split(">")[-1].strip()
        heading_label = _clean_for_nli(leaf)

    clean_title = _clean_for_nli(title) if title else ""
    header_parts = [p for p in (clean_title, heading_label) if p]
    header_prefix = f"{' — '.join(header_parts)}:" if header_parts else ""

    if heading_label:
        with_parents = " ".join([f"{heading_label}:"] + parent_lines + [base_quote])
        if len(with_parents) <= max_chars:
            add_candidate(with_parents)
        else:
            add_candidate(f"{heading_label}: {base_quote}")
    if header_prefix:
        with_parents = " ".join([header_prefix] + parent_lines + [base_quote])
        if len(with_parents) <= max_chars:
            add_candidate(with_parents)
        else:
            add_candidate(f"{header_prefix} {base_quote}")

    # Immediately preceding non-empty line in the same section + quote (when compact).
    if prev_non_empty and prev_non_empty not in parent_lines:
        prefix = [f"{heading_label}:"] if heading_label else []
        add_candidate(" ".join(prefix + [prev_non_empty, base_quote]))

    return candidates


def _extract_premise_window(chunk_text: str, quote: str, max_chars: int = _MAX_PREMISE_CHARS) -> str:
    """Return the primary compact premise string for a verified quote."""
    premises = _build_nli_premises(chunk_text, quote, max_chars=max_chars)
    if premises:
        return premises[-1]
    return _clean_for_nli(quote)[:max_chars]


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
            hypothesis = claim.statement.strip()
            premises = _build_nli_premises(
                hit.text,
                quote,
                title=hit.title,
                section=hit.section,
            )
            if not premises:
                continue
            scored_pairs = [checker.score_entailment(premise, hypothesis) for premise in premises]
            # Reject immediately if any local framing shows strong contradiction.
            if any(contra >= entailment_threshold for _entail, contra in scored_pairs):
                continue
            entail_prob, contra_prob = max(scored_pairs, key=lambda pair: pair[0])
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
                        statement=hypothesis,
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
        "(prefer a complete supporting sentence or bullet) that directly supports the statement.\n"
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
