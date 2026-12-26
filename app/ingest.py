"""Offline ingestion pipeline for the pinned GitLab handbook slice.

Usage:
    python -m app.ingest
    python -m app.ingest --local-dir /path/to/markdown
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import httpx
import tiktoken
import yaml
from sentence_transformers import SentenceTransformer

from app.config import Settings, get_settings, select_torch_device

COLLECTION_NAME = "handbook_chunks"
MIN_CHUNK_TOKENS = 512
TARGET_CHUNK_TOKENS = 768
MAX_CHUNK_TOKENS = 1024
CHUNK_OVERLAP_TOKENS = 128

_ENCODING: tiktoken.Encoding | None = None
_ENCODING_FAILED = False

FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
SHORTCODE_BLOCK_TAG_RE = re.compile(r"\{\{[<%]\s*/?\s*[\w-]+[^}>]*[%>]\}\}")
KRAMDOWN_ATTR_RE = re.compile(r"\{:\s*[^}]+\}")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
MARKDOWN_LINK_TITLE_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


@dataclass
class SourceDocument:
    source_path: str
    doc_id: str
    url: str
    raw_bytes: bytes


def _get_encoding() -> tiktoken.Encoding | None:
    global _ENCODING, _ENCODING_FAILED
    if _ENCODING is not None:
        return _ENCODING
    if _ENCODING_FAILED:
        return None
    try:
        _ENCODING = tiktoken.get_encoding("cl100k_base")
        return _ENCODING
    except Exception:
        _ENCODING_FAILED = True
        return None


def count_tokens(text: str) -> int:
    enc = _get_encoding()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return len(re.findall(r"\S+", text))


def _tail_by_tokens(text: str, overlap_tokens: int) -> str:
    if overlap_tokens <= 0 or not text:
        return ""
    enc = _get_encoding()
    if enc is not None:
        token_ids = enc.encode(text, disallowed_special=())
        if len(token_ids) <= overlap_tokens:
            return text
        tail = enc.decode(token_ids[-overlap_tokens:])
        # Snap to a clean word/line boundary so chunks don't start mid-word or mid-URL.
        ws_match = re.search(r"\s+", tail)
        if ws_match and ws_match.start() < len(tail) // 3:
            tail = tail[ws_match.end() :]
        return tail.strip()
    words = text.split()
    if len(words) <= overlap_tokens:
        return text
    return " ".join(words[-overlap_tokens:])


def _slice_long_text(
    text: str,
    target_tokens: int = TARGET_CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
    max_tokens: int = MAX_CHUNK_TOKENS,
) -> list[str]:
    def _clean_window(raw: str, snap_start: bool) -> str:
        if snap_start:
            ws_match = re.search(r"\s+", raw)
            if ws_match and ws_match.start() < len(raw) // 3:
                raw = raw[ws_match.end() :]
        return raw.strip()

    enc = _get_encoding()
    if enc is not None:
        token_ids = enc.encode(text, disallowed_special=())
        total = len(token_ids)
        if total <= max_tokens:
            return [text.strip()]
        windows: list[str] = []
        start = 0
        while start < total:
            remaining = total - start
            if remaining <= max_tokens:
                window = _clean_window(enc.decode(token_ids[start:total]), snap_start=start > 0)
                if window:
                    windows.append(window)
                break
            # Avoid leaving a tiny final sliver (< MIN_CHUNK_TOKENS) by balancing the last two windows.
            next_start = start + max(1, target_tokens - overlap_tokens)
            if total - next_start < MIN_CHUNK_TOKENS and remaining <= 2 * max_tokens - overlap_tokens:
                split_size = min(max_tokens, (remaining + overlap_tokens + 1) // 2)
                end = start + split_size
            else:
                end = min(total, start + target_tokens)
            window = _clean_window(enc.decode(token_ids[start:end]), snap_start=start > 0)
            if window:
                windows.append(window)
            if end >= total:
                break
            start = max(start + 1, end - overlap_tokens)
        return windows

    words = text.split()
    total = len(words)
    if total <= max_tokens:
        return [text.strip()]
    step = max(1, target_tokens - overlap_tokens)
    windows = []
    start = 0
    while start < total:
        if total - start <= max_tokens:
            window = " ".join(words[start:total]).strip()
            if window:
                windows.append(window)
            break
        end = min(total, start + target_tokens)
        window = " ".join(words[start:end]).strip()
        if window:
            windows.append(window)
        if end >= total:
            break
        start += step
    return windows


def make_doc_id(source_path: str) -> str:
    rel = source_path.strip("/")
    if rel.startswith("content/handbook/"):
        rel = rel[len("content/handbook/") :]
    if rel.endswith("/_index.md"):
        rel = rel[: -len("/_index.md")]
    elif rel.endswith(".md"):
        rel = rel[:-3]
    slug = re.sub(r"[^a-zA-Z0-9]+", "__", rel).strip("_").lower()
    return slug or "document"


def make_public_url(source_path: str, public_base_url: str = "https://handbook.gitlab.com") -> str:
    rel = source_path.strip("/")
    if rel.startswith("content/"):
        web_path = rel[len("content/") :]
        if web_path.endswith("/_index.md"):
            web_path = web_path[: -len("_index.md")]
        elif web_path.endswith(".md"):
            web_path = web_path[:-3] + "/"
        return f"{public_base_url.rstrip('/')}/{web_path.lstrip('/')}"
    return f"local://{rel}"


def parse_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    match = FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text
    fm_block = match.group(1)
    body = raw_text[match.end() :]
    meta: dict[str, Any] = {}
    try:
        loaded = yaml.safe_load(fm_block)
        if isinstance(loaded, dict):
            meta = loaded
    except Exception:
        for line in fm_block.splitlines():
            if ":" in line:
                key, val = line.split(":", 1)
                meta[key.strip()] = val.strip().strip("\"'")
    return meta, body


def clean_markdown(body: str) -> str:
    text = body.replace("\r\n", "\n").replace("\r", "\n")
    text = HTML_COMMENT_RE.sub("", text)
    text = SHORTCODE_BLOCK_TAG_RE.sub("", text)
    text = KRAMDOWN_ATTR_RE.sub("", text)
    lines = [line.rstrip() for line in text.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def _extract_title(meta: dict[str, Any], body: str, source_path: str) -> str:
    title = meta.get("title")
    if isinstance(title, str) and title.strip():
        return title.strip()
    for line in body.splitlines():
        m = HEADING_RE.match(line.strip())
        if m and len(m.group(1)) == 1:
            return m.group(2).strip()
    stem = Path(source_path).stem
    if stem == "_index":
        stem = Path(source_path).parent.name or "Handbook"
    return stem.replace("-", " ").replace("_", " ").title()


def _extract_page(meta: dict[str, Any]) -> int | None:
    page = meta.get("page")
    if isinstance(page, bool):
        return None
    if isinstance(page, int):
        return page
    if isinstance(page, str) and page.strip().isdigit():
        return int(page.strip())
    return None


def _split_into_sections(body: str, fallback_section: str) -> list[tuple[str, str]]:
    """Split markdown into (section_path, section_text) blocks respecting code fences."""
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    current_section = fallback_section
    in_code_fence = False

    def flush() -> None:
        nonlocal current_lines
        non_empty = [ln for ln in current_lines if ln.strip()]
        if not non_empty:
            return
        # Skip heading-only blocks (no body text); the heading hierarchy is already in heading_stack.
        if all(HEADING_RE.match(ln.strip()) for ln in non_empty):
            return
        text = "\n".join(current_lines).strip()
        if text:
            sections.append((current_section, text))

    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code_fence = not in_code_fence
            current_lines.append(line)
            continue

        if not in_code_fence:
            match = HEADING_RE.match(stripped)
            if match:
                flush()
                current_lines = []
                level = len(match.group(1))
                heading_text = MARKDOWN_LINK_TITLE_RE.sub(r"\1", match.group(2)).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_text))
                current_section = " > ".join(h for _, h in heading_stack)
                current_lines.append(line)
                continue

        current_lines.append(line)

    flush()
    return sections


def _split_oversized_section(
    section_label: str,
    section_text: str,
    target_tokens: int = TARGET_CHUNK_TOKENS,
    max_tokens: int = MAX_CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> list[tuple[str, str]]:
    """Split a section exceeding max_tokens into overlapping token windows."""
    if count_tokens(section_text) <= max_tokens:
        return [(section_label, section_text)]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", section_text) if p.strip()]
    chunks: list[tuple[str, str]] = []
    current_parts: list[str] = []
    current_tokens = 0
    pending_overlap: str = ""

    for para in paragraphs:
        para_tokens = count_tokens(para)
        if para_tokens > max_tokens:
            prefix = ""
            if current_parts:
                chunk_text = "\n\n".join(current_parts).strip()
                if count_tokens(chunk_text) < MIN_CHUNK_TOKENS:
                    # Keep heading / short intro attached to the oversized paragraph instead of stranding it.
                    prefix = chunk_text
                else:
                    chunks.append((section_label, chunk_text))
                    prefix = _tail_by_tokens(chunk_text, overlap_tokens)
                current_parts = []
                current_tokens = 0
            elif pending_overlap:
                prefix = pending_overlap
            pending_overlap = ""

            combined_para = f"{prefix}\n\n{para}".strip() if prefix else para
            sliced = _slice_long_text(
                combined_para,
                target_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
                max_tokens=max_tokens,
            )
            for window in sliced:
                chunks.append((section_label, window))
            if sliced:
                pending_overlap = _tail_by_tokens(sliced[-1], overlap_tokens)
            continue

        if not current_parts and pending_overlap:
            if count_tokens(pending_overlap) + para_tokens <= max_tokens:
                current_parts = [pending_overlap, para]
                current_tokens = count_tokens("\n\n".join(current_parts))
            else:
                current_parts = [para]
                current_tokens = para_tokens
            pending_overlap = ""
            continue

        if current_parts and (current_tokens + para_tokens > max_tokens or current_tokens >= target_tokens):
            chunk_text = "\n\n".join(current_parts).strip()
            chunks.append((section_label, chunk_text))
            overlap = _tail_by_tokens(chunk_text, overlap_tokens)
            if overlap and count_tokens(overlap) + para_tokens <= max_tokens:
                current_parts = [overlap, para]
                current_tokens = count_tokens("\n\n".join(current_parts))
            else:
                current_parts = [para]
                current_tokens = para_tokens
        else:
            current_parts.append(para)
            current_tokens = count_tokens("\n\n".join(current_parts))

    if current_parts:
        chunk_text = "\n\n".join(current_parts).strip()
        if chunk_text:
            chunks.append((section_label, chunk_text))

    return chunks


def chunk_markdown(
    raw_text: str,
    *,
    doc_id: str,
    source_path: str,
    url: str,
) -> list[dict[str, Any]]:
    """Clean markdown, split by heading, and pack into 512-1024 token windows with overlap."""
    meta, body_raw = parse_frontmatter(raw_text)
    body = clean_markdown(body_raw)
    if not body:
        return []

    title = _extract_title(meta, body, source_path)
    page = _extract_page(meta)
    fm_url = meta.get("url")
    resolved_url = fm_url.strip() if isinstance(fm_url, str) and fm_url.strip() else url

    raw_sections = _split_into_sections(body, fallback_section="Overview")
    if not raw_sections:
        raw_sections = [("Overview", body)]

    # Pack small adjacent sections into 512-1024 token windows; split large sections with overlap.
    packed: list[tuple[str, str]] = []
    buf_sections: list[str] = []
    buf_texts: list[str] = []
    buf_tokens = 0

    def flush_buf() -> None:
        nonlocal buf_sections, buf_texts, buf_tokens
        if not buf_texts:
            return
        unique_labels: list[str] = []
        for label in buf_sections:
            if label not in unique_labels:
                unique_labels.append(label)
        if len(unique_labels) == 1:
            combined_label = unique_labels[0]
        else:
            combined_label = " / ".join(unique_labels[:3])
        packed.append((combined_label, "\n\n".join(buf_texts).strip()))
        buf_sections = []
        buf_texts = []
        buf_tokens = 0

    for sec_label, sec_text in raw_sections:
        sec_tokens = count_tokens(sec_text)
        if sec_tokens > MAX_CHUNK_TOKENS:
            flush_buf()
            packed.extend(_split_oversized_section(sec_label, sec_text))
            continue

        if not buf_texts:
            buf_sections.append(sec_label)
            buf_texts.append(sec_text)
            buf_tokens = sec_tokens
            continue

        combined_tokens = buf_tokens + sec_tokens
        if combined_tokens <= TARGET_CHUNK_TOKENS or (
            buf_tokens < MIN_CHUNK_TOKENS and combined_tokens <= MAX_CHUNK_TOKENS
        ):
            buf_sections.append(sec_label)
            buf_texts.append(sec_text)
            buf_tokens = combined_tokens
        else:
            flush_buf()
            buf_sections.append(sec_label)
            buf_texts.append(sec_text)
            buf_tokens = sec_tokens

    flush_buf()

    # Merge tiny trailing chunk into the previous chunk if it still fits within MAX_CHUNK_TOKENS.
    if len(packed) >= 2:
        last_label, last_text = packed[-1]
        prev_label, prev_text = packed[-2]
        if count_tokens(last_text) < 200:
            merged_text = f"{prev_text}\n\n{last_text}".strip()
            if count_tokens(merged_text) <= MAX_CHUNK_TOKENS:
                merged_label = (
                    prev_label
                    if last_label in prev_label
                    else f"{prev_label} / {last_label}"
                )
                packed[-2] = (merged_label, merged_text)
                packed.pop()

    chunks: list[dict[str, Any]] = []
    for idx, (section, text) in enumerate(packed, start=1):
        chunks.append(
            {
                "chunk_id": f"{doc_id}::c{idx:04d}",
                "doc_id": doc_id,
                "title": title,
                "section": section,
                "page": page,
                "source_path": source_path,
                "url": resolved_url,
                "text": text,
                "token_count": count_tokens(text),
            }
        )
    return chunks


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        return {"commit_sha": None, "files": {}}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("files"), dict):
            return data
    except Exception:
        pass
    return {"commit_sha": None, "files": {}}


def _load_existing_chunks(chunks_path: Path) -> dict[str, list[dict[str, Any]]]:
    by_source: dict[str, list[dict[str, Any]]] = {}
    if not chunks_path.is_file():
        return by_source
    with chunks_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            src = rec.get("source_path")
            if isinstance(src, str):
                by_source.setdefault(src, []).append(rec)
    return by_source


def _fetch_pinned_sources(sources_path: Path, raw_dir: Path) -> tuple[str | None, list[SourceDocument]]:
    if not sources_path.is_file():
        raise FileNotFoundError(f"Missing sources manifest: {sources_path}")
    config = json.loads(sources_path.read_text(encoding="utf-8"))
    repo = config["repo"].rstrip("/")
    commit_sha = config["commit_sha"]
    public_base_url = config.get("public_base_url", "https://handbook.gitlab.com")
    files = config["files"]

    raw_dir.mkdir(parents=True, exist_ok=True)
    docs: list[SourceDocument] = []
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for rel_path in files:
            rel_clean = rel_path.lstrip("/")
            raw_url = f"{repo}/-/raw/{commit_sha}/{rel_clean}"
            resp = client.get(raw_url)
            resp.raise_for_status()
            content = resp.content
            dest = raw_dir / rel_clean
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            docs.append(
                SourceDocument(
                    source_path=rel_clean,
                    doc_id=make_doc_id(rel_clean),
                    url=make_public_url(rel_clean, public_base_url=public_base_url),
                    raw_bytes=content,
                )
            )
    return commit_sha, docs


def _load_local_sources(local_dir: Path, public_base_url: str = "https://handbook.gitlab.com") -> list[SourceDocument]:
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Local markdown directory not found: {local_dir}")
    md_files = sorted(p for p in local_dir.rglob("*.md") if p.is_file())
    if not md_files:
        raise ValueError(f"No markdown (.md) files found under {local_dir}")
    docs: list[SourceDocument] = []
    for path in md_files:
        rel_path = path.relative_to(local_dir).as_posix()
        docs.append(
            SourceDocument(
                source_path=rel_path,
                doc_id=make_doc_id(rel_path),
                url=make_public_url(rel_path, public_base_url=public_base_url),
                raw_bytes=path.read_bytes(),
            )
        )
    return docs


def _embedding_input(chunk: dict[str, Any]) -> str:
    return f"{chunk['title']} — {chunk['section']}\n\n{chunk['text']}"


def _chroma_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    meta: dict[str, str | int | float | bool] = {
        "doc_id": chunk["doc_id"],
        "title": chunk["title"],
        "section": chunk["section"],
        "source_path": chunk["source_path"],
        "url": chunk["url"],
    }
    if chunk.get("page") is not None:
        meta["page"] = int(chunk["page"])
    return meta


def ingest(
    *,
    settings: Settings | None = None,
    local_dir: Path | None = None,
    sources_path: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run offline ingestion, SHA-256 skip check, chunking, and dual-index update."""
    cfg = settings or get_settings()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.chroma_dir.mkdir(parents=True, exist_ok=True)
    cfg.chunks_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)

    if local_dir is not None:
        commit_sha = None
        source_docs = _load_local_sources(local_dir)
    else:
        src_path = sources_path or cfg.sources_path
        commit_sha, source_docs = _fetch_pinned_sources(src_path, cfg.raw_dir)

    old_manifest = _load_manifest(cfg.manifest_path)
    old_files: dict[str, Any] = old_manifest.get("files", {})
    existing_chunks_by_source = _load_existing_chunks(cfg.chunks_path)

    client = chromadb.PersistentClient(path=str(cfg.chroma_dir))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    chroma_count = collection.count()
    chroma_ready = chroma_count > 0

    current_paths = {doc.source_path for doc in source_docs}
    ids_to_delete: list[str] = []
    chunks_to_upsert: list[dict[str, Any]] = []
    all_chunks: list[dict[str, Any]] = []
    new_manifest_files: dict[str, Any] = {}

    processed = 0
    skipped = 0
    removed = 0

    for old_path, entry in old_files.items():
        if old_path not in current_paths:
            removed += 1
            old_ids = entry.get("chunk_ids") or []
            ids_to_delete.extend(old_ids)

    for doc in source_docs:
        digest = hashlib.sha256(doc.raw_bytes).hexdigest()
        old_entry = old_files.get(doc.source_path)
        can_skip = (
            not force
            and chroma_ready
            and old_entry is not None
            and old_entry.get("sha256") == digest
            and doc.source_path in existing_chunks_by_source
            and len(existing_chunks_by_source[doc.source_path]) > 0
        )

        if can_skip:
            skipped += 1
            kept_chunks = existing_chunks_by_source[doc.source_path]
            all_chunks.extend(kept_chunks)
            new_manifest_files[doc.source_path] = {
                "sha256": digest,
                "doc_id": doc.doc_id,
                "chunk_ids": [c["chunk_id"] for c in kept_chunks],
            }
            continue

        processed += 1
        if old_entry is not None:
            ids_to_delete.extend(old_entry.get("chunk_ids") or [])

        raw_text = doc.raw_bytes.decode("utf-8", errors="replace")
        doc_chunks = chunk_markdown(
            raw_text,
            doc_id=doc.doc_id,
            source_path=doc.source_path,
            url=doc.url,
        )
        all_chunks.extend(doc_chunks)
        chunks_to_upsert.extend(doc_chunks)
        new_manifest_files[doc.source_path] = {
            "sha256": digest,
            "doc_id": doc.doc_id,
            "chunk_ids": [c["chunk_id"] for c in doc_chunks],
        }

    needs_write = (
        processed > 0
        or removed > 0
        or force
        or not cfg.chunks_path.is_file()
        or not chroma_ready
    )

    if needs_write:
        if ids_to_delete:
            unique_delete = sorted(set(ids_to_delete))
            collection.delete(ids=unique_delete)

        if chunks_to_upsert:
            embedder = SentenceTransformer(cfg.embedding_model, device=select_torch_device())
            batch_size = 64
            for start in range(0, len(chunks_to_upsert), batch_size):
                batch = chunks_to_upsert[start : start + batch_size]
                texts = [_embedding_input(c) for c in batch]
                vectors = embedder.encode(
                    texts,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ).tolist()
                collection.upsert(
                    ids=[c["chunk_id"] for c in batch],
                    embeddings=vectors,
                    documents=[c["text"] for c in batch],
                    metadatas=[_chroma_metadata(c) for c in batch],
                )

        tmp_chunks = cfg.chunks_path.with_suffix(".jsonl.tmp")
        with tmp_chunks.open("w", encoding="utf-8") as handle:
            for chunk in all_chunks:
                handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        tmp_chunks.replace(cfg.chunks_path)

        manifest_payload = {
            "commit_sha": commit_sha,
            "files": new_manifest_files,
        }
        tmp_manifest = cfg.manifest_path.with_suffix(".json.tmp")
        tmp_manifest.write_text(
            json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp_manifest.replace(cfg.manifest_path)

    return {
        "processed": processed,
        "skipped": skipped,
        "removed": removed,
        "total_files": len(source_docs),
        "total_chunks": len(all_chunks),
        "chunks_path": str(cfg.chunks_path),
        "chroma_dir": str(cfg.chroma_dir),
    }


def _build_settings_from_args(args: argparse.Namespace) -> Settings:
    base = get_settings()
    if args.data_dir is None:
        return base
    data_dir = Path(args.data_dir).resolve()
    return Settings(
        deepseek_api_key=base.deepseek_api_key,
        deepseek_model=base.deepseek_model,
        deepseek_base_url=base.deepseek_base_url,
        embedding_model=base.embedding_model,
        reranker_model=base.reranker_model,
        nli_model=base.nli_model,
        data_dir=data_dir,
        raw_dir=data_dir / "raw",
        chroma_dir=data_dir / "chroma",
        chunks_path=data_dir / "chunks.jsonl",
        manifest_path=data_dir / "manifest.json",
        sources_path=Path(args.sources).resolve() if args.sources else base.sources_path,
        top_k_dense=base.top_k_dense,
        top_k_bm25=base.top_k_bm25,
        rrf_k=base.rrf_k,
        top_k_fused=base.top_k_fused,
        top_k_rerank=base.top_k_rerank,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ingest GitLab handbook markdown into chunks and Chroma.")
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Ingest local markdown files from this directory without network access.",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=None,
        help="Path to sources.json (defaults to data/sources.json).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override output data directory (raw, chroma, chunks.jsonl, manifest.json).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-chunk and re-embed all files even if SHA-256 matches manifest.json.",
    )
    args = parser.parse_args(argv)
    settings = _build_settings_from_args(args)
    summary = ingest(
        settings=settings,
        local_dir=args.local_dir.resolve() if args.local_dir else None,
        sources_path=args.sources.resolve() if args.sources else None,
        force=args.force,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
