"""Runtime configuration for the hybrid RAG service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def select_torch_device() -> str:
    """Choose a compatible PyTorch device, avoiding broken MPS Metal versions on older macOS."""
    override = os.getenv("TORCH_DEVICE")
    if override:
        return override
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional before dependencies are installed
    load_dotenv = None


ROOT_DIR = Path(__file__).resolve().parents[1]

if load_dotenv is not None:
    load_dotenv(ROOT_DIR / ".env")


def _resolve_path(value: str | None, default: Path) -> Path:
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else ROOT_DIR / path


@dataclass(frozen=True)
class Settings:
    deepseek_api_key: str | None
    deepseek_model: str
    deepseek_base_url: str
    embedding_model: str
    reranker_model: str
    nli_model: str
    data_dir: Path
    raw_dir: Path
    chroma_dir: Path
    chunks_path: Path
    manifest_path: Path
    sources_path: Path
    top_k_dense: int = 25
    top_k_bm25: int = 25
    rrf_k: int = 60
    top_k_fused: int = 30
    top_k_rerank: int = 5


def get_settings() -> Settings:
    data_dir = _resolve_path(os.getenv("DATA_DIR"), ROOT_DIR / "data")
    return Settings(
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY") or None,
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        reranker_model=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base"),
        nli_model=os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-small"),
        data_dir=data_dir,
        raw_dir=_resolve_path(os.getenv("RAW_DIR"), data_dir / "raw"),
        chroma_dir=_resolve_path(os.getenv("CHROMA_DIR"), data_dir / "chroma"),
        chunks_path=_resolve_path(os.getenv("CHUNKS_PATH"), data_dir / "chunks.jsonl"),
        manifest_path=_resolve_path(os.getenv("MANIFEST_PATH"), data_dir / "manifest.json"),
        sources_path=_resolve_path(os.getenv("SOURCES_PATH"), data_dir / "sources.json"),
    )
