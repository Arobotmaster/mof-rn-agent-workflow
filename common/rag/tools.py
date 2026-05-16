from __future__ import annotations

import asyncio
from typing import Dict, List, Optional, Tuple

from langgraph.runtime import get_runtime

from common.context import Context

from .core import RAGService

_SERVICE_CACHE: Dict[Tuple[object, ...], RAGService] = {}
_CACHE_LOCK = asyncio.Lock()


def _ensure_list(raw: str) -> List[str]:
    return [path.strip() for path in raw.split(",") if path.strip()]


def _to_int(value: object, fallback: int) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return fallback


async def _build_service(ctx: Context) -> RAGService:
    def _create() -> RAGService:
        return RAGService(
            vector_db_dir=str(ctx.rag_vector_db_dir),
            embedding_model=str(ctx.rag_embedding_model),
            llm_model=str(ctx.rag_llm_model),
            grader_model=str(ctx.rag_grader_model),
            chunk_size=_to_int(ctx.rag_chunk_size, 1000),
            chunk_overlap=_to_int(ctx.rag_chunk_overlap, 200),
            default_top_k=_to_int(ctx.rag_default_top_k, 8),
            pdf_ocr_mode=str(ctx.rag_pdf_ocr_mode),
            pdf_ocr_prompt=str(ctx.rag_pdf_ocr_prompt),
            pdf_ocr_dpi=_to_int(ctx.rag_pdf_ocr_dpi, 96),
            pdf_ocr_output_dir=str(ctx.rag_pdf_ocr_output_dir) if ctx.rag_pdf_ocr_output_dir else None,
            deepseek_home=str(ctx.rag_deepseek_home) if ctx.rag_deepseek_home else None,
            deepseek_model_path=str(ctx.rag_deepseek_model_path) if ctx.rag_deepseek_model_path else None,
            deepseek_cuda_devices=str(ctx.rag_deepseek_cuda_devices) if ctx.rag_deepseek_cuda_devices else None,
            require_deepseek_ocr=bool(getattr(ctx, "rag_require_deepseek_ocr", False)),
        )

    return await asyncio.to_thread(_create)


async def _get_service() -> RAGService:
    runtime = get_runtime(Context)
    ctx = runtime.context
    key: Tuple[object, ...] = (
        str(ctx.rag_vector_db_dir),
        str(ctx.rag_embedding_model),
        str(ctx.rag_llm_model),
        str(ctx.rag_grader_model),
        _to_int(ctx.rag_chunk_size, 1000),
        _to_int(ctx.rag_chunk_overlap, 200),
        _to_int(ctx.rag_default_top_k, 8),
        str(ctx.rag_pdf_ocr_mode),
        str(ctx.rag_pdf_ocr_prompt),
        _to_int(ctx.rag_pdf_ocr_dpi, 96),
        str(ctx.rag_pdf_ocr_output_dir),
        str(ctx.rag_deepseek_home),
        str(ctx.rag_deepseek_model_path),
        str(ctx.rag_deepseek_cuda_devices),
        str(getattr(ctx, "rag_index_mode", "ocr_index")),
        bool(getattr(ctx, "rag_require_deepseek_ocr", False)),
    )

    async with _CACHE_LOCK:
        cached = _SERVICE_CACHE.get(key)
        if cached is not None:
            return cached
        service = await _build_service(ctx)
        _SERVICE_CACHE[key] = service
        return service


async def rag_index(paths: str, collection_name: Optional[str] = None) -> Dict[str, object]:
    """Index files or directories (comma-separated) into a named RAG collection."""
    service = await _get_service()
    inputs = _ensure_list(paths)
    return await service.index(inputs, collection_name=collection_name)


async def rag_query(
    collection_name: str,
    question: str,
    *,
    k: Optional[int] = None,
    use_grading: Optional[bool] = None,
) -> Dict[str, object]:
    """Query a RAG collection and receive an answer with supporting sources."""
    runtime = get_runtime(Context)
    ctx = runtime.context
    service = await _get_service()
    effective_k = k or _to_int(ctx.rag_default_top_k, service.default_top_k)
    effective_grading = (
        ctx.rag_use_grading_default if use_grading is None else use_grading
    )
    return await service.query(
        collection_name, question, k=effective_k, use_grading=effective_grading
    )


async def rag_collections() -> List[Dict[str, object]]:
    """List available RAG collections and their document counts."""
    service = await _get_service()
    return await asyncio.to_thread(service.list_collections)


# --- Additional helpers for programmatic access ---

async def get_rag_service() -> RAGService:
    """Return a cached RAGService instance for programmatic use."""
    return await _get_service()


async def rag_retrieve_docs(
    collection_name: str,
    question: str,
    *,
    k: Optional[int] = None,
    use_grading: Optional[bool] = None,
) -> List[Dict[str, object]]:
    """Retrieve docs as serializable dicts: [{"page_content", "metadata"}]."""
    runtime = get_runtime(Context)
    ctx = runtime.context
    service = await _get_service()
    effective_k = k or _to_int(ctx.rag_default_top_k, service.default_top_k)
    effective_grading = ctx.rag_use_grading_default if use_grading is None else use_grading
    docs = await service.retrieve_docs(
        collection_name, question, k=effective_k, use_grading=effective_grading
    )
    out: List[Dict[str, object]] = []
    for d in docs:
        out.append({
            "page_content": d.page_content,
            "metadata": dict(d.metadata or {}),
        })
    return out
