"""RAGAgent: Retrieve→Grade→Generate→HallucinationCheck→Rewrite loop (no HITL inside).

Behavior per request:
- Step 1: if user input is files -> perform indexing; if natural language -> do not index.
- No HITL nodes inside this agent (a separate human router can orchestrate across agents).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Literal, Optional

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from common.context import Context
from common.rag.tools import get_rag_service, rag_index, rag_retrieve_docs

from .state import RAGInput, RAGState

# ---- Pydantic schemas for structured LLM output ----

class HallucinationJudgement(BaseModel):
    grounded: bool = Field(description="True if answer is supported by sources")
    reason: str = Field(description="Short justification")


# ---- Helper: generic HITL gate ----

def _split_candidates(raw: str) -> List[str]:
    seps = [",", "\n", " "]
    items = [raw]
    for s in seps:
        tmp: List[str] = []
        for it in items:
            tmp.extend([p for p in it.split(s) if p])
        items = tmp
    return [p.strip() for p in items if p.strip()]


def _detect_paths(raw: Optional[str]) -> Optional[str]:
    """Return comma-joined existing paths if raw seems to be files/dirs, else None."""
    if not raw:
        return None
    candidates = _split_candidates(raw)
    exists = [p for p in candidates if os.path.exists(os.path.expanduser(p))]
    return ",".join(exists) if exists else None


def _split_path_string(raw: str) -> List[str]:
    return [os.path.expanduser(p.strip()) for p in raw.split(",") if p.strip()]


def _partition_paths(paths: List[str]) -> tuple[List[str], List[str]]:
    pdfs: List[str] = []
    others: List[str] = []
    for path in paths:
        if path.lower().endswith(".pdf"):
            pdfs.append(path)
        else:
            others.append(path)
    return pdfs, others


# ---- Nodes ----

async def init_node(state: RAGState, runtime: Runtime[Context]) -> Dict:
    ctx_mode = getattr(runtime.context, "rag_index_mode", "ocr_index")
    state_mode = getattr(state, "index_mode", None)
    index_mode = (state_mode or ctx_mode or "ocr_index").lower()
    if index_mode not in {"ocr", "index", "ocr_index", "disabled"}:
        index_mode = "ocr_index"

    index_paths_str = state.index_paths or ""
    auto_detected = None
    if not index_paths_str and index_mode != "disabled":
        auto_detected = _detect_paths(state.question)
        if auto_detected:
            index_paths_str = auto_detected

    all_paths: List[str] = []
    if index_paths_str and index_mode != "disabled":
        all_paths = _split_path_string(index_paths_str)

    pdf_paths: List[str] = []
    text_paths: List[str] = []
    skipped_text: List[str] = []
    skipped_pdf: List[str] = []
    if all_paths:
        pdf_candidates, text_candidates = _partition_paths(all_paths)
        if index_mode == "ocr":
            pdf_paths = pdf_candidates
            skipped_text = list(text_candidates)
        elif index_mode == "ocr_index":
            pdf_paths = pdf_candidates
            text_paths = text_candidates
        elif index_mode == "index":
            text_paths = text_candidates
            skipped_pdf = list(pdf_candidates)
    elif index_mode == "disabled":
        index_paths_str = ""

    working_query = state.working_query or state.question
    if auto_detected and not state.collection_name:
        working_query = ""

    updates: Dict[str, Any] = {
        "index_mode": index_mode,
        "working_query": working_query,
        "pending_pdf_paths": pdf_paths,
        "pending_text_paths": text_paths,
    }
    if index_mode == "disabled":
        updates["index_paths"] = None
    elif index_paths_str:
        updates["index_paths"] = index_paths_str

    msgs = [
        AIMessage(
            content=(
                "RAG init. mode={mode}, working_query='{query}', collection='{collection}', index_paths='{paths}'."
            ).format(
                mode=index_mode,
                query=working_query or "",
                collection=state.collection_name or "",
                paths=index_paths_str or "",
            )
        )
    ]

    if index_mode == "disabled" and not state.collection_name:
        msgs.append(
            AIMessage(content="ℹ️ 当前配置禁用自动索引。如需索引，请在 planner 配置中启用 rag_index_mode。")
        )

    if skipped_text:
        skipped_preview = ", ".join(skipped_text[:3])
        if len(skipped_text) > 3:
            skipped_preview += ", ..."
        msgs.append(
            AIMessage(
                content=(
                    "⚠️ 当前模式为 OCR，仅处理 PDF 文件。"
                    f" 以下非 PDF 路径已跳过: {skipped_preview}"
                )
            )
        )
    if skipped_pdf:
        skipped_preview = ", ".join(skipped_pdf[:3])
        if len(skipped_pdf) > 3:
            skipped_preview += ", ..."
        msgs.append(
            AIMessage(
                content=(
                    "⚠️ 当前模式为文本索引，仅处理非 PDF 文件。"
                    f" 以下 PDF 路径已跳过: {skipped_preview}"
                )
            )
        )

    if not (state.collection_name or pdf_paths or text_paths):
        abort_reason = (
            "RAG 已终止：索引模式被禁用，且未提供现有 collection_name，可先执行 search 收集资料并手动索引。"
            if index_mode == "disabled"
            else "⚠️ 未提供 collection_name 且未检测到可索引路径，RAG 将跳过检索。"
        )
        msgs.append(
            AIMessage(content=(
                "⚠️ 未提供 collection_name 且未检测到可索引路径，RAG 将跳过检索。"
                " 请先执行索引（rag index <path>）或指定已存在的 collection_name。"
            ))
        )
        updates["abort_reason"] = abort_reason

    return {
        "messages": msgs,
        **updates,
    }

async def ocr_index_node(state: RAGState, runtime: Runtime[Context]) -> Dict:
    pdf_paths = list(getattr(state, "pending_pdf_paths", []) or [])
    if not pdf_paths:
        return {
            "messages": [AIMessage(content="ℹ️ 当前没有待处理的 PDF 索引任务。")],
            "pending_pdf_paths": [],
        }

    result = await rag_index(",".join(pdf_paths), collection_name=state.collection_name)
    collection_name = result.get("collection_name") or state.collection_name
    docs = int(result.get("documents") or 0)
    chunks = int(result.get("chunks") or 0)

    messages: List[ToolMessage | AIMessage] = [
        ToolMessage(
            content=(
                f"Indexed {len(pdf_paths)} PDF files via OCR. "
                f"collection='{collection_name}', documents={docs}, chunks={chunks}."
            ),
            tool_call_id="rag_index_pdf",
        )
    ]
    messages.append(
        AIMessage(content=f"📑 OCR 索引完成: PDF {len(pdf_paths)} 个，文档 {docs} 个，分块 {chunks} 个。")
    )

    updates: Dict[str, Any] = {
        "collection_name": collection_name,
        "pending_pdf_paths": [],
        "messages": messages,
        "index_performed": True,
    }
    if not state.working_query and state.question:
        updates["working_query"] = state.question
    return updates


async def index_node(state: RAGState, runtime: Runtime[Context]) -> Dict:
    text_paths = list(getattr(state, "pending_text_paths", []) or [])

    # Backward compatibility: fall back to state.index_paths when pending list is empty
    if not text_paths and state.index_paths:
        text_paths = _split_path_string(state.index_paths)

    if not text_paths:
        return {
            "messages": [AIMessage(content="ℹ️ 当前没有待处理的文本索引任务。")],
            "pending_text_paths": [],
        }

    messages: List[ToolMessage | AIMessage] = []
    collection_name = state.collection_name
    result = await rag_index(",".join(text_paths), collection_name=collection_name)
    collection_name = result.get("collection_name") or collection_name
    docs = int(result.get("documents") or 0)
    chunks = int(result.get("chunks") or 0)

    messages.append(
        ToolMessage(
            content=(
                f"Indexed {len(text_paths)} files. "
                f"collection='{collection_name}', documents={docs}, chunks={chunks}."
            ),
            tool_call_id="rag_index_text",
        )
    )
    messages.append(
        AIMessage(
            content=f"📚 索引完成: 文件 {len(text_paths)} 个，文档 {docs} 个，分块 {chunks} 个。"
        )
    )

    updates: Dict[str, Any] = {
        "collection_name": collection_name,
        "pending_text_paths": [],
        "messages": messages,
        "index_performed": True,
    }
    if not state.working_query and state.question:
        updates["working_query"] = state.question
    return updates


async def retrieve_node(state: RAGState, runtime: Runtime[Context]) -> Dict:
    if not state.collection_name:
        warn = AIMessage(
            content=(
                "⚠️ 无可用的 collection_name，无法进行检索。"
                " 请先执行索引任务或指定现有集合。"
            )
        )
        return {
            "retrieved_ok": False,
            "retrieved_sources": [],
            "retrieved_docs": [],
            "messages": [warn],
        }

    # Retrieve WITHOUT grading (grading happens in separate grade_node)
    docs = await rag_retrieve_docs(
        state.collection_name,
        state.working_query or state.question,
        use_grading=False,  # We'll grade separately
    )
    sources = [d.get("metadata", {}).get("source_file", "Unknown") for d in docs]
    msg = ToolMessage(
        content=(
            f"Retrieved {len(docs)} docs. Sources: {', '.join(sorted(set(sources)))}"
        ),
        tool_call_id="rag_retrieve_docs",
    )
    return {
        "retrieved_ok": len(docs) > 0,
        "retrieved_sources": sorted(set(sources)),
        "messages": [msg],
        "retrieved_docs": docs,
    }


async def grade_docs_node(state: RAGState, runtime: Runtime[Context]) -> Dict:
    """Grade retrieved documents for relevance to the question."""
    docs_dicts: List[Dict] = getattr(state, "retrieved_docs", []) or []
    if not docs_dicts:
        return {
            "messages": [AIMessage(content="No documents to grade.")],
            "retrieved_ok": False,
        }

    # Use RAG service to grade documents
    from langchain_core.documents import Document
    docs: List[Document] = [
        Document(page_content=d.get("page_content", ""), metadata=d.get("metadata", {}))
        for d in docs_dicts
    ]

    service = await get_rag_service()
    # Grade documents using the service's grader
    relevant_docs = []
    for doc in docs:
        is_relevant = await service.grade_document(state.working_query or state.question, doc)
        if is_relevant:
            relevant_docs.append({
                "page_content": doc.page_content,
                "metadata": doc.metadata,
            })

    num_relevant = len(relevant_docs)
    msg = AIMessage(content=f"Graded {len(docs)} docs: {num_relevant} relevant, {len(docs) - num_relevant} filtered out.")

    return {
        "retrieved_docs": relevant_docs,  # Replace with only relevant docs
        "retrieved_ok": num_relevant > 0,
        "messages": [msg],
    }


async def generate_node(state: RAGState, runtime: Runtime[Context]) -> Dict:
    """Generate answer from retrieved docs using common.rag service."""
    docs_dicts: List[Dict] = getattr(state, "retrieved_docs", []) or []
    if not docs_dicts:
        return {
            "messages": [AIMessage(content="No docs to generate from; skipping to rewrite.")],
            "answer_draft": None,
        }
    # Reconstruct Document objects
    docs: List[Document] = [
        Document(page_content=d.get("page_content", ""), metadata=d.get("metadata", {}))
        for d in docs_dicts
    ]
    service = await get_rag_service()
    answer = await service.generate_from_docs(state.working_query or state.question, docs)
    return {
        "answer_draft": answer,
        "messages": [AIMessage(content="Generated answer from retrieved docs.")],
    }


async def hallucination_check_node(state: RAGState, runtime: Runtime[Context]) -> Dict:
    docs_dicts: List[Dict] = getattr(state, "retrieved_docs", []) or []
    if not (state.answer_draft and docs_dicts):
        return {"hallucination_flag": None, "hallucination_reason": None}
    docs: List[Document] = [
        Document(page_content=d.get("page_content", ""), metadata=d.get("metadata", {}))
        for d in docs_dicts
    ]
    service = await get_rag_service()
    grounded, reason = await service.check_hallucination(state.answer_draft, docs)

    messages = [AIMessage(content=f"Groundedness: {grounded}. Reason: {reason}")]
    if (not grounded) and state.loop_count >= state.max_loops - 1:
        limit_note = (
            f"⚠️ 已达到最大检索次数（{state.max_loops}），将返回最后一次回答草稿。"
        )
        messages.append(AIMessage(content=limit_note))
        reason = f"{reason}（已达最大检索次数）"

    # ========== AgentFlow 验证信号生成 ==========
    from common.basemodel import VerificationSignal
    
    if grounded:
        status = "pass"
        reasoning = f"答案基于事实，无幻觉：{reason}"
        hint = None
        score = 1.0
        missing = []
    else:
        if state.loop_count >= state.max_loops - 1:
            status = "fail"
            reasoning = f"已达最大重试次数，仍存在幻觉：{reason}"
            hint = None
            score = 0.3
            missing = ["可靠的事实依据"]
        else:
            status = "revise"
            reasoning = f"检测到幻觉，需要重写查询：{reason}"
            hint = "rewrite_query"
            score = 0.5
            missing = ["可靠的事实依据"]
    
    verification = VerificationSignal(
        status=status,
        reasoning=reasoning,
        next_step_hint=hint,
        completeness_score=score,
        missing_info=missing,
    )

    return {
        "hallucination_flag": (not grounded),
        "hallucination_reason": reason,
        "messages": messages,
        # 新增：验证信号
        "verification_signal": verification.model_dump(),
    }


async def rewrite_node(state: RAGState, runtime: Runtime[Context]) -> Dict:
    # Prefer an explicit revised_query if present, else call service.rewrite_query
    if state.revised_query:
        new_q = state.revised_query
    else:
        service = await get_rag_service()
        new_q = await service.rewrite_query(state.working_query or state.question)

    msg = AIMessage(content=f"Rewrote query -> {new_q}")
    return {
        "working_query": new_q,
        "loop_count": state.loop_count + 1,
        "messages": [msg],
        # reset flags for next iteration
        "hallucination_flag": None,
        "hallucination_reason": None,
        "revised_query": None,
        "retrieved_ok": False,
        "retrieved_sources": [],
        "answer_draft": None,
    }


def _should_index(state: RAGState) -> bool:
    # Index only when index_paths is set and no collection exists;
    # This can be auto-detected from initial question string if it points to files.
    mode = getattr(state, "index_mode", "ocr_index")
    if mode == "disabled":
        return False
    if state.pending_pdf_paths and mode in {"ocr", "ocr_index"}:
        return True
    if state.pending_text_paths and mode in {"index", "ocr_index"}:
        return True
    return bool(state.index_paths and not state.collection_name)


def _route_after_init(state: RAGState) -> Literal["ocr_index", "index", "retrieve", "finalize"]:
    if getattr(state, "abort_reason", None):
        return "finalize"
    mode = getattr(state, "index_mode", "ocr_index")
    if mode in {"ocr", "ocr_index"} and state.pending_pdf_paths:
        return "ocr_index"
    if mode in {"index", "ocr_index"} and state.pending_text_paths:
        return "index"
    # Without collection or pending paths, still transition into retrieval pipeline
    # so downstream nodes can emit user-facing guidance messages.
    return "retrieve"


def _route_after_grade(state: RAGState) -> Literal["generate", "rewrite"]:
    """Route after grading: generate if relevant docs found, else rewrite."""
    return "generate" if state.retrieved_ok else "rewrite"


def _route_after_ocr(state: RAGState) -> Literal["index", "retrieve", "__end__"]:
    mode = getattr(state, "index_mode", "ocr_index")
    if state.pending_text_paths and mode in {"index", "ocr_index"}:
        return "index"
    if state.collection_name and (state.working_query or state.question):
        return "retrieve"
    return "__end__"


def _route_after_index(state: RAGState) -> Literal["retrieve", "__end__"]:
    # Index node drains pending_text_paths in a single pass, so no need to loop.
    if state.collection_name and (state.working_query or state.question):
        return "retrieve"
    return "__end__"


def _route_after_rewrite(state: RAGState) -> Literal["retrieve", "finalize"]:
    return "retrieve" if state.loop_count < state.max_loops else "finalize"


def _route_after_check(state: RAGState) -> Literal["rewrite", "finalize"]:
    if not state.hallucination_flag:
        return "finalize"
    if state.loop_count >= state.max_loops - 1:
        return "finalize"
    return "rewrite"


async def finalize_node(state: RAGState, runtime: Runtime[Context]) -> Dict:
    if state.abort_reason:
        summary = state.abort_reason
    elif state.answer_draft:
        summary = "✅ RAG 完成，已生成回答草稿。"
    elif state.retrieved_ok:
        summary = "ℹ️ 检索完成，但未生成回答。"
    else:
        summary = "ℹ️ RAG 结束。"
    return {"messages": [AIMessage(content=summary)]}


def build_rag_agent_graph() -> StateGraph[RAGState]:
    builder = StateGraph(RAGState, input_schema=RAGInput, context_schema=Context)

    builder.add_node("init", init_node)
    builder.add_node("ocr_index", ocr_index_node)
    builder.add_node("index", index_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", grade_docs_node)
    builder.add_node("generate", generate_node)
    builder.add_node("check_hallucination", hallucination_check_node)
    builder.add_node("rewrite", rewrite_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge("__start__", "init")
    builder.add_conditional_edges("init", _route_after_init)

    builder.add_conditional_edges("ocr_index", _route_after_ocr)
    builder.add_conditional_edges("index", _route_after_index)

    # New flow: retrieve → grade → {relevant → generate, not relevant → rewrite}
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges("grade", _route_after_grade)

    builder.add_edge("generate", "check_hallucination")
    builder.add_conditional_edges("check_hallucination", _route_after_check)

    builder.add_conditional_edges("rewrite", _route_after_rewrite)

    builder.add_edge("finalize", "__end__")

    return builder.compile(name="RAG Agent")
