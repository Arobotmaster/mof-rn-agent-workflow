"""Assemble Planner/Search/RAG/Memory agents into a HITL research workflow."""

from __future__ import annotations

import pathlib
import sys
from typing import Any, Dict, List, Literal, Optional, TYPE_CHECKING
from datetime import datetime

if __package__ in (None, ""):
    sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph
if TYPE_CHECKING:
    from langgraph.runtime import Runtime
from langgraph.types import Command

from common.context import Context

try:  # pragma: no cover - allow running as script without package context
    from .memory_agent import build_memory_agent_graph
    from .planner_agent import build_planner_agent_graph
    from .rag_agent import build_rag_agent_graph
    from .search_agent import build_search_agent_graph
    from .state import MemoryInput, RAGInput, ResearchInput, ResearchState
except ImportError:  # pragma: no cover
    from research_agent.memory_agent import build_memory_agent_graph
    from research_agent.planner_agent import build_planner_agent_graph
    from research_agent.rag_agent import build_rag_agent_graph
    from research_agent.search_agent import build_search_agent_graph
    from research_agent.state import MemoryInput, RAGInput, ResearchInput, ResearchState


# Compile individual agent graphs for reuse
planner_graph = build_planner_agent_graph()
search_graph = build_search_agent_graph()
rag_graph = build_rag_agent_graph()
memory_graph = build_memory_agent_graph()

def get_context(state: ResearchState, runtime: Any) -> Context:
    """Helper to retrieve context from runtime (preferred) or state."""
    # runtime might be None or a mock; check safely
    if runtime and getattr(runtime, "context", None):
        return runtime.context
    # Fallback to state context or default
    return getattr(state, "context", None) or Context()

# Todo status emoji mapping (aligned with todo_tools.py)
TODO_EMOJI = {
    "pending": "⏳",
    "in_progress": "🔄",
    "awaiting_confirmation": "⏸️",  # 等待用户确认
    "completed": "✅",
}

_PLAN_SENTINEL = object()


def derive_plan_state_updates(
    state: ResearchState,
    updated_todos: Optional[List[Dict[str, Any]]] = None,
    current_task_id: Any = _PLAN_SENTINEL,
) -> Dict[str, Any]:
    """Compute plan-related state adjustments based on todo progress."""

    updates: Dict[str, Any] = {}

    if updated_todos is not None:
        has_todos = bool(updated_todos)
        all_completed = has_todos and all(
            todo.get("status") == "completed" for todo in updated_todos
        )

        if has_todos:
            if all_completed:
                updates.setdefault("plan_status", "completed")
                if current_task_id is _PLAN_SENTINEL:
                    updates.setdefault("current_task_id", None)
                    updates.setdefault("execution_mode", "free")
            else:
                if state.plan_status == "completed":
                    updates["plan_status"] = "active"
        else:
            updates.setdefault("plan_status", "completed")
            if current_task_id is _PLAN_SENTINEL:
                updates.setdefault("current_task_id", None)
                updates.setdefault("execution_mode", "free")

    if current_task_id is not _PLAN_SENTINEL:
        updates["current_task_id"] = current_task_id
        updates["execution_mode"] = "executing" if current_task_id else "free"

    return updates

def mark_todo_completed(
    todos: List[Dict[str, Any]], agent_type: str, keywords: List[str]
) -> tuple[List[Dict[str, Any]], Optional[str]]:
    """Mark the first matching todo as completed.

    Args:
        todos: Current todo list
        agent_type: Agent type to match (e.g., "search", "rag", "memory")
        keywords: List of keywords to match in todo content

    Returns:
        Tuple of (updated todo list, completed todo id or None)
    """
    updated = [dict(todo) for todo in todos]
    completed_id: Optional[str] = None
    for todo in updated:
        if todo.get("status") != "completed" and (
            todo.get("recommended_agent") == agent_type
            or any(keyword in todo.get("content", "") for keyword in keywords)
        ):
            todo["status"] = "completed"
            completed_id = todo.get("id")
            break
    return updated, completed_id

# -- Simple helper: mark the first matching todo as completed and record output --
def finish_todo(
    todos: List[Dict[str, Any]],
    agent_type: str,
    output: str = "",
    require_confirmation: bool = False,
) -> tuple[List[Dict[str, Any]], Optional[str]]:
    """Mark the first matching todo for a specific agent as completed or awaiting_confirmation.

    - Keeps existing behavior stable; only updates the first unfinished todo that
      matches the agent type. Records a completion timestamp and optional output
      (short summary) for better traceability in the UI.
    - If require_confirmation=True, marks as 'awaiting_confirmation' instead of 'completed',
      waiting for user's 'confirm' or 'retry' command.
    """
    updated = [dict(todo) for todo in todos]
    completed_id: Optional[str] = None
    for todo in updated:
        if todo.get("status") not in ("completed", "awaiting_confirmation") and (
            todo.get("recommended_agent") == agent_type
            or agent_type in (todo.get("recommended_agent") or "")
        ):
            # 根据是否需要确认来设置状态
            if require_confirmation:
                todo["status"] = "awaiting_confirmation"
            else:
                todo["status"] = "completed"
            todo["completed_at"] = datetime.now().isoformat()
            if output:
                todo["output"] = output
            completed_id = todo.get("id")
            break
    return updated, completed_id

TOOL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "enable_sequential_thinking": {
        "attr": "enable_sequential_thinking",
        "label": "Sequential Thinking",
        "aliases": [
            "enable_sequential_thinking",
            "sequential",
            "sequential thinking",
            "深度",
            "推理",
        ],
    },
}

# ==================== Planner & Task Agent Nodes ====================

async def planner_agent_node(state: ResearchState, runtime: Any) -> Dict:
    """Planner agent for generating research plans.

    Calls the planner_graph subgraph to generate structured plans with todos.
    """
    ctx = get_context(state, runtime)
    user_messages = [m for m in state.messages if m.type == "human"]
    if not user_messages:
        return {}

    # Normalize last human message into plain text (content may be str or list parts)
    latest_content = user_messages[-1].content
    if isinstance(latest_content, str):
        user_text = latest_content.strip()
    elif isinstance(latest_content, list):
        parts = [
            (p.get("text", "") if isinstance(p, dict) else str(p))
            for p in latest_content
        ]
        user_text = "".join(parts).strip()
    else:
        user_text = str(latest_content).strip()

    # Call planner subgraph
    result = await planner_graph.ainvoke(
        {
            "objective": user_text,
            "context": state.context,
        }
    )

    messages = list(state.messages)
    messages.extend(result.get("messages", []))

    updates: Dict[str, Any] = {
        "objective": user_text,
        "plan_steps": result.get("plan_steps", []),
        "plan_summary": result.get("plan_summary"),
        "key_questions": result.get("key_questions", []),
        "todos": result.get("todos", []),
        "execution_mode": "planning",
        "plan_status": "active",
        "plan_created_at": result.get("plan_created_at"),
        "messages": messages,
    }
    updates["workflow_mode"] = getattr(state, "workflow_mode", getattr(ctx, "execution_mode", "autonomous"))

    # AgentFlow-style: emit a compact "Query Analysis" record to bootstrap the trace
    if getattr(ctx, "agentflow_style_trace", False):
        turn = (state.turn_index or 0) + 1
        analysis_lines = [
            "💭 Query Analysis",
            f"Global Goal: {user_text or '(未提供)'}",
        ]
        # Summarize required skills based on recommended agents in todos
        todos = result.get("todos", []) or []
        agent_set = { (t.get("recommended_agent") or "").lower() for t in todos }
        skills: List[str] = []
        if any("search" in a for a in agent_set):
            skills.append("Web/Paper Search")
        if any("rag" in a for a in agent_set):
            skills.append("RAG Analysis")
        if any("memory" in a for a in agent_set):
            skills.append("Knowledge Memory")
        if skills:
            analysis_lines.append("Required Skills: " + ", ".join(skills))
        index_mode_note = getattr(ctx, "rag_index_mode", "ocr_index")
        analysis_lines.append(f"Index Mode: {index_mode_note}")

        messages.append(AIMessage(content="\n".join(analysis_lines)))
        updates["messages"] = messages
        updates.setdefault("execution_trace", list(state.execution_trace))
        updates["execution_trace"].append(
            {
                "turn": turn,
                "phase": "plan",
                "sub_goal": "Initial query analysis",
                "selected_agent": "planner",
                "tool_context": ctx.model,
                "timestamp": datetime.now().isoformat(),
            }
        )
        updates["turn_index"] = turn

    return updates

# NOTE: task_agent has been removed; human_router calls task tools directly.

async def search_agent_node(state: ResearchState, runtime: Any) -> Dict:
    search_topic = state.search_query_override or state.objective
    ctx = get_context(state, runtime)

    # 轮次上限：优先使用 Context.default_search_max_rounds，其次回退到 default_search_max_queries
    max_queries = getattr(state, "max_search_queries", None)
    if not isinstance(max_queries, int) or max_queries <= 0:
        ctx_rounds = getattr(ctx, "default_search_max_rounds", None)
        if isinstance(ctx_rounds, int) and ctx_rounds > 0:
            max_queries = ctx_rounds
        else:
            max_queries = ctx.default_search_max_queries

    max_paper_results = getattr(state, "max_paper_results", None)
    if not isinstance(max_paper_results, int) or max_paper_results <= 0:
        max_paper_results = ctx.default_search_max_paper_results

    max_web_results = getattr(state, "max_web_results", None)
    if not isinstance(max_web_results, int) or max_web_results <= 0:
        max_web_results = ctx.default_search_max_web_results or ctx.max_search_results

    # AgentFlow-style pre-execution note
    messages_preface: List[AIMessage] = []
    sub_goal_text = None
    if getattr(ctx, "agentflow_style_trace", False):
        # Try to use current todo content as sub-goal when executing within a plan
        sub_goal_text = None
        if state.current_task_id and state.todos:
            for t in state.todos:
                if t.get("id") == state.current_task_id:
                    sub_goal_text = t.get("content") or t.get("deliverable")
                    break
        sub_goal_text = sub_goal_text or (state.search_query_override or state.objective)
        ctx_str = (
            f"rounds={max_queries}, web_top_k={max_web_results}, paper_top_k={max_paper_results}"
        )
        messages_preface.append(
            AIMessage(
                content=(
                    "🎯 Step: Planner → Action Prediction\n"
                    f"Sub-goal: {sub_goal_text}\n"
                    "Selected Tool: search_agent (web+paper)\n"
                    f"Context: {ctx_str}"
                )
            )
        )
        # Command generation preview
        cmd_preview = (
            "search_graph.ainvoke({objective, context, plan_steps, key_questions, "
            "search_query_override, use_web_search, use_paper_search, max_queries, "
            "max_web_results, max_paper_results})"
        )
        messages_preface.append(
            AIMessage(content=f"📋 Command Generation: {cmd_preview}")
        )

    result = await search_graph.ainvoke(
        {
            "objective": search_topic,
            "context": state.context,
            "plan_steps": state.plan_steps,
            "key_questions": state.key_questions,
            "search_query_override": getattr(state, "search_query_override", None),
            "use_web_search": getattr(state, "use_web_search", True),
            "use_paper_search": getattr(state, "use_paper_search", True),
            "max_queries": max_queries,
            "max_web_results": max_web_results,
            "max_paper_results": max_paper_results,
        }
    )
    messages = list(state.messages)
    if messages_preface:
        messages.extend(messages_preface)
    messages.extend(result.get("messages", []))

    # Mark todo completed for search, with a short result summary
    summary = (
        f"结果 {len(result.get('search_results', []))} 条，"
        f"已保存 {len(result.get('saved_files', []))} 个文件"
    )
    require_confirmation = getattr(ctx, "require_task_confirmation", False)
    updated_todos, completed_id = finish_todo(
        state.todos, agent_type="search", output=summary, require_confirmation=require_confirmation
    )

    # Derive plan state updates based on todos
    plan_updates = derive_plan_state_updates(
        state, updated_todos=updated_todos, current_task_id=completed_id
    )
    
    update_payload = {
        "messages": messages,
        "search_queries": result.get("search_queries", []),
        "search_results": result.get("search_results", []),
        "saved_files": state.saved_files + result.get("saved_files", []),
        "todos": updated_todos,
        **plan_updates,
    }
    update_payload["workflow_mode"] = getattr(state, "workflow_mode", "autonomous")
    update_payload["last_router_hint"] = None

    if getattr(state, "search_query_override", None):
        update_payload["search_query_override"] = None

    # ========== AgentFlow 验证信号记录 ==========
    verification_signal = result.get("verification_signal")
    if verification_signal:
        update_payload["last_verification_signal"] = verification_signal
        update_payload.setdefault("verification_history", []).append(verification_signal)

    # AgentFlow-style verifier and trace
    if getattr(ctx, "agentflow_style_trace", False):
        turn = (state.turn_index or 0) + 1
        n_results = len(result.get("search_results", []))
        n_files = len(result.get("saved_files", []))
        exec_summary = f"results={n_results}, saved_files={n_files}"
        
        # 使用验证信号的状态（如果有）
        if verification_signal:
            status = verification_signal["status"]
            notes = verification_signal["reasoning"]
        else:
            # 回退到原有逻辑
            strict = bool(getattr(ctx, "agentflow_verifier_strict", False))
            status: Literal["pass", "revise"]
            if n_results >= 1:
                status = "pass"
            else:
                status = "revise"
            if strict and n_results < 3:
                status = "revise"
            notes = (
                "Sufficient results. Proceed to synthesis or RAG."
                if status == "pass"
                else "Too few results. Consider broadening queries or enabling web+paper search."
            )

        update_payload.setdefault("execution_trace", list(state.execution_trace))
        update_payload["execution_trace"].extend(
            [
                {
                    "turn": turn,
                    "phase": "execute",
                    "sub_goal": sub_goal_text or search_topic,
                    "selected_agent": "search",
                    "tool_context": (
                        f"rounds={max_queries}, web_top_k={max_web_results}, paper_top_k={max_paper_results}"
                    ),
                    "result_summary": exec_summary,
                    "timestamp": datetime.now().isoformat(),
                },
                {
                    "turn": turn,
                    "phase": "verify",
                    "sub_goal": sub_goal_text or search_topic,
                    "selected_agent": "search",
                    "verification_status": status,
                    "verification_notes": notes,
                    "timestamp": datetime.now().isoformat(),
                },
            ]
        )
        update_payload["turn_index"] = turn

    return update_payload

async def rag_agent_node(state: ResearchState, runtime: Any) -> Dict:
    ctx = get_context(state, runtime)
    context_index_mode = str(getattr(ctx, "rag_index_mode", "ocr_index")).lower()
    index_paths = state.rag_index_paths
    collection_name = state.rag_collection_name
    has_question = bool(state.rag_question)
    index_only = bool(
        index_paths
        and not has_question
        and not collection_name
        and context_index_mode != "disabled"
    )

    if index_only:
        question = ""
    else:
        question = state.rag_question or (
            state.key_questions[0] if state.key_questions else state.objective
        )

    pre_msgs: List[AIMessage] = []
    sub_goal_text = None
    if getattr(ctx, "agentflow_style_trace", False):
        # Try to use current todo content
        if state.current_task_id and state.todos:
            for t in state.todos:
                if t.get("id") == state.current_task_id:
                    sub_goal_text = t.get("content") or t.get("deliverable")
                    break
        sub_goal_text = sub_goal_text or (question or state.objective)
        operation = "index" if index_only else "retrieve"
        ctx_str = f"collection={collection_name or '(auto)'}, grading={state.rag_use_grading}, op={operation}"
        pre_msgs.append(
            AIMessage(
                content=(
                    "🎯 Step: Planner → Action Prediction\n"
                    f"Sub-goal: {sub_goal_text}\n"
                    "Selected Tool: rag_agent\n"
                    f"Context: {ctx_str}"
                )
            )
        )
        # Command preview
        cmd_preview = (
            "rag_graph.ainvoke(RAGInput(question, collection_name, index_paths, use_grading, index_mode))"
        )
        pre_msgs.append(AIMessage(content=f"📋 Command Generation: {cmd_preview}"))

    rag_state = await rag_graph.ainvoke(
        RAGInput(
            question=question,
            collection_name=collection_name,
            index_paths=index_paths,
            use_grading=state.rag_use_grading,
            index_mode=getattr(ctx, "rag_index_mode", "ocr_index"),
        )
    )
    messages = list(state.messages)
    if pre_msgs:
        messages.extend(pre_msgs)
    messages.extend(rag_state.get("messages", []))

    summary_message = None
    resulting_collection = rag_state.get("collection_name") or collection_name
    abort_reason = rag_state.get("abort_reason")
    index_performed = bool(rag_state.get("index_performed"))

    if index_only and index_performed:
        summary_message = AIMessage(
            content=f"📦 RAG 索引完成: collection = {resulting_collection or '(未返回集合名)'}"
        )
    elif not index_only:
        summary_lines = [
            f"📚 RAG 回答: {question or '(未提供)'}",
            rag_state.get("answer_draft") or "暂未检索到有效答案",
        ]
        if rag_state.get("retrieved_sources"):
            summary_lines.append(
                "来源: " + ", ".join(rag_state.get("retrieved_sources", []))
            )
        if rag_state.get("hallucination_flag"):
            summary_lines.append(
                f"⚠️ 可能存在幻觉: {rag_state.get('hallucination_reason')}"
            )
        if abort_reason:
            summary_lines.append(abort_reason)
        summary_message = AIMessage(content="\n".join(summary_lines))

    if summary_message:
        messages.append(summary_message)

    # Mark todo completed when we produced an answer (not for indexing-only)
    updated_todos = state.todos
    completed_id: Optional[str] = None
    if not index_only and not abort_reason:
        answer_summary = rag_state.get("answer_draft") or ""
        require_confirmation = getattr(ctx, "require_task_confirmation", False)
        updated_todos, completed_id = finish_todo(
            state.todos, agent_type="rag", output=answer_summary, require_confirmation=require_confirmation
        )

    update_payload: Dict[str, Any] = {
        "rag_question": question,
        "rag_answer": rag_state.get("answer_draft"),
        "rag_sources": rag_state.get("retrieved_sources", []),
        "rag_hallucination_flag": rag_state.get("hallucination_flag"),
        "rag_hallucination_reason": rag_state.get("hallucination_reason"),
        "rag_collection_name": resulting_collection,
        "todos": updated_todos,
        "messages": messages,
        "index_mode": rag_state.get("index_mode") or getattr(ctx, "rag_index_mode", "ocr_index"),
        "rag_abort_reason": abort_reason,
        "rag_index_paths": None if (abort_reason or index_performed) else index_paths,
    }
    update_payload["workflow_mode"] = getattr(state, "workflow_mode", "autonomous")

    current_task_update = _PLAN_SENTINEL
    if completed_id and state.current_task_id == completed_id:
        current_task_update = None

    plan_updates = derive_plan_state_updates(state, updated_todos, current_task_update)
    update_payload.update(plan_updates)
    update_payload["last_router_hint"] = None

    # ========== AgentFlow 验证信号记录 ==========
    verification_signal = rag_state.get("verification_signal")
    if verification_signal:
        update_payload["last_verification_signal"] = verification_signal
        update_payload.setdefault("verification_history", []).append(verification_signal)

    # AgentFlow-style verifier and trace
    if getattr(ctx, "agentflow_style_trace", False):
        turn = (state.turn_index or 0) + 1
        ans = rag_state.get("answer_draft")
        hallu = rag_state.get("hallucination_flag")
        
        # 使用验证信号的状态（如果有）
        if verification_signal:
            status = verification_signal["status"]
            notes = verification_signal["reasoning"]
        else:
            # 回退到原有逻辑
            status: Literal["pass", "revise"] = "pass" if ans else "revise"
            if hallu:
                status = "revise"
            notes = (
                "Answer drafted; consider storing key takeaways to memory."
                if status == "pass"
                else (rag_state.get("hallucination_reason") or "Insufficient evidence; adjust question or index more docs.")
            )
        update_payload.setdefault("execution_trace", list(state.execution_trace))
        update_payload["execution_trace"].extend(
            [
                {
                    "turn": turn,
                    "phase": "execute",
                    "sub_goal": sub_goal_text or question,
                    "selected_agent": "rag",
                    "tool_context": f"collection={resulting_collection}, grading={state.rag_use_grading}",
                    "result_summary": ("ok" if ans else "no_answer"),
                    "timestamp": datetime.now().isoformat(),
                },
                {
                    "turn": turn,
                    "phase": "verify",
                    "sub_goal": sub_goal_text or question,
                    "selected_agent": "rag",
                    "verification_status": status,
                    "verification_notes": notes,
                    "timestamp": datetime.now().isoformat(),
                },
            ]
        )
        update_payload["turn_index"] = turn

    return update_payload

async def memory_agent_node(state: ResearchState, runtime: Any) -> Dict:
    """调用 memory_agent 处理记忆存储/检索

    memory_agent 会自动推断 namespace 和 key,无需手动设置
    """
    ctx = get_context(state, runtime)
    observation = state.memory_observation or state.rag_answer

    # 构建 metadata 传递上下文信息用于智能推断
    metadata = {
        "objective": state.objective,
        "plan_summary": state.plan_summary,
    }

    # Pre-execution block
    pre_msgs: List[AIMessage] = []
    sub_goal_text = None
    if getattr(ctx, "agentflow_style_trace", False):
        if state.current_task_id and state.todos:
            for t in state.todos:
                if t.get("id") == state.current_task_id:
                    sub_goal_text = t.get("content") or t.get("deliverable")
                    break
        sub_goal_text = sub_goal_text or (observation or state.objective)
        ctx_str = f"namespace={'.'.join(list(state.memory_namespace) or []) or '(auto)'}"
        pre_msgs.append(
            AIMessage(
                content=(
                    "🎯 Step: Planner → Action Prediction\n"
                    f"Sub-goal: {sub_goal_text}\n"
                    "Selected Tool: memory_agent\n"
                    f"Context: {ctx_str}"
                )
            )
        )
        pre_msgs.append(
            AIMessage(content="📋 Command Generation: memory_graph.ainvoke(MemoryInput(...))")
        )

    memory_state = await memory_graph.ainvoke(
        MemoryInput(
            namespace=list(state.memory_namespace) if state.memory_namespace else [],
            key=state.memory_key or "",
            new_observation=observation,
            query=state.memory_query,
            default="",
            metadata=metadata,
            require_confirmation=state.memory_require_confirmation,
        )
    )
    messages = list(state.messages)
    if pre_msgs:
        messages.extend(pre_msgs)
    messages.extend(memory_state.get("messages", []))
    summary = "🧠 记忆更新已保存。" if memory_state.get("updated_content") else "🧠 记忆读取完成。"
    if memory_state.get("confidence") is not None:
        summary += f" 置信度: {memory_state.get('confidence'):.2f}"
    messages.append(AIMessage(content=summary))

    # Mark todo completed for memory, attach updated content as output
    require_confirmation = getattr(ctx, "require_task_confirmation", False)
    updated_todos, completed_id = finish_todo(
        state.todos,
        agent_type="memory",
        output=memory_state.get("updated_content") or "",
        require_confirmation=require_confirmation,
    )

    update_payload: Dict[str, Any] = {
        "memory_updated_content": memory_state.get("updated_content"),
        "memory_confidence": memory_state.get("confidence"),
        "todos": updated_todos,
        "messages": messages,
    }
    update_payload["workflow_mode"] = getattr(state, "workflow_mode", "autonomous")

    current_task_update = _PLAN_SENTINEL
    if completed_id and state.current_task_id == completed_id:
        current_task_update = None

    plan_updates = derive_plan_state_updates(state, updated_todos, current_task_update)
    update_payload.update(plan_updates)
    update_payload["last_router_hint"] = None

    # AgentFlow-style verifier and trace
    if getattr(ctx, "agentflow_style_trace", False):
        turn = (state.turn_index or 0) + 1
        updated = bool(memory_state.get("updated_content"))
        status: Literal["pass", "revise"] = "pass" if updated else "revise"
        notes = (
            "Memory updated; this will refine future planning and verification."
            if updated
            else "Nothing stored. Provide a concrete observation or skip memory update."
        )
        update_payload.setdefault("execution_trace", list(state.execution_trace))
        update_payload["execution_trace"].extend(
            [
                {
                    "turn": turn,
                    "phase": "execute",
                    "sub_goal": sub_goal_text or observation,
                    "selected_agent": "memory",
                    "tool_context": ctx_str if 'ctx_str' in locals() else None,
                    "result_summary": ("updated" if updated else "no_change"),
                    "timestamp": datetime.now().isoformat(),
                },
                {
                    "turn": turn,
                    "phase": "verify",
                    "sub_goal": sub_goal_text or observation,
                    "selected_agent": "memory",
                    "verification_status": status,
                    "verification_notes": notes,
                    "timestamp": datetime.now().isoformat(),
                },
            ]
        )
        update_payload["turn_index"] = turn

    return update_payload

async def _human_router(state: ResearchState, runtime: Any) -> Command[Literal["planner_agent", "search_agent", "rag_agent", "memory_agent", "__end__"]]:
    """Human-in-the-loop router: 人类监督的多轮对话决策中心

    交互逻辑:
    1. 用户直接在 messages 中输入问题/指令
    2. router 提取用户输入，展示当前状态
    3. 解析输入: 关键词 → 执行 agent / 普通对话 → router 回答
    4. 循环往复，逐步达成目标

    REFACTORED: Uses helper functions from router_helpers.py for maintainability
    """
    from research_agent.router_helpers import (
        ToolSettingsManager,
        extract_user_input_and_check_duplicate,
        generate_proactive_suggestion,
        handle_complete_task_command,
        handle_task_confirmation_command,
        handle_general_conversation,
        handle_todo_list_command,
        handle_tool_status_command,
        handle_tool_toggle_commands,
        render_status_dashboard,
        route_to_agent,
        dispatch_task_command,
    )

    ctx = get_context(state, runtime)
    messages = list(state.messages)

    # 1. Sync tool settings
    tool_manager = ToolSettingsManager(TOOL_CONFIGS)
    current_tool_settings = tool_manager.sync_settings(state, runtime)
    tool_updates = tool_manager.updates

    workflow_mode = getattr(ctx, "execution_mode", "autonomous")
    raw_index_mode = getattr(ctx, "rag_index_mode", None)
    index_mode_code = str(raw_index_mode).lower() if raw_index_mode is not None else None
    # Persist current index mode preference on state for downstream agents/suggestions
    if getattr(state, "rag_index_mode_pref", None) != index_mode_code:
        setattr(state, "rag_index_mode_pref", index_mode_code)

    def make_update(extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "messages": messages,
            "workflow_mode": workflow_mode,
            "rag_index_mode_pref": index_mode_code,
        }
        payload.update(tool_updates)
        if extra:
            payload.update(extra)
        return payload

    # ========== 方案 B：human_in_loop 模式验证信号提示 ==========
    if workflow_mode == "human_in_loop" and state.last_verification_signal:
        verification = state.last_verification_signal
        
        if verification["status"] == "revise":
            hint = verification.get("next_step_hint")
            reasoning = verification.get("reasoning", "")
            
            # 生成友好的建议消息
            suggestion_lines = [
                "💡 **AgentFlow 质量检测**",
                f"📊 评估结果：{reasoning}",
            ]
            
            if hint:
                if hint == "切换到 web 搜索":
                    suggestion_lines.append("👉 **建议操作**：使用 `search <查询内容>` 并确保启用 web 搜索")
                elif hint == "切换到 paper 搜索":
                    suggestion_lines.append("👉 **建议操作**：使用 `search <查询内容>` 并确保启用 paper 搜索")
                elif hint == "rewrite_query":
                    suggestion_lines.append("👉 **建议操作**：RAG 已自动重写查询并重试")
                else:
                    suggestion_lines.append(f"👉 **建议操作**：{hint}")
            
            messages.append(AIMessage(content="\n".join(suggestion_lines)))
            # 清除验证信号，避免重复提示
            return Command(goto="__end__", update=make_update({"last_verification_signal": None}))
        
        elif verification["status"] == "fail":
            messages.append(AIMessage(content=f"❌ **任务失败**：{verification['reasoning']}"))
            return Command(goto="__end__", update=make_update({"last_verification_signal": None}))
    user_text, human_count, already_processed = extract_user_input_and_check_duplicate(state)

    if not user_text:
        messages.append(AIMessage(content="等待您的输入..."))
        return Command(goto="__end__", update=make_update())

    # Allow autonomous workflows to continue processing even without new human input
    if already_processed and workflow_mode == "autonomous":
        todos = list(state.todos or [])
        pending_exists = any(todo.get("status") != "completed" for todo in todos)
        plan_active = getattr(state, "plan_status", "active") == "active"
        if plan_active and pending_exists:
            already_processed = False

    # 3. Render status dashboard
    tool_summary = tool_manager.format_summary()
    mode_label = "自主规划执行" if workflow_mode == "autonomous" else "人工确认模式"
    index_mode_label: Optional[str] = None
    if raw_index_mode is not None:
        index_mode_map = {
            "ocr": "OCR 索引",
            "index": "文本索引",
            "ocr_index": "OCR+文本索引",
            "disabled": "索引已禁用",
        }
        index_mode_label = index_mode_map.get(str(raw_index_mode).lower(), str(raw_index_mode))

    status_msg = render_status_dashboard(
        state,
        tool_summary,
        workflow_mode_label=mode_label,
        rag_index_mode=index_mode_label,
    )
    messages.append(AIMessage(content=status_msg))

    # 4. Check if already processed
    if already_processed:
        messages.append(
            AIMessage(content="🔄 当前指令已执行完毕，如需继续请输入新的问题或任务指令。")
        )
        return Command(
            goto="__end__",
            update=make_update(
                {
                    "last_processed_user_text": user_text,
                    "processed_human_messages": human_count,
                }
            ),
        )

    # 5. Handle task execution directly in router (fast path)
    task_result = dispatch_task_command(user_text, state, runtime)
    if task_result is not None:
        # Tool may return Command or plain updates/messages
        if isinstance(task_result, Command):
            # merge sync updates along with messages before jumping
            upd = make_update()
            if task_result.update:
                upd.update(task_result.update)
            return Command(goto=task_result.goto or "__end__", update=upd)
        else:
            # dict updates (e.g., list_all_tasks/get_current_task)
            msg_updates = task_result if isinstance(task_result, dict) else {}
            payload = make_update(msg_updates)
            return Command(goto="__end__", update=payload)

    # 6. Handle built-in commands (tool toggle, status, todos)
    # Tool toggle commands
    tool_toggle_response = handle_tool_toggle_commands(
        user_text, TOOL_CONFIGS, tool_manager, runtime
    )
    if tool_toggle_response:
        messages.append(AIMessage(content=tool_toggle_response))
        return Command(
            goto="__end__",
            update=make_update({
                "last_processed_user_text": user_text,
                "processed_human_messages": human_count,
            }),
        )

    # Tool status query
    tool_status_response = handle_tool_status_command(
        user_text, TOOL_CONFIGS, current_tool_settings
    )
    if tool_status_response:
        messages.append(AIMessage(content=tool_status_response))
        return Command(
            goto="__end__",
            update=make_update({
                "last_processed_user_text": user_text,
                "processed_human_messages": human_count,
            }),
        )

    # Todo list query
    todo_list_response = handle_todo_list_command(user_text, state)
    if todo_list_response:
        messages.append(AIMessage(content=todo_list_response))
        return Command(
            goto="__end__",
            update=make_update({
                "last_processed_user_text": user_text,
                "processed_human_messages": human_count,
            }),
        )

    # Complete task command
    complete_task_result = handle_complete_task_command(user_text, state)
    if complete_task_result:
        message, state_update = complete_task_result
        messages.append(AIMessage(content=message))
        extra_update = {
            "last_processed_user_text": user_text,
            "processed_human_messages": human_count,
        }
        if state_update:
            extra_update.update(state_update)
        return Command(
            goto="__end__",
            update=make_update(extra_update),
        )

    # Task confirmation command (confirm/retry for awaiting_confirmation tasks)
    confirmation_result = handle_task_confirmation_command(user_text, state)
    if confirmation_result:
        message, state_update = confirmation_result
        messages.append(AIMessage(content=message))
        extra_update = {
            "last_processed_user_text": user_text,
            "processed_human_messages": human_count,
        }
        if state_update:
            extra_update.update(state_update)
        return Command(
            goto="__end__",
            update=make_update(extra_update),
        )

    # 7. Check for todo cleanup
    all_todos = list(state.todos)
    pending_todos = [todo for todo in all_todos if todo.get("status") != "completed"]
    if all_todos and not pending_todos:
        messages.append(AIMessage(content="🎉 所有计划任务已完成，清空待办列表。"))
        return Command(
            goto="__end__",
            update=make_update({
                "todos": [],
                "last_processed_user_text": user_text,
                "processed_human_messages": human_count,
            }),
        )

    suggestion = generate_proactive_suggestion(state)

    # 8. Route to agent (using improved matching with exclusions)
    agent_route = route_to_agent(user_text, state)

    if agent_route:
        agent_name, agent_updates = agent_route

        # Check for task_agent special case
        if agent_name == "task_agent" and not (state.todos and state.plan_status == "active"):
            # Check if user also mentioned planner
            user_lower = user_text.lower()
            planner_requested = any(kw in user_lower for kw in ["planner", "计划", "规划"])
            if not planner_requested:
                messages.append(
                    AIMessage(content="⚠️ 当前没有活跃计划，请先调用 planner 制定任务清单。")
                )
                return Command(
                    goto="__end__",
                    update=make_update({
                        "last_processed_user_text": user_text,
                        "processed_human_messages": human_count,
                    }),
                )
            # Fall through to conversation handler

        if agent_name:
            action_name = agent_name.replace("_agent", "")
            messages.append(AIMessage(content=f"✅ 调用 {action_name}"))

            update_dict: Dict[str, Any] = {"messages": messages, "workflow_mode": workflow_mode}
            update_dict.update(tool_updates)
            update_dict.update(agent_updates)
            update_dict["last_decision"] = agent_name
            update_dict["last_processed_user_text"] = user_text
            update_dict["processed_human_messages"] = human_count
            update_dict["last_router_hint"] = None

            return Command(goto=agent_name, update=update_dict)

    if suggestion:
        messages.append(AIMessage(content=suggestion.message))
        extra_update: Dict[str, Any] = {
            "last_router_hint": suggestion.hint_id,
            "last_processed_user_text": user_text,
            "processed_human_messages": human_count,
        }
        if suggestion.updates:
            extra_update.update(suggestion.updates)

        if (
            workflow_mode == "autonomous"
            and suggestion.agent
            and suggestion.auto_invoke
        ):
            extra_update["last_decision"] = suggestion.agent
            update_dict = make_update(extra_update)
            update_dict["messages"] = messages
            return Command(goto=suggestion.agent, update=update_dict)

        return Command(
            goto="__end__",
            update=make_update(extra_update),
        )

    # 9. MCP tool placeholder (sequential-thinking)
    user_lower = user_text.lower()
    if "sequential" in user_lower or "深度" in user_lower or "推理" in user_lower:
        messages.append(AIMessage(content="🧠 启动深度推理 (sequential-thinking MCP 工具)"))
        # TODO: 实际调用 MCP sequential-thinking 工具
        messages.append(AIMessage(content="[MCP 工具调用待实现]"))
        return Command(goto="__end__", update=make_update({
            "last_processed_user_text": user_text,
            "processed_human_messages": human_count,
        }))

    # 10. General conversation fallback
    response = await handle_general_conversation(user_text, state, runtime)
    messages.append(response)

    return Command(goto="__end__", update=make_update({
        "last_processed_user_text": user_text,
        "processed_human_messages": human_count,
    }))

def build_research_graph() -> StateGraph[ResearchState]:
    builder = StateGraph(ResearchState, input_schema=ResearchInput, context_schema=Context)

    # 添加节点
    builder.add_node("human_router", _human_router)
    builder.add_node("planner_agent", planner_agent_node)
    builder.add_node("search_agent", search_agent_node)
    builder.add_node("rag_agent", rag_agent_node)
    builder.add_node("memory_agent", memory_agent_node)

    # 入口：每次都从 human_router 开始
    builder.add_edge("__start__", "human_router")

    # 所有 Agent 执行完后返回 human_router
    builder.add_edge("planner_agent", "human_router")
    builder.add_edge("search_agent", "human_router")
    builder.add_edge("rag_agent", "human_router")
    builder.add_edge("memory_agent", "human_router")

    return builder.compile(name="Research Agent Workflow")

# Precompiled instances for convenience
research_graph = build_research_graph()
graph = research_graph
