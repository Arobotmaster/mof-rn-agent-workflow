"""Memory agent with long-term store integration via HybridStore.

Implements get_memory/search/update workflow inspired by agents-from-scratch/Memory.md.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore, Item

from common.context import Context
from common.prompts import (
    build_memory_merge_decision_prompt,
    build_memory_namespace_prompt,
    build_memory_update_system_prompt,
)
from common.utils import load_chat_model

from .state import MemoryInput, MemoryState
try:  # pragma: no cover
    from common.hybrid_store import HybridStore
except ImportError:  # pragma: no cover
    from hybrid_store import HybridStore

# ---- Predefined Memory Namespaces ----

# 预定义记忆空间: 用于 MOF-HTCS 研究场景
NAMESPACES = {
    "screening_criteria": ("research_agent", "screening_criteria"),  # MOF 筛选标准
    "literature_insights": ("research_agent", "literature_insights"), # 文献关键发现
    "expert_preferences": ("research_agent", "expert_preferences"),   # 专家偏好/经验
    "session_context": ("research_agent", "session_context"),        # 当前会话上下文
}

NAMESPACE_DESCRIPTIONS = {
    "screening_criteria": "MOF材料筛选标准相关(孔径、比表面积等)",
    "literature_insights": "文献中的关键发现和数据",
    "expert_preferences": "研究者的偏好和经验总结",
    "session_context": "当前研究会话的临时上下文",
}

# ---- Helper types ----


class NamespaceKeyInference(BaseModel):
    """Structured output for namespace/key inference."""

    category: str = Field(
        description="推断出的记忆类别 key，例如 screening_criteria / literature_insights 等"
    )
    chain_of_thought: str = Field(
        description="推理过程: 分析用户输入属于哪类记忆"
    )
    key: str = Field(
        description="记忆键名,简洁的英文标识符,如 co2_capture_criteria, temperature_stability"
    )
    search_query: str = Field(
        description="用于语义检索的查询词,提取核心关键词,如 'CO2捕获 MOF筛选标准'"
    )
    query_all_namespaces: bool = Field(
        default=False,
        description="是否需要跨所有命名空间检索（用户问'所有记忆'、'有哪些记忆'等元查询时为 true）"
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="推断置信度 (0.0-1.0)",
    )


class MemoryUpdateSchema(BaseModel):
    """Structured output for memory updates."""

    chain_of_thought: str = Field(
        description="Reasoning steps used to integrate the new observation with existing memory",
    )
    conflict_detected: bool = Field(
        description="True if the new observation conflicts with existing memory"
    )
    conflict_resolution: Optional[str] = Field(
        default=None,
        description="If conflict exists, describe how it is resolved",
    )
    merge_strategy: Literal["replace", "merge", "append"] = Field(
        description="Strategy used to integrate the new observation"
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score for the updated memory",
    )
    user_preferences: str = Field(
        description="Updated memory content after applying the new observation",
    )

# ---- Utility functions ----


def _to_namespace(parts: Sequence[str]) -> Tuple[str, ...]:
    return tuple(part.strip() for part in parts if part.strip())


def _format_memory_item(item: Optional[Item], default: str) -> str:
    if item and item.value:
        return str(item.value.get("content") or default or "")
    return default or ""


def _summarize_search_results(results: List[Dict[str, object]], limit: int = 3) -> str:
    if not results:
        return "(无)"
    lines: List[str] = []
    for idx, res in enumerate(results[:limit], start=1):
        value = res.get("value") or {}
        content = value.get("content") if isinstance(value, dict) else value
        preview = str(content) if content is not None else ""
        if len(preview) > 200:
            preview = preview[:200] + "..."
        score = res.get("score")
        score_txt = f"{score:.3f}" if isinstance(score, (float, int)) else "n/a"
        lines.append(
            f"#{idx} key={res.get('key')} score={score_txt}\n{preview}"
        )
    return "\n\n".join(lines)


def _format_search_results_for_display(results: List[Dict[str, object]]) -> str:
    """格式化 search_results 用于用户友好展示"""
    if not results:
        return "未找到任何记忆"

    lines: List[str] = []
    for idx, res in enumerate(results, start=1):
        key = res.get("key", "unknown")
        value = res.get("value") or {}
        namespace_str = res.get("namespace")  # 跨 namespace 检索时会有此字段
        category = res.get("category")  # 跨 namespace 检索时会有此字段

        # 提取记忆内容
        if isinstance(value, dict):
            content = value.get("content", "")
            updated_at = value.get("updated_at", "")
            confidence = value.get("confidence")
        else:
            content = str(value)
            updated_at = ""
            confidence = None

        # 截断过长内容
        content_preview = content if len(content) <= 300 else content[:300] + "..."

        # 构建展示块
        entry_lines = [f"**{idx}. {key}**"]
        if namespace_str:
            entry_lines.append(f"   命名空间: {namespace_str} ({category})")
        if updated_at:
            entry_lines.append(f"   更新时间: {updated_at[:19]}")  # 截取 YYYY-MM-DD HH:MM:SS
        if confidence is not None:
            entry_lines.append(f"   置信度: {confidence:.2f}")
        entry_lines.append(f"   内容: {content_preview}")

        lines.append("\n".join(entry_lines))

    return "\n\n".join(lines)


class MergeDecision(BaseModel):
    """判断是否需要合并/更新记忆的结构化输出"""

    chain_of_thought: str = Field(
        description="推理过程: 分析新观察与现有记忆的关系"
    )
    action: Literal["return_existing", "merge_update", "create_new"] = Field(
        description="决策: return_existing(返回现有记忆), merge_update(合并更新), create_new(创建新记忆)"
    )
    target_key: Optional[str] = Field(
        default=None,
        description="如果是 merge_update，指定要更新的记忆 key (从 search 结果中选择)"
    )
    reason: str = Field(
        description="决策理由: 为什么做出这个选择"
    )


# ---- Nodes ----


async def infer_namespace_key_node(state: MemoryState, runtime: Runtime[Context]) -> Dict:
    """智能推断 namespace 和 key (如果用户未提供)"""
    
    # ========== 方案B：Planner 旁路（显式决策） ==========
    # 如果 Planner 显式指定了 namespace 和 key，跳过自动推断
    if state.explicit_namespace is not None and state.explicit_key is not None:
        inferred_namespace = tuple(state.explicit_namespace)
        inferred_key = state.explicit_key
        
        summary_lines = [
            "🧠 记忆参数（Planner 显式决策）",
            f"- Namespace: {'.'.join(inferred_namespace)}",
            f"- Key: {inferred_key}",
        ]
        
        return {
            "namespace": inferred_namespace,
            "key": inferred_key,
            "query_all_namespaces": False,
            "messages": [AIMessage(content="\n".join(summary_lines))],
        }
    
    # ========== 原有自动推断逻辑 ==========

    # 如果已经有 namespace 和 key,直接跳过
    if state.namespace and state.key:
        return {
            "messages": [
                AIMessage(content=f"Using provided namespace={'.'.join(state.namespace)} key={state.key}")
            ]
        }

    # 如果没有观察内容,无法推断
    if not state.new_observation:
        # 使用默认命名空间
        default_ns = NAMESPACES["session_context"]
        default_key = "general_context"
        return {
            "namespace": default_ns,
            "key": default_key,
            "messages": [
                AIMessage(content=f"⚠️ 未提供观察内容,使用默认空间: {'.'.join(default_ns)}::{default_key}")
            ]
        }

    # 获取 model 配置,处理 context 可能为 None 的情况
    model_name = os.environ.get("MODEL", "siliconflow:zai-org/GLM-4.6")  # 从环境变量获取默认模型
    if runtime.context and hasattr(runtime.context, 'model'):
        model_name = runtime.context.model

    # 构建推断提示词
    model = load_chat_model(model_name)
    inference_model = model.with_structured_output(NamespaceKeyInference)

    metadata_context: Optional[str] = None
    if state.metadata:
        obj = state.metadata.get("objective", "")
        plan = state.metadata.get("plan_summary", "")
        if obj or plan:
            metadata_context = (
                "当前研究上下文:\n"
                f"- 目标: {obj}\n"
                f"- 计划: {plan}"
            )

    prompt = build_memory_namespace_prompt(
        observation=state.new_observation,
        category_descriptions=NAMESPACE_DESCRIPTIONS,
        metadata_context=metadata_context,
    )

    result = await inference_model.ainvoke([{"role": "user", "content": prompt}])

    # 验证并应用推断结果
    if result.category not in NAMESPACES:
        # 回退到默认类别
        result.category = "session_context"
        result.confidence = 0.3

    inferred_namespace = NAMESPACES[result.category]
    inferred_key = result.key
    search_query = result.search_query
    query_all = result.query_all_namespaces

    messages = [
        AIMessage(content=f"🧠 智能推断记忆空间:\n"
                         f"  类别: {result.category}\n"
                         f"  命名空间: {'.'.join(inferred_namespace)}\n"
                         f"  键名: {inferred_key}\n"
                         f"  检索词: {search_query}\n"
                         f"  {'🌐 跨所有命名空间检索' if query_all else ''}\n"
                         f"  置信度: {result.confidence:.2f}\n"
                         f"  推理: {result.chain_of_thought}")
    ]

    return {
        "namespace": inferred_namespace,
        "key": inferred_key,
        "query": search_query,  # 自动设置 query 用于后续 search
        "query_all_namespaces": query_all,  # 传递跨 namespace 检索标记
        "messages": messages,
    }




async def decide_merge_node(state: MemoryState, runtime: Runtime[Context]) -> Dict:
    """判断是否需要合并更新记忆

    前提：此节点只在有 new_observation 时才被调用
    """
    
    # ========== 方案B：Planner 旁路（显式决策） ==========
    # 如果 Planner 显式指定了合并策略，跳过自动决策
    if state.explicit_strategy is not None:
        # 将 Planner 的策略映射到 merge_decision
        # explicit_strategy: "replace" | "merge" | "append"
        # merge_decision: "return_existing" | "merge_update" | "create_new"
        
        # 这里我们将 Planner 的策略视为"必须更新"，所以统一为 merge_update
        # 具体的 replace/merge/append 将在 update_memory_node 中使用 explicit_strategy
        
        return {
            "merge_decision": "merge_update",
            "merge_strategy": state.explicit_strategy,
            "messages": [AIMessage(content=f"🧠 合并策略（Planner 显式决策）: {state.explicit_strategy}")],
        }
    
    # ========== 原有自动决策逻辑 ==========

    # 如果 search 没有结果，直接决策为 create_new
    if not state.search_results:
        return {
            "merge_decision": "create_new",
            "messages": [AIMessage(content="💡 未找到相关记忆，将创建新记忆")]
        }

    # 有 search 结果 → 需要 LLM 判断
    model = load_chat_model(runtime.context.model)
    decision_model = model.with_structured_output(MergeDecision)

    # 构建上下文：展示 search 结果和新观察
    search_summary = _summarize_search_results(state.search_results, limit=3)

    prompt = build_memory_merge_decision_prompt(
        search_summary=search_summary,
        observation=state.new_observation,
    )

    result = await decision_model.ainvoke([{"role": "user", "content": prompt}])

    messages = [
        AIMessage(content=f"🤔 合并决策:\n"
                         f"  决策: {result.action}\n"
                         f"  理由: {result.reason}\n"
                         f"  推理: {result.chain_of_thought}")
    ]

    updates: Dict[str, Any] = {
        "messages": messages,
        "merge_decision": result.action  # 总是设置决策
    }

    # 如果决定合并更新，需要更新 target key
    if result.action == "merge_update" and result.target_key:
        updates["key"] = result.target_key
        messages.append(AIMessage(content=f"📌 目标记忆: {result.target_key}"))

    # 如果决定返回现有记忆，格式化展示 search_results
    elif result.action == "return_existing":
        formatted_results = _format_search_results_for_display(state.search_results)
        messages.append(AIMessage(content=f"📚 检索到的相关记忆:\n{formatted_results}"))

    return updates


async def load_memory_node(state: MemoryState, store: BaseStore) -> Dict:
    # 确保 namespace 是 tuple
    namespace = _to_namespace(state.namespace or ())

    item = await store.aget(namespace, state.key)
    content = _format_memory_item(item, state.default)
    loaded_value = item.value if item and item.value else {}
    updated_at = None
    version_history = []
    if loaded_value:
        updated_at = loaded_value.get("updated_at")
        version_history = list(loaded_value.get("version_history") or [])
    return {
        "existing_content": content,
        "loaded_value": loaded_value,
        "loaded_updated_at": updated_at,
        "version_history": version_history,
        "messages": [AIMessage(content=f"Loaded memory ({state.key}): {content[:400]}" if content else "Loaded empty memory.")],
    }


async def search_memory_node(state: MemoryState, store: BaseStore) -> Dict:
    if not state.query:
        return {}

    # 确保 namespace 是 tuple
    namespace = _to_namespace(state.namespace or ())

    # 如果需要跨所有 namespace 检索
    if state.query_all_namespaces:
        all_results: List[Dict[str, object]] = []
        for ns_name, ns_tuple in NAMESPACES.items():
            results = await store.asearch(
                ns_tuple,
                query=state.query,
                limit=state.search_limit,
            )
            # 添加 namespace 信息到结果
            for res in results or []:
                all_results.append({
                    "key": res.key,
                    "score": res.score,
                    "value": res.value,
                    "namespace": ".".join(ns_tuple),
                    "category": ns_name,
                })

        # 按相似度排序并限制总数
        all_results.sort(key=lambda x: x.get("score", 0), reverse=True)
        all_results = all_results[:state.search_limit * 2]  # 跨 namespace 时返回更多结果

        summary = _summarize_search_results(all_results, limit=10)
        messages = [AIMessage(content=f"🌐 跨所有命名空间检索，共找到 {len(all_results)} 条记忆")]

        # 如果是纯查询（无新观察），直接展示结果
        if not state.new_observation:
            formatted_results = _format_search_results_for_display(all_results)
            messages.append(AIMessage(content=f"📚 检索到的记忆:\n{formatted_results}"))

        return {
            "search_results": all_results,
            "search_context": summary,
            "messages": messages,
        }

    # 常规单 namespace 检索
    results = await store.asearch(
        namespace,
        query=state.query,
        limit=state.search_limit,
    )
    serialized: List[Dict[str, object]] = []
    for res in results or []:
        serialized.append(
            {
                "key": res.key,
                "score": res.score,
                "value": res.value,
            }
        )
    summary = _summarize_search_results(serialized)
    messages = [AIMessage(content=f"Memory search returned {len(serialized)} results for '{state.query}'.")]

    # 如果是纯查询（无新观察），直接展示结果
    if not state.new_observation:
        formatted_results = _format_search_results_for_display(serialized)
        messages.append(AIMessage(content=f"📚 检索到的记忆:\n{formatted_results}"))

    return {
        "search_results": serialized,
        "search_context": summary,
        "messages": messages,
    }




async def update_memory_node(state: MemoryState, runtime: Runtime[Context], store: BaseStore) -> Dict:
    if not state.new_observation:
        return {}

    # 确保 namespace 是 tuple (防止从上游传入 list)
    namespace = _to_namespace(state.namespace or ())

    model = load_chat_model(runtime.context.model)
    structured = model.with_structured_output(MemoryUpdateSchema)

    system_prompt = build_memory_update_system_prompt(
        namespace,
        state.existing_content,
    )
    search_context = state.search_context or _summarize_search_results(state.search_results)
    user_message = (
        "新观察内容如下：\n"
        f"{state.new_observation}\n\n"
        "可参考的相关记忆（来自语义检索，若有）：\n"
        f"{search_context}"
    )

    result = await structured.ainvoke(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
    )

    updated_content = result.user_preferences.strip()
    chain = result.chain_of_thought.strip()
    conflict_detected = bool(result.conflict_detected)
    conflict_resolution = result.conflict_resolution or ""
    merge_strategy = result.merge_strategy
    confidence = float(result.confidence)

    current_item = await store.aget(namespace, state.key)
    current_value = current_item.value if current_item and current_item.value else {}
    current_updated_at = current_value.get("updated_at")
    if state.loaded_updated_at and current_updated_at and current_updated_at != state.loaded_updated_at:
        return {
            "messages": [
                AIMessage(
                    content=(
                        "Concurrent update detected; aborting memory write. "
                        f"expected updated_at={state.loaded_updated_at}, found {current_updated_at}."
                    )
                )
            ],
        }

    history: List[Dict[str, Any]] = []
    if current_value:
        history = list(current_value.get("version_history") or [])
        prev = {
            "content": current_value.get("content"),
            "chain_of_thought": current_value.get("chain_of_thought"),
            "merge_strategy": current_value.get("merge_strategy"),
            "updated_at": current_value.get("updated_at"),
        }
        if prev["content"] is not None:
            history.append(prev)
        history = history[-5:]
    elif state.version_history:
        history = list(state.version_history)[-5:]

    payload = {
        "content": updated_content,
        "chain_of_thought": chain,
        "metadata": state.metadata,
        "merge_strategy": merge_strategy,
        "confidence": confidence,
        "conflict_detected": conflict_detected,
        "conflict_resolution": conflict_resolution,
        "version_history": history,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "search_context": search_context,
    }

    need_confirmation = (
        state.require_confirmation or conflict_detected
        # 移除 confidence < 0.7 的自动确认,避免 interrupt 复杂性
    )

    if need_confirmation:
        # 构建确认消息,附加到 messages 中让用户看到
        confirm_msg = (
            f"⚠️ 记忆更新需要人工确认:\n\n"
            f"**原内容**: {state.existing_content[:200] if state.existing_content else '(空)'}\n\n"
            f"**新内容**: {updated_content[:200]}\n\n"
            f"**推理**: {chain[:200]}\n\n"
            f"**置信度**: {confidence:.2f}\n"
        )
        if conflict_detected:
            confirm_msg += f"\n⚠️ **冲突检测**: {conflict_resolution}\n"

        # 记录确认信息到 messages,但不使用 interrupt (简化交互)
        # 用户可以通过设置 require_confirmation=False 来跳过
        messages_with_confirm = [
            AIMessage(content=confirm_msg),
            AIMessage(content="💡 提示: 如需跳过确认,设置 require_confirmation=False")
        ]

        # 直接保存,不使用 interrupt (避免复杂的恢复逻辑)
        await store.aput(namespace, state.key, payload)

        return {
            "updated_content": updated_content,
            "chain_of_thought": chain,
            "conflict_detected": conflict_detected,
            "conflict_resolution": conflict_resolution or None,
            "merge_strategy": merge_strategy,
            "confidence": confidence,
            "messages": [
                *messages_with_confirm,
                AIMessage(content=f"✅ 已保存记忆: {'.'.join(namespace)}::{state.key}"),
                AIMessage(content=f"推理: {chain}")
            ],
        }

    # 无需确认,直接保存
    await store.aput(namespace, state.key, payload)

    return {
        "updated_content": updated_content,
        "chain_of_thought": chain,
        "conflict_detected": conflict_detected,
        "conflict_resolution": conflict_resolution or None,
        "merge_strategy": merge_strategy,
        "confidence": confidence,
        "messages": [
            AIMessage(content=f"✅ 已保存记忆: {'.'.join(namespace)}::{state.key}"),
            AIMessage(content=f"推理: {chain}")
        ],
    }


def _route_after_search(state: MemoryState) -> Literal["decide_merge", "__end__"]:
    """search 后的路由：判断是纯查询还是更新模式"""
    # 如果没有新观察 → 纯查询，直接结束并返回检索结果
    if not state.new_observation:
        return "__end__"
    # 有新观察 → 更新模式，进入决策节点
    return "decide_merge"


def _route_after_decide(state: MemoryState) -> Literal["load", "update", "__end__"]:
    """根据 decide_merge 的决策选择下一步"""

    decision = state.merge_decision

    # return_existing: 现有记忆已足够，直接返回
    if decision == "return_existing":
        return "__end__"

    # create_new: 创建新记忆，跳过 load 直接 update
    if decision == "create_new":
        return "update"

    # merge_update: 合并更新，需要先 load 完整内容再 update
    if decision == "merge_update":
        return "load"

    # 兜底（理论上不应该到这里，因为 decide_merge 总是设置 decision）
    raise ValueError(f"Unknown merge_decision: {decision}")


# Lazy initialization to avoid blocking calls during module import
_DEFAULT_STORE_INSTANCE: Optional[HybridStore] = None

def _get_default_store() -> HybridStore:
    """Get or create the default store instance (lazy initialization)."""
    global _DEFAULT_STORE_INSTANCE
    if _DEFAULT_STORE_INSTANCE is None:
        _DEFAULT_STORE_INSTANCE = HybridStore(sqlite_db_path=".langgraph_api/research_memory.db")
    return _DEFAULT_STORE_INSTANCE


def build_memory_agent_graph(store: Optional[BaseStore] = None) -> StateGraph[MemoryState]:
    builder = StateGraph(MemoryState, input_schema=MemoryInput, context_schema=Context)

    # 节点定义
    builder.add_node("infer_namespace_key", infer_namespace_key_node)
    builder.add_node("search", search_memory_node)
    builder.add_node("decide_merge", decide_merge_node)
    builder.add_node("load", load_memory_node)
    builder.add_node("update", update_memory_node)

    # 流程: infer → search → decide_merge → [load] → update
    builder.add_edge("__start__", "infer_namespace_key")
    builder.add_edge("infer_namespace_key", "search")
    builder.add_conditional_edges("search", _route_after_search)
    builder.add_conditional_edges("decide_merge", _route_after_decide)
    builder.add_edge("load", "update")
    builder.add_edge("update", "__end__")

    if store is None:
        store = _get_default_store()

    return builder.compile(name="Memory Agent", store=store)
