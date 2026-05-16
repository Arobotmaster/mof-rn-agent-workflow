"""Search agent：根据研究目标规划检索，并通过 Web 与论文渠道执行搜索。

工作流程包含两个渠道：

1. **Web Search** (`web_search`):
   - 依赖 Tavily 搜索通用网页内容
   - 适合：行业资讯、技术博客、综述性材料、实操指南
   - 查询建议：5-8 个词的自然语言描述

2. **Paper Search** (`paper_search_server` MCP):
   - 通过 Model Context Protocol 调用 `search_google_scholar`
   - 适合：论文、学术报告、会议/期刊出版物
   - 查询建议：2-4 个核心英文关键词，避免冗余修饰

**MCP 工具加载说明**：
- MCP 工具在 `paper_search_mcp/server.py` 中通过 `@mcp.tool()` 暴露
- docstring 提供参数说明与使用示例
- `langchain-mcp-adapters` 会将 MCP 工具转换为 LangChain Tool，并暴露 `args_schema`
- 工具实际加载由 `common.mcp.get_paper_search_tools()` 完成
- 搜索 Agent 依赖手写提示词解释 web / paper 的差异与使用策略
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime
import re
from pathlib import Path
from textwrap import dedent
from typing import Any, Callable, Dict, List, Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from common.context import Context
from common.prompts import (
    build_search_paper_summary_prompt,
    build_search_query_plan_prompt,
    build_search_validation_prompt,
    build_search_web_summary_prompt,
)
from common.mcp import get_paper_search_tools
from common.tools import web_search
from common.utils import load_chat_model


@dataclass
class SearchInput:
    objective: str
    context: Optional[str] = None
    plan_steps: List[Dict[str, Any]] = field(default_factory=list)
    key_questions: List[str] = field(default_factory=list)
    search_query_override: Optional[str] = None
    use_web_search: bool = True
    use_paper_search: bool = True
    max_queries: int = 3
    max_web_results: int = 10
    max_paper_results: int = 10
    require_paper: bool = False
    required_years: List[int] = field(default_factory=list)
    # 新增：Planner 显式决策参数（方案B：渐进式重构）
    explicit_channel: Optional[Literal["web", "paper"]] = None
    explicit_queries: Optional[List[str]] = None


@dataclass
class SearchState:
    objective: str = ""
    context: Optional[str] = None
    plan_steps: List[Dict[str, Any]] = field(default_factory=list)
    key_questions: List[str] = field(default_factory=list)
    search_query_override: Optional[str] = None
    use_web_search: bool = True
    use_paper_search: bool = True
    max_queries: int = 3
    max_web_results: int = 10
    max_paper_results: int = 10
    require_paper: bool = False
    required_years: List[int] = field(default_factory=list)
    loop_count: int = 0
    followup_channel: Optional[Literal["web", "paper"]] = None
    # 新增：Planner 显式决策参数（方案B：渐进式重构）
    explicit_channel: Optional[Literal["web", "paper"]] = None
    explicit_queries: Optional[List[str]] = None

    web_queries: List[str] = field(default_factory=list)
    paper_queries: List[str] = field(default_factory=list)
    search_queries: List[str] = field(default_factory=list)
    search_results: List[Dict[str, Any]] = field(default_factory=list)
    saved_files: List[str] = field(default_factory=list)  # Paths to saved summary files
    messages: List[AIMessage] = field(default_factory=list)
    selected_channel: Optional[Literal["web", "paper"]] = None
    save_files_consent: Optional[bool] = None


PAPER_TOOL_LABELS = {
    "search_google_scholar": "Google Scholar",
}


class QueryItem(BaseModel):
    query: str = Field(
        description=(
            "Search query string. "
            "For paper searches (modality='paper'), MUST use Boolean operators: "
            "'concept1 OR synonym1 AND concept2 OR synonym2' "
            "(e.g., 'Rn OR radon AND MOF OR metal-organic frameworks'). "
            "For web searches, use natural language (5-8 words)."
        )
    )
    modality: Literal["web", "paper", "both"] = Field(
        default="web",
        description="Preferred search channel: web, paper, or both",
    )
    rationale: Optional[str] = Field(
        default=None,
        description="Reason this query was proposed",
    )


class QueryPlan(BaseModel):
    queries: List[QueryItem] = Field(
        description="List of focused search queries with routing hints",
        min_items=1,
        max_items=6,
    )
    justification: str = Field(description="Overall search strategy")


def get_context(state: SearchState, runtime: Runtime[Context]) -> Context:
    """Helper to retrieve context from runtime (preferred) or state."""
    # runtime might be None or a mock; check safely
    if runtime and getattr(runtime, "context", None):
        return runtime.context
    # Fallback to state context or default
    return getattr(state, "context", None) or Context()

def _message_to_text(message: Any) -> str:
    """Extract plain text from a LangChain message or generic response."""

    if hasattr(message, "content"):
        content = message.content  # type: ignore[attr-defined]
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
            )
    return str(message)


def _looks_like_paper_query(text: str) -> bool:
    trimmed = text.strip()
    if not trimmed:
        return False
    if re.search(r"[^\x00-\x7F]", trimmed):
        return False
    tokens = trimmed.split()
    if not 2 <= len(tokens) <= 6:
        return False
    return all(len(token) <= 40 for token in tokens)


async def _normalize_paper_query(
    query: str,
    runtime: Runtime[Context],
    model: Optional[Any] = None,
) -> str:
    """Normalize paper query while preserving Boolean logic for Google Scholar.
    
    If the query contains Boolean operators (OR/AND), preserve them unchanged.
    Otherwise, convert natural language to academic keywords.
    """

    trimmed = query.strip()
    
    # ========== 新增：检测并保留布尔检索式 ==========
    # 如果查询包含 OR 或 AND（大写），认为是精心构建的 Google Scholar 检索式
    if re.search(r'\b(OR|AND)\b', trimmed):
        # 这是布尔检索式，直接返回，不做任何修改
        return trimmed
    
    # ========== 检测是否已经是合适的关键词 ==========
    if _looks_like_paper_query(trimmed):
        return trimmed

    # ========== 对自然语言查询进行关键词提取 ==========
    if model:
        chat_model = model
    else:
        ctx = runtime.context if (runtime and getattr(runtime, "context", None)) else Context()
        chat_model = load_chat_model(ctx.model)
    
    # 更新 prompt：说明如果是布尔检索式不要修改
    prompt = dedent(
        """
        You are an academic search assistant. Convert the following text into keywords 
        for academic literature search.
        
        IMPORTANT:
        - If the text already contains Boolean operators (OR/AND), return it UNCHANGED
        - Otherwise, convert to 2-6 concise English keywords or phrases
        - Use spaces to separate keywords (no punctuation except hyphens in compound terms)
        
        Examples:
        - "Rn OR radon AND MOF" → "Rn OR radon AND MOF" (unchanged, has Boolean)
        - "氡气吸附MOF" → "radon adsorption MOF" (converted to English keywords)
        """
    ).strip()

    try:
        response = await chat_model.ainvoke(
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": trimmed},
            ]
        )
        candidate = _message_to_text(response)
    except Exception:
        return trimmed

    # 检查 LLM 返回的内容是否包含布尔运算符
    if re.search(r'\b(OR|AND)\b', candidate):
        # LLM 保留了布尔逻辑，直接返回
        return candidate.strip()
    
    # 否则进行传统的关键词清理（移除特殊字符，限制长度）
    candidate = re.sub(r"[^0-9A-Za-z\s-]", " ", candidate)
    candidate = re.sub(r"\s+", " ", candidate).strip()
    tokens = candidate.split()
    if len(tokens) > 6:
        candidate = " ".join(tokens[:6])

    if _looks_like_paper_query(candidate):
        return candidate
    return trimmed


def _validate_paper_query(query: str) -> tuple[bool, str]:
    """Validate that a paper query contains Boolean operators (OR and AND).
    
    Returns:
        (is_valid, message): True if valid, False otherwise with a warning message
    """
    has_or = bool(re.search(r'\bOR\b', query))
    has_and = bool(re.search(r'\bAND\b', query))
    
    if has_or and has_and:
        return True, ""
    
    # Query is invalid
    issues = []
    if not has_or:
        issues.append("缺少 OR 运算符")
    if not has_and:
        issues.append("缺少 AND 运算符")
    
    warning = f"⚠️ 论文检索式不符合要求: {', '.join(issues)}. 查询: '{query}'"
    return False, warning


async def _normalize_paper_queries(
    queries: List[str],
    runtime: Runtime[Context],
    model: Optional[Any] = None,
) -> List[str]:
    if not queries:
        return []
    tasks = [
        _normalize_paper_query(query, runtime, model)
        for query in queries
    ]
    return await asyncio.gather(*tasks)


def _select_paper_tools(_: str) -> List[str]:
    """Return the available paper search tools for the query."""

    return ["search_google_scholar"]

async def analyze_queries_node(state: SearchState, runtime: Runtime[Context]) -> Dict:
    ctx = get_context(state, runtime)

    # ========== 方案B：Planner 旁路（显式决策） ==========
    # 如果 Planner 显式指定了 channel 或 queries，跳过自动决策
    if state.explicit_channel is not None or state.explicit_queries is not None:
        selected_channel = state.explicit_channel or "web"
        explicit_queries = state.explicit_queries or [state.objective]
        
        # 确保 channel 合法
        if selected_channel == "paper" and not state.use_paper_search:
            selected_channel = "web"
        elif selected_channel == "web" and not state.use_web_search:
            selected_channel = "paper" if state.use_paper_search else "web"
        
        # 分配查询到对应渠道
        web_queries: List[str] = []
        paper_queries: List[str] = []
        if selected_channel == "paper":
            paper_queries = explicit_queries
            # 规范化 paper queries
            if paper_queries:
                paper_queries = await _normalize_paper_queries(paper_queries, runtime)
        else:
            web_queries = explicit_queries
        
        summary_lines = [
            "🧭 检索准备（Planner 显式决策）",
            f"- 渠道: {selected_channel.upper()}",
            f"- 查询数: {len(explicit_queries)}",
            f"- 查询: {', '.join(explicit_queries[:3])}{'...' if len(explicit_queries) > 3 else ''}",
        ]
        
        return {
            "search_queries": explicit_queries,
            "web_queries": web_queries,
            "paper_queries": paper_queries,
            "selected_channel": selected_channel,
            "loop_count": 0,
            "followup_channel": None,
            "messages": [AIMessage(content="\n".join(summary_lines))],
        }
    
    # ========== 原有自动决策逻辑 ==========
    # Skip if already analyzed (avoid double execution after interrupt)
    if state.selected_channel is not None:
        return {
            "messages": [AIMessage(content="Reusing existing channel selection and search queries.")],
        }

    if state.web_queries or state.paper_queries or state.search_queries:
        return {
            "messages": [AIMessage(content="Reusing existing search queries supplied in state.")],
        }

    web_allowed = state.use_web_search
    paper_allowed = state.use_paper_search

    override_query = (state.search_query_override or "").strip()

    # Extract requirements from user objective/override
    objective_text = state.objective or ""
    combined_text = f"{objective_text}\n{override_query}".strip()
    lower_text = combined_text.lower()

    require_paper = state.require_paper or bool(
        re.search(r"(论文|paper|期刊|journal|doi|scholar|arxiv|crossref)", lower_text)
    )
    required_years = state.required_years or []
    if combined_text:
        year_matches = {
            int(match)
            for match in re.findall(r"(20\d{2})", combined_text)
            if 1900 < int(match) < 2101
        }
        if year_matches:
            required_years = sorted(year_matches)

    def _extract_channel_hint(query: str) -> tuple[Optional[str], str]:
        lowered = query.lower()
        prefixes = [
            ("paper:", "paper"),
            ("paper ", "paper"),
            ("论文：", "paper"),
            ("论文:", "paper"),
            ("论文 ", "paper"),
            ("web:", "web"),
            ("web ", "web"),
            ("网页：", "web"),
            ("网页:", "web"),
            ("网页 ", "web"),
        ]
        for prefix, channel in prefixes:
            if lowered.startswith(prefix.lower()):
                cleaned = query[len(prefix):].lstrip(" ：:").strip()
                return channel, cleaned or query
        return None, query

    execution_mode = getattr(ctx, "execution_mode", "autonomous")
    auto_mode = execution_mode == "autonomous"

    def _choose_channel(
        preferred: Optional[str],
        has_paper_queries: bool,
        force_auto: bool = False,
    ) -> Literal["web", "paper"]:
        if preferred == "paper" and paper_allowed:
            return "paper"
        if preferred == "web" and web_allowed:
            return "web"

        if not web_allowed and not paper_allowed:
            return "web"
        if not paper_allowed:
            return "web"
        if not web_allowed:
            return "paper"

        if force_auto or auto_mode:
            return "paper" if has_paper_queries else "web"

        if paper_allowed and web_allowed:
            choice = interrupt({
                "type": "choice",
                "prompt": (
                    "检索策略可同时执行 Web 与论文检索。\n"
                    "请选择本次要执行的渠道 (web / paper)。"
                ),
                "options": ["web", "paper"],
            })
            picked: Optional[str] = None
            if isinstance(choice, dict):
                picked = choice.get("value") or choice.get("choice")
            elif isinstance(choice, str):
                picked = choice
            if isinstance(picked, str):
                lowered = picked.lower()
                if lowered.startswith("paper") and paper_allowed:
                    return "paper"
                if lowered.startswith("web") and web_allowed:
                    return "web"
        return "paper" if has_paper_queries else "web"

    if override_query:
        preferred_channel, cleaned_query = _extract_channel_hint(override_query)
        if require_paper and paper_allowed and preferred_channel != "paper":
            preferred_channel = "paper"
        combined = [cleaned_query]
        force_auto = not web_allowed or not paper_allowed
        selected_channel = _choose_channel(
            preferred_channel,
            has_paper_queries=False,
            force_auto=force_auto,
        )
        summary_lines = [
            "🧭 检索准备（手动指定）",
            f"- 渠道: {selected_channel.upper()}",
            f"- 拟定查询数: {len(combined)}",
            f"- 最大搜索轮次: {state.max_queries}",
            f"- 论文需求: {'是' if require_paper else '否'}",
        ]
        if required_years:
            summary_lines.append(f"- 指定年份: {', '.join(map(str, required_years))}")
        degrade_notes: List[str] = []

        web_queries: List[str] = []
        paper_queries: List[str] = []

        if selected_channel == "paper":
            if paper_allowed:
                paper_queries = combined.copy()
            else:
                selected_channel = "web"
                web_queries = combined.copy()
                degrade_notes.append("⚠️ 用户请求论文检索，但当前执行参数禁用了论文渠道，将改用 Web 渠道。")
        else:
            if web_allowed:
                web_queries = combined.copy()
            elif paper_allowed:
                selected_channel = "paper"
                paper_queries = combined.copy()
                degrade_notes.append("ℹ️ 当前执行参数禁用了 Web 渠道，改为执行论文检索。")
            else:
                # Neither channel available
                summary_lines.append("⚠️ 当前配置禁用了全部检索渠道，无法执行搜索。")
                return {
                    "selected_channel": None,
                    "messages": [AIMessage(content="\n".join(summary_lines))],
                }

        normalization_diffs: List[str] = []
        if selected_channel == "paper" and paper_queries:
            original = paper_queries.copy()
            normalized = await _normalize_paper_queries(paper_queries, runtime)
            paper_queries = normalized
            combined = normalized
            normalization_diffs = [
                f"{orig} → {norm}"
                for orig, norm in zip(original, normalized)
                if orig != norm
            ]

        # 不展示详细查询列表，留待 prepare_* 节点处理
        if degrade_notes:
            summary_lines.extend(degrade_notes)
        if normalization_diffs:
            summary_lines.append("ℹ️ 已规范化检索式：")
            summary_lines.extend([f"  • {item}" for item in normalization_diffs])

        return {
            "search_queries": combined,
            "web_queries": web_queries,
            "paper_queries": paper_queries,
            "selected_channel": selected_channel,
            "require_paper": require_paper,
            "required_years": required_years,
            "loop_count": 0,
            "followup_channel": None,
            "messages": [AIMessage(content="\n".join(summary_lines))],
        }

    model = load_chat_model(ctx.model)
    structured = model.with_structured_output(QueryPlan)

    plan_text = "\n".join(
        f"- {step.get('step') or step.get('title')}: {step.get('deliverable') or step.get('rationale', '')}"
        for step in state.plan_steps
    ) or "(无计划)"
    questions_text = "\n".join(f"- {q}" for q in state.key_questions) or "(无问题)"

    prompt = build_search_query_plan_prompt(
        objective=state.objective,
        context=state.context,
        plan_text=plan_text,
        questions_text=questions_text,
    )

    result: Optional[QueryPlan] = None
    query_items_raw: List[Dict[str, Optional[str]]] = []
    planning_error: Optional[str] = None

    try:
        result = await structured.ainvoke([{"role": "user", "content": prompt}])
        query_items_raw = [
            {
                "query": item.query.strip(),
                "modality": item.modality or "web",
                "rationale": item.rationale,
            }
            for item in result.queries[: MAX_PLAN_QUERIES]
            if item.query and item.query.strip()
        ]
    except Exception as exc:
        planning_error = str(exc)

    if not query_items_raw:
        fallback_query = (state.objective or state.context or "").strip() or "最新研究进展"
        query_items_raw = [{
            "query": fallback_query,
            "modality": "web",
            "rationale": "查询规划未生成有效检索式，回退到研究目标。",
        }]

    combined: List[str] = []
    web_queries: List[str] = []
    paper_queries: List[str] = []

    def _add_unique(target: List[str], value: str) -> None:
        if value and value not in target:
            target.append(value)

    for item in query_items_raw:
        query = item.get("query", "") or ""
        if not query:
            continue
        modality = (item.get("modality") or "web").lower()
        _add_unique(combined, query)
        if modality in ("web", "both"):
            _add_unique(web_queries, query)
        if modality in ("paper", "both"):
            _add_unique(paper_queries, query)

    if not web_queries and not paper_queries:
        web_queries = combined.copy()

    if not web_allowed:
        web_queries = []
    if not paper_allowed:
        paper_queries = []

    if not web_allowed and not paper_allowed:
        return {
            "search_queries": combined,
            "selected_channel": None,
            "require_paper": require_paper,
            "required_years": required_years,
            "loop_count": 0,
            "followup_channel": None,
            "messages": [AIMessage(content="⚠️ 当前配置禁用了全部检索渠道，无法执行搜索。")],
        }

    selected_channel = _choose_channel(
        preferred=None,
        has_paper_queries=bool(paper_queries),
    )


    normalization_diffs: List[str] = []
    validation_warnings: List[str] = []  # 初始化验证警告列表


    if selected_channel == "paper":
        if not paper_queries:
            paper_queries = combined.copy()
        web_queries = []

        if paper_queries:
            original = paper_queries.copy()
            normalized = await _normalize_paper_queries(paper_queries, runtime, model)
            paper_queries = normalized
            
            # 🔴 验证 paper 查询是否包含布尔运算符
            for query in paper_queries:
                is_valid, warning = _validate_paper_query(query)
                if not is_valid:
                    validation_warnings.append(warning)
            
            normalization_diffs = [
                f"{orig} → {norm}"
                for orig, norm in zip(original, normalized)
                if orig != norm
            ]
            # sync combined list to normalized queries when applicable
            mapping = {orig: norm for orig, norm in zip(original, normalized)}
            combined = [mapping.get(item, item) for item in combined]
    else:
        if not web_queries:
            web_queries = combined.copy()
        paper_queries = []

    justification_text = (
        (result.justification if result and result.justification else None)
        or "根据当前研究目标生成检索式。"
    )
    summary_lines = [
        "🧭 检索准备",
        f"- 渠道: {selected_channel.upper() if selected_channel else '未选择'}",
        f"- 拟定查询数: {len(combined)}",
        f"- 最大搜索轮次: {state.max_queries}",
        f"- 论文需求: {'是' if require_paper else '否'}",
        f"- 说明: {justification_text}",
    ]
    if required_years:
        summary_lines.append(f"- 指定年份: {', '.join(map(str, required_years))}")
    if normalization_diffs:
        summary_lines.append("ℹ️ 已规范化检索式：")
        summary_lines.extend([f"  • {item}" for item in normalization_diffs])
    # 显示验证警告（如果paper查询缺少布尔运算符）
    if selected_channel == "paper" and validation_warnings:
        summary_lines.append("⚠️ 检索式验证警告：")
        summary_lines.extend([f"  • {warn}" for warn in validation_warnings])

    return {
        "search_queries": combined,
        "web_queries": web_queries,
        "paper_queries": paper_queries,
        "selected_channel": selected_channel,
        "require_paper": require_paper,
        "required_years": required_years,
        "loop_count": 0,
        "followup_channel": None,
        "messages": [AIMessage(content="\n".join(summary_lines))],
    }


async def prepare_web_queries_node(state: SearchState, runtime: Runtime[Context]) -> Dict:
    if state.selected_channel != "web":
        return {}
    queries = state.web_queries or state.search_queries
    if not (state.use_web_search and queries):
        return {"messages": [AIMessage(content="🌐 无 Web 检索需求。")]}

    # 展示计划的工具调用（用于 UI 可视化），实际执行仍在 execute_web_queries 节点进行
    ctx = get_context(state, runtime)
    max_results_raw = state.max_web_results or ctx.default_search_max_web_results or ctx.max_search_results
    # 🔴 确保 max_results 是整数
    try:
        max_results = int(max_results_raw) if max_results_raw else 5
    except (TypeError, ValueError):
        max_results = 5
    tool_calls = []
    for q in queries:
        tool_calls.append({
            "name": "web_search",
            "args": {"query": q, "max_results": max_results},
            "type": "tool_call",
            "id": str(uuid.uuid4()),
        })

    ai_msg = AIMessage(
        content=f"\n\n我来为您搜索关于{queries[0]}的信息。" if queries else "我来为您发起 Web 检索。",
        tool_calls=tool_calls,
    )
    return {"messages": [ai_msg], "followup_channel": None}


async def execute_web_queries_node(state: SearchState, runtime: Runtime[Context]) -> Dict:
    if state.selected_channel != "web":
        return {"messages": [AIMessage(content="🌐 无需执行 Web 检索。")]}
    queries = state.web_queries or state.search_queries
    if not queries:
        return {"messages": [AIMessage(content="🌐 无 Web 查询可执行。")]}
    
    ctx = get_context(state, runtime)
    max_results_per_query_raw = (
        state.max_web_results
        or getattr(ctx, "default_search_max_web_results", None)
        or ctx.max_search_results
        or 5
    )
    # 🔴 确保 max_results_per_query 是整数（环境变量加载时可能为字符串）
    try:
        max_results_per_query = int(max_results_per_query_raw)
    except (TypeError, ValueError):
        max_results_per_query = 5
    max_results_per_query = max(max_results_per_query, 1)
    search_results: List[Dict[str, Any]] = list(state.search_results)
    message_lines: List[str] = ["🔎 Web 检索执行结果:"]

    # 不限制查询条数，逐条执行（若需限制可在配置中自行控制 queries 来源）
    for query in queries:
        try:
            search_output = await web_search(query, max_results_per_query) or {}
            raw_results = search_output.get("results") if isinstance(search_output, dict) else None
            normalized_entries: List[Dict[str, Any]] = []

            if isinstance(raw_results, list):
                for rank, item in enumerate(raw_results[:max_results_per_query], start=1):
                    if not isinstance(item, dict):
                        continue
                    url = item.get("url") or item.get("link") or item.get("source") or ""
                    content = (
                        item.get("content")
                        or item.get("snippet")
                        or item.get("raw_content")
                        or ""
                    )
                    title = item.get("title") or item.get("name") or query
                    normalized_entries.append({
                        "query": query,
                        "channel": "web",
                        "source": "web",
                        "title": title,
                        "url": url,
                        "content": content,
                        "rank": rank,
                        "raw_result": item,
                    })

            if normalized_entries:
                search_results.extend(normalized_entries)
                top_entry = normalized_entries[0]
                top_title = top_entry.get("title") or top_entry.get("url") or "未知"
                message_lines.append(
                    f"- {query}: 成功，记录 {len(normalized_entries)} 条，Top1={top_title}"
                )
            else:
                message_lines.append(f"- {query}: 未检索到结果")
        except Exception as exc:  # pragma: no cover - network issues, etc.
            message_lines.append(f"- {query}: 失败 ({exc})")

    if len(search_results) == len(state.search_results):
        message_lines.append("⚠️ 本轮 Web 检索未返回新的结果。")

    return {
        "search_results": search_results,
        "messages": [AIMessage(content="\n".join(message_lines))],
    }


async def prepare_paper_queries_node(state: SearchState, runtime: Runtime[Context]) -> Dict:
    if state.selected_channel != "paper":
        return {}
    if not state.use_paper_search:
        return {"messages": [AIMessage(content="📄 当前配置禁用论文检索，已跳过。")]}

    queries = state.paper_queries or state.search_queries
    lines = ["📄 即将执行的论文检索:"]
    if not queries:
        lines.append("⚠️ 未生成论文检索式，本轮将跳过论文检索。")
        return {"messages": [AIMessage(content="\n".join(lines))], "followup_channel": None}

    if not state.paper_queries:
        lines.append("ℹ️ 未生成专用论文检索式，将使用通用检索式。")

    if state.required_years:
        earliest = min(state.required_years)
        latest = max(state.required_years)
        if earliest == latest:
            lines.append(f"📅 年份过滤: {earliest} 年")
        else:
            lines.append(f"📅 年份过滤: {earliest}-{latest} 年")
        lines.append("ℹ️ Google Scholar 接口暂不支持直接设置年份过滤，将在结果分析中重点关注该范围。")

    ctx = get_context(state, runtime)
    max_results_raw = (
        state.max_paper_results
        or getattr(ctx, "default_search_max_paper_results", None)
        or ctx.max_search_results
        or 5
    )
    # 🔴 确保 max_results 是整数
    try:
        max_results = int(max_results_raw)
    except (TypeError, ValueError):
        max_results = 5
    tool_calls = []

    for q in queries:
        tools_for_query = _select_paper_tools(q) or ["search_google_scholar"]
        tool_labels = ", ".join(PAPER_TOOL_LABELS.get(name, name) for name in tools_for_query)
        lines.append(f"- {q} （工具: {tool_labels}）")

        for tool_name in tools_for_query:
            args: Dict[str, Any] = {"query": q, "max_results": max_results}
            tool_calls.append(
                {
                    "name": tool_name,
                    "args": args,
                    "type": "tool_call",
                    "id": str(uuid.uuid4()),
                }
            )

    ai_msg = AIMessage(content="\n".join(lines), tool_calls=tool_calls)
    return {"messages": [ai_msg], "followup_channel": None}


async def execute_paper_queries_node(state: SearchState, runtime: Runtime[Context]) -> Dict:
    if state.selected_channel != "paper":
        return {"messages": [AIMessage(content="📄 本次未选择论文检索。")]}
    if not state.use_paper_search:
        return {"messages": [AIMessage(content="📄 当前配置禁用论文检索，已跳过。")]}

    tools = await get_paper_search_tools()
    if not tools:
        return {"messages": [AIMessage(content="⚠️ 未找到可用的论文检索工具。")] }

    tool_map: Dict[str, Callable[..., Any]] = {}
    for idx, tool in enumerate(tools):
        name = getattr(tool, "name", None) or getattr(tool, "__name__", f"tool_{idx}")
        tool_map[name] = tool

    ctx = get_context(state, runtime)
    max_results_raw = state.max_paper_results or getattr(
        ctx, "default_search_max_paper_results", None
    )
    # 🔴 确保 max_results 是整数
    try:
        max_results = int(max_results_raw) if max_results_raw else 0
    except (TypeError, ValueError):
        max_results = 0
    if max_results is None or max_results <= 0:
        max_results = ctx.max_search_results or 5

    search_results: List[Dict[str, Any]] = list(state.search_results)
    new_entries: List[Dict[str, Any]] = []
    # 跨工具去重（优先 DOI，其次 URL，最后标题）
    seen_keys: set[str] = set()
    message_lines: List[str] = ["📄 论文检索执行结果:"]

    queries = state.paper_queries or state.search_queries
    if not queries:
        message_lines.append("⚠️ 未生成论文检索式，已跳过。")
        return {"messages": [AIMessage(content="\n".join(message_lines))]}

    for query in queries:
        tools_for_query = _select_paper_tools(query) or ["search_google_scholar"]
        missing = [name for name in tools_for_query if name not in tool_map]
        if missing:
            message_lines.append(
                f"- {query}: 未找到工具 {', '.join(PAPER_TOOL_LABELS.get(name, name) for name in missing)}，已跳过这些渠道"
            )
        selected_tools = [tool_map[name] for name in tools_for_query if name in tool_map]
        if not selected_tools:
            continue

        remaining_for_query = int(max_results)
        rank_counter = 1

        for tool in selected_tools:
            tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", "paper_tool")
            display_name = PAPER_TOOL_LABELS.get(tool_name, tool_name)
            if remaining_for_query <= 0:
                break
            try:
                # Use .ainvoke() with dict input for LangChain tools with args_schema
                tool_input: Dict[str, Any] = {
                    "query": query,
                    "max_results": max_results,
                }

                # 某些 MCP 适配器会强制要求 kwargs 字段，必要时提供空字典
                if hasattr(tool, "args_schema"):
                    schema = tool.args_schema
                    if isinstance(schema, dict):
                        required_fields = schema.get("required", [])
                        if "kwargs" in required_fields:
                            tool_input["kwargs"] = {}
                    elif hasattr(schema, "model_fields"):
                        if "kwargs" in schema.model_fields:
                            field_info = schema.model_fields["kwargs"]
                            if field_info.is_required():
                                tool_input["kwargs"] = {}
                else:
                    tool_input.setdefault("kwargs", {})

                result = await tool.ainvoke(tool_input)

                # Parse result - MCP tools return list of JSON strings
                papers: List[Dict[str, Any]] = []
                if isinstance(result, list):
                    for item in result:
                        if isinstance(item, str):
                            try:
                                paper = json.loads(item)
                                if isinstance(paper, dict):
                                    papers.append(paper)
                            except json.JSONDecodeError:
                                pass
                        elif isinstance(item, dict):
                            papers.append(item)
                elif isinstance(result, str):
                    try:
                        parsed = json.loads(result)
                        if isinstance(parsed, list):
                            papers = [p for p in parsed if isinstance(p, dict)]
                        elif isinstance(parsed, dict):
                            papers = [parsed]
                    except json.JSONDecodeError:
                        pass
                elif isinstance(result, dict):
                    papers = [result]

                if not papers:
                    message_lines.append(f"- {query}: {display_name} 无结果")
                    continue

                added_this_tool = 0
                for paper in papers:
                    if remaining_for_query <= 0:
                        break
                    title = (
                        paper.get("title")
                        or paper.get("paper_title")
                        or paper.get("name")
                        or ""
                    )
                    abstract = (
                        paper.get("abstract")
                        or paper.get("summary")
                        or paper.get("description")
                        or ""
                    )
                    url = (
                        paper.get("url")
                        or paper.get("pdf_url")
                        or paper.get("link")
                        or (f"https://doi.org/{paper.get('doi')}" if paper.get("doi") else "")
                        or ""
                    )
                    dedup_key = (paper.get("doi") or url or title).strip().lower()
                    if not dedup_key:
                        # 最后退路：用内容哈希的前缀
                        try:
                            dedup_key = json.dumps(paper, sort_keys=True)[:80]
                        except Exception:
                            dedup_key = title[:80]
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)

                    remaining_for_query -= 1
                    added_this_tool += 1
                    entry = {
                        "query": query,
                        "channel": "paper",
                        "source": paper.get("source") or tool_name or "paper",
                        "title": title or query,
                        "url": url,
                        "content": abstract,
                        "rank": rank_counter,
                        "metadata": paper,
                        "tool": tool_name,
                    }
                    if paper.get("paper_id"):
                        entry["paper_id"] = paper.get("paper_id")
                    new_entries.append(entry)
                    rank_counter += 1
                if added_this_tool:
                    message_lines.append(
                        f"- {query}: {display_name} 选入 {added_this_tool} 篇（累计 {max_results - remaining_for_query}/{max_results}）"
                    )
            except Exception as exc:  # pragma: no cover - MCP failures
                message_lines.append(f"- {query}: {display_name} 调用失败 ({exc})")

    if new_entries:
        search_results.extend(new_entries)

    if len(search_results) == len(state.search_results):
        message_lines.append("ℹ️ 本轮论文检索未获取到新的结果。")

    return {
        "search_results": search_results,
        "messages": [AIMessage(content="\n".join(message_lines))],
    }


class FileSummary(BaseModel):
    """Schema for search result summarization."""
    filename: str = Field(description="Descriptive filename for this result (without extension)")
    summary: str = Field(description="Key learnings and main points from the webpage")


def get_today_str() -> str:
    """Get current date in human-readable format."""
    return datetime.now().strftime("%Y-%m-%d")


class PaperRelevanceScore(BaseModel):
    """Schema for individual paper relevance scoring."""
    paper_index: int = Field(description="Index of the paper in the result list")
    relevance_score: float = Field(description="Relevance score (0-1)", ge=0, le=1)
    is_relevant: bool = Field(description="Is this paper relevant to the objective?")
    rationale: str = Field(description="Brief reason for the score (20 words max)")


class ValidationResult(BaseModel):
    """Schema for search result quality validation."""
    paper_scores: List[PaperRelevanceScore] = Field(
        description="Relevance score for each paper result"
    )
    overall_relevance: float = Field(description="Average relevance score (0-1)", ge=0, le=1)
    is_sufficient: bool = Field(description="Are the results sufficient for the objective?")
    coverage_gaps: List[str] = Field(description="Missing topics or aspects not covered")
    recommendation: str = Field(
        description="Should we proceed, supplement with more searches, or retry?"
    )
    rationale: str = Field(description="Reasoning behind the recommendation")


async def think_and_validate_node(state: SearchState, runtime: Runtime[Context]) -> Dict:
    """Score results, decide on follow-up channel, and enforce search round limits."""
    if not state.search_results:
        return {"messages": [AIMessage(content="⚠️ 无检索结果，无法验证质量")]}

    updated_results = list(state.search_results)
    web_indices: List[int] = []
    paper_indices: List[int] = []
    other_indices: List[int] = []

    for idx, result in enumerate(updated_results):
        channel = (result.get("channel") or result.get("source") or "web").lower()
        if channel == "paper":
            paper_indices.append(idx)
        elif channel == "web":
            web_indices.append(idx)
        else:
            other_indices.append(idx)

    message_lines = ["🧠 检索结果质量评估:"]

    kept_web = 0
    for idx in web_indices:
        entry = updated_results[idx]
        raw_result = entry.get("raw_result") or {}
        raw_score = raw_result.get("score") or entry.get("score")
        if raw_score is None:
            rank = entry.get("rank", 1)
            raw_score = max(0.3, 1.0 - 0.08 * (rank - 1))
        try:
            score_val = float(raw_score)
        except (TypeError, ValueError):
            score_val = 0.5
        score_val = max(0.0, min(score_val, 1.0))
        entry["relevance_score"] = score_val
        entry["is_relevant"] = score_val >= 0.4
        entry["score_rationale"] = "由 Tavily 工具评分"
        if entry["is_relevant"]:
            kept_web += 1
    if web_indices:
        message_lines.append(f"- Web 结果：{len(web_indices)} 条，保留 {kept_web} 条。")

    def _extract_year(entry: Dict[str, Any]) -> Optional[int]:
        metadata = entry.get("metadata") or {}
        candidates = [metadata.get("published_date"), metadata.get("year"), entry.get("published_date")]
        for value in candidates:
            if value is None:
                continue
            if isinstance(value, int):
                return value
            if isinstance(value, str):
                match = re.search(r"(20\d{2})", value)
                if match:
                    return int(match.group(1))
        return None

    paper_allowed = state.use_paper_search
    paper_years: List[int] = []
    if paper_indices:
        ctx = get_context(state, runtime)
        model = load_chat_model(ctx.model)
        structured_model = model.with_structured_output(ValidationResult)
        max_to_score = min(len(paper_indices), 20)
        subset = paper_indices[:max_to_score]
        summaries: List[str] = []
        for offset, idx in enumerate(subset, 1):
            entry = updated_results[idx]
            metadata = entry.get("metadata", {}) or {}
            title = (metadata.get("title") or metadata.get("paper_title") or entry.get("title") or entry.get("query") or "N/A")
            abstract = (metadata.get("abstract") or metadata.get("summary") or metadata.get("description") or entry.get("content") or "")
            summaries.append(f"{offset}. {title[:150]}\n   内容: {abstract[:300]}")

        prompt = build_search_validation_prompt(
            objective=state.objective,
            search_queries=state.search_queries,
            results_text="\n\n".join(summaries),
            max_to_score=max_to_score,
        )
        try:
            validation = await structured_model.ainvoke([HumanMessage(content=prompt)])
            score_map = {score.paper_index: score for score in validation.paper_scores}
            for offset, idx in enumerate(subset, 1):
                entry = updated_results[idx]
                score_obj = score_map.get(offset)
                if score_obj:
                    # 🔴 确保 relevance_score 是 float 类型
                    try:
                        entry["relevance_score"] = float(score_obj.relevance_score)
                    except (TypeError, ValueError):
                        entry["relevance_score"] = 0.5
                    entry["is_relevant"] = score_obj.is_relevant
                    entry["score_rationale"] = score_obj.rationale
                else:
                    entry["relevance_score"] = 0.5
                    entry["is_relevant"] = True
                    entry["score_rationale"] = "验证遗漏，默认保留。"
            for idx in paper_indices[max_to_score:]:
                entry = updated_results[idx]
                entry["relevance_score"] = 0.5
                entry["is_relevant"] = True
                entry["score_rationale"] = "超过验证数量上限，默认保留。"
            kept_paper = sum(1 for idx in paper_indices if updated_results[idx].get("is_relevant", True))
            message_lines.append(f"- 论文结果：评估 {len(paper_indices)} 篇，保留 {kept_paper} 篇。")
            suff = "是" if validation.is_sufficient else "否"
            message_lines.append(f"  • 是否充分: {suff}，平均相关性 {validation.overall_relevance:.2f}")
            if validation.coverage_gaps:
                message_lines.append(f"  • 缺失主题: {', '.join(validation.coverage_gaps[:3])}")
            message_lines.append(f"  • 建议: {validation.recommendation.upper()} — {validation.rationale}")
        except Exception as exc:
            message_lines.append(f"- ⚠️ 论文验证失败：{exc}，默认保留所有论文结果。")
            for idx in paper_indices:
                entry = updated_results[idx]
                entry["relevance_score"] = 0.5
                entry["is_relevant"] = True
                entry["score_rationale"] = f"验证失败，默认保留（{exc}）。"

        for idx in paper_indices:
            year = _extract_year(updated_results[idx])
            if year:
                paper_years.append(year)

    if other_indices:
        message_lines.append(f"- 其他结果：{len(other_indices)} 条，默认保留。")

    followup_channel: Optional[str] = None
    followup_reasons: List[str] = []

    if state.require_paper and paper_allowed and not paper_indices:
        if state.selected_channel != "paper":
            followup_channel = "paper"
            followup_reasons.append("未检索到论文结果")
        else:
            message_lines.append("⚠️ 未检索到论文结果，建议调整检索词或缩小范围。")

    if state.required_years and paper_allowed:
        missing_years = [y for y in state.required_years if y not in paper_years]
        if missing_years:
            if state.selected_channel != "paper":
                followup_channel = "paper"
                followup_reasons.append(f"缺少年份 {', '.join(map(str, missing_years))}")
            else:
                message_lines.append("⚠️ 未找到指定年份 {', '.join(map(str, missing_years))} 的论文，建议重新描述年份要求。")

    if followup_channel == "paper" and not paper_allowed:
        followup_channel = None
        followup_reasons.clear()
        message_lines.append("ℹ️ 需要论文检索，但当前执行参数禁用了论文渠道。")


    next_loop = state.loop_count + 1
    # 🔴 确保 max_queries 是整数（可能从配置文件读取为字符串）
    try:
        max_queries = int(state.max_queries)
    except (TypeError, ValueError):
        max_queries = 3  # 默认值
    can_continue = next_loop < max_queries
    if followup_channel and not can_continue:
        message_lines.append("ℹ️ 已达到配置的最大搜索轮次，建议手动调整后再试。")
        followup_channel = None
        followup_reasons.clear()

    if followup_channel and followup_reasons:
        message_lines.append(
            f"➡️ 将继续执行 {followup_channel.upper()} 检索，原因: {', '.join(followup_reasons)}。"
        )

    filtered_results: List[Dict[str, Any]] = []
    for entry in updated_results:
        score = entry.get("relevance_score")
        if score is None:
            score = 0.5
            entry["relevance_score"] = score
        else:
            # 🔴 确保 score 是 float 类型
            try:
                score = float(score)
                entry["relevance_score"] = score
            except (TypeError, ValueError):
                score = 0.5
                entry["relevance_score"] = score
        is_relevant = entry.get("is_relevant")
        if is_relevant is None:
            is_relevant = True
            entry["is_relevant"] = True
        if is_relevant and score >= 0.4:
            filtered_results.append(entry)

    if not filtered_results and updated_results:
        # 🔴 确保 relevance_score 是数字类型再比较
        def _safe_score(r: Dict[str, Any]) -> float:
            score = r.get("relevance_score", 0.5)
            try:
                return float(score)
            except (TypeError, ValueError):
                return 0.5
        
        best_entry = max(updated_results, key=_safe_score)
        filtered_results.append(best_entry)
        message_lines.append("ℹ️ 过滤后为空，保留得分最高的一条结果。")

    message_lines.append(f"- 最终保留：{len(filtered_results)} / {len(updated_results)} 条。")

    # ========== AgentFlow 验证信号生成 ==========
    from common.basemodel import VerificationSignal
    
    n_results = len(filtered_results)
    
    # 判断逻辑
    if n_results >= 3:
        status = "pass"
        reasoning = f"检索到 {n_results} 条高质量结果，满足要求"
        hint = None
        score = min(n_results / 5.0, 1.0)
        missing = []
    elif n_results >= 1:
        status = "revise"
        reasoning = f"仅检索到 {n_results} 条结果，建议补充检索"
        # 根据当前渠道给出切换建议
        if state.selected_channel == "paper":
            hint = "切换到 web 搜索"
        else:
            hint = "切换到 paper 搜索"
        score = n_results / 3.0
        missing = ["更多相关文献"]
    else:
        status = "fail"
        reasoning = "未检索到任何结果"
        hint = "尝试更换检索词或检查网络连接"
        score = 0.0
        missing = ["任何相关信息"]
    
    verification = VerificationSignal(
        status=status,
        reasoning=reasoning,
        next_step_hint=hint,
        completeness_score=score,
        missing_info=missing,
    )

    update: Dict[str, Any] = {
        "search_results": filtered_results,
        "loop_count": next_loop,
        "followup_channel": followup_channel,
        "messages": [AIMessage(content="\n".join(message_lines))],
        # 新增：验证信号
        "verification_signal": verification.model_dump(),
    }
    if followup_channel:
        update["selected_channel"] = followup_channel
    else:
        update["selected_channel"] = state.selected_channel

    return update



async def summarize_results_node(state: SearchState, runtime: Runtime[Context]) -> Dict:
    """Summarize ONLY relevant search results (filtered by think_and_validate)."""
    if not state.search_results:
        return {"messages": [AIMessage(content="⚠️ 没有检索结果可以总结")]}

    ctx = get_context(state, runtime)
    summary_mode = getattr(ctx, "search_summary_mode", "detailed")
    top_k = getattr(ctx, "search_summary_top_k", 6)
    if not isinstance(top_k, int) or top_k <= 0:
        top_k = len(state.search_results)

    # Filter: only summarize relevant results (score >= 0.4)
    def _safe_get_score(r: Dict[str, Any]) -> float:
        score = r.get("relevance_score", 0.5)
        try:
            return float(score)
        except (TypeError, ValueError):
            return 0.5
    
    relevant_results = [
        r for r in state.search_results
        if r.get("is_relevant", True) and _safe_get_score(r) >= 0.4
    ]

    scored_results = relevant_results or list(state.search_results)

    if not scored_results:
        return {"messages": [AIMessage(content="⚠️ 没有可用于总结的检索结果")] }

    # Sort by relevance score (desc) and trim to top_k
    sorted_results = sorted(
        scored_results,
        key=lambda r: float(r.get("relevance_score", 0.5)),
        reverse=True,
    )
    trimmed_results = sorted_results[:top_k] if top_k < len(sorted_results) else sorted_results

    filtered_count = len(scored_results) - len(trimmed_results)

    if summary_mode == "fast":
        message_lines = ["📝 快速摘要（无需调用大模型）:"]
        if relevant_results:
            message_lines.append(f"仅保留 {len(trimmed_results)} 条相关结果，已跳过 {filtered_count} 条。")
        else:
            message_lines.append(f"显示 {len(trimmed_results)} 条结果，未进行相关性筛选。")

        fast_summaries: List[Dict[str, Any]] = []
        for result in trimmed_results:
            source = result.get("source", "web")
            score = result.get("relevance_score", 0.5)
            metadata = result.get("metadata", {}) or {}
            title = result.get("title") or metadata.get("title") or metadata.get("paper_title") or ""
            url = (
                result.get("url")
                or metadata.get("url")
                or metadata.get("pdf_url")
                or (f"https://doi.org/{metadata.get('doi')}" if metadata.get("doi") else "")
                or result.get("raw_result", {}).get("url")
                or result.get("raw_result", {}).get("link")
                or ""
            )
            snippet = result.get("content", "")[:400]
            query = result.get("query", "")

            if source == "paper":
                snippet = (
                    metadata.get("abstract")
                    or metadata.get("summary")
                    or metadata.get("description")
                    or snippet
                )[:400]
            else:
                if not snippet:
                    snippet = (
                        result.get("raw_result", {}).get("content")
                        or result.get("raw_result", {}).get("snippet")
                        or result.get("raw_result", {}).get("raw_content")
                        or ""
                    )[:400]

            title = title or query or "搜索结果"
            message_lines.append(f"- {title}（得分 {score:.2f}）")
            fast_summaries.append(
                {
                    "query": query,
                    "title": title,
                    "url": url,
                    "summary": snippet or "未提供结果内容，建议手动查看链接。",
                    "content": snippet or "",
                    "source": source,
                    "relevance_score": score,
                }
            )

        # ========== 快速模式也显示摘要内容 ==========
        summary_preview = ["", "📊 **搜索结果摘要**：", ""]
        for idx, summary in enumerate(fast_summaries, 1):
            title = summary.get("title", "未知标题")
            summary_text = summary.get("summary", summary.get("content", ""))
            
            if isinstance(summary_text, str):
                summary_snippet = summary_text[:300] + "..." if len(summary_text) > 300 else summary_text
            else:
                summary_snippet = str(summary_text)[:300]
            
            summary_preview.append(f"**{idx}. {title}**")
            summary_preview.append(f"   {summary_snippet}")
            summary_preview.append("")
        
        all_messages_fast = [
            AIMessage(content="\n".join(message_lines)),
            AIMessage(content="\n".join(summary_preview)),
        ]

        return {
            "search_results": fast_summaries,
            "followup_channel": None,
            "messages": all_messages_fast,
        }

    if relevant_results and not trimmed_results:
        return {"messages": [AIMessage(content="⚠️ 没有相关结果可以总结（所有结果已被过滤）")]}

    model = load_chat_model(ctx.model)
    structured_model = model.with_structured_output(FileSummary)

    summaries: List[Dict[str, Any]] = []
    message_lines = ["📝 总结检索结果:"]
    if relevant_results:
        message_lines.append(f"仅总结 {len(trimmed_results)} 条相关结果，过滤 {len(state.search_results) - len(relevant_results)} 条不相关结果。")
    else:
        message_lines.append(f"未启用相关性过滤，本次总结前 {len(trimmed_results)} 条结果。")

    # Collect ONLY relevant results to summarize
    async def _summarize_single(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        channel = result.get("channel", result.get("source", "web"))
        source = result.get("source", "web")
        metadata = result.get("metadata", {}) or {}
        query = result.get("query", "")
        title = result.get("title") or metadata.get("title") or metadata.get("paper_title") or ""
        content = result.get("content") or ""
        url = (
            result.get("url")
            or metadata.get("url")
            or metadata.get("pdf_url")
            or (f"https://doi.org/{metadata.get('doi')}" if metadata.get("doi") else "")
            or ""
        )

        if (channel or "").lower() == "paper" or source in {"paper", "google_scholar"}:
            if not content:
                content = (
                    metadata.get("abstract")
                    or metadata.get("summary")
                    or metadata.get("description")
                    or ""
                )
            if not content:
                return None

            authors = metadata.get("authors") or []
            author_text = ", ".join(authors) if isinstance(authors, (list, tuple)) else str(authors)
            prompt = build_search_paper_summary_prompt(
                title=title,
                authors=author_text,
                published=metadata.get("published_date", ""),
                source=metadata.get("source", ""),
                query=query,
                abstract=content,
            )

            paper_source = metadata.get("source") or source or result.get("tool") or "google_scholar"
            citations = metadata.get("citations")
            keywords = metadata.get("keywords")
            references = metadata.get("references")

            try:
                file_summary = await structured_model.ainvoke([
                    HumanMessage(content=prompt)
                ])
                paper_entry = {
                    "query": query,
                    "paper_id": metadata.get("paper_id"),
                    "title": title or file_summary.filename,
                    "authors": author_text if author_text else None,
                    "abstract": content,
                    "content": content,
                    "summary": file_summary.summary,
                    "filename": file_summary.filename,
                    "doi": metadata.get("doi"),
                    "published_date": metadata.get("published_date"),
                    "updated_date": metadata.get("updated_date"),
                    "url": url,
                    "pdf_url": metadata.get("pdf_url"),
                    "source": paper_source,
                    "citations": citations,
                    "keywords": keywords,
                    "references": references,
                    "tool": result.get("tool"),
                    "metadata": metadata,
                }
                if keywords and isinstance(keywords, str):
                    paper_entry["keywords"] = keywords
                if references and isinstance(references, str):
                    paper_entry["references"] = references
                if citations is not None:
                    paper_entry["citations"] = citations
                # Remove None values for cleanliness
                paper_entry = {k: v for k, v in paper_entry.items() if v not in (None, "", [])}
                summaries.append(paper_entry)
                message_lines.append(f"- {file_summary.filename}: {file_summary.summary[:50]}...")
            except Exception:
                fallback_name = (title or query or "paper_result")[:30]
                paper_entry = {
                    "query": query,
                    "paper_id": metadata.get("paper_id"),
                    "title": title or fallback_name,
                    "authors": author_text if author_text else None,
                    "abstract": content,
                    "content": content,
                    "summary": content[:500],
                    "filename": fallback_name,
                    "doi": metadata.get("doi"),
                    "published_date": metadata.get("published_date"),
                    "updated_date": metadata.get("updated_date"),
                    "url": url,
                    "pdf_url": metadata.get("pdf_url"),
                    "source": paper_source,
                    "citations": citations,
                    "keywords": keywords,
                    "references": references,
                    "tool": result.get("tool"),
                    "metadata": metadata,
                }
                paper_entry = {k: v for k, v in paper_entry.items() if v not in (None, "", [])}
                summaries.append(paper_entry)
                message_lines.append(f"- {fallback_name}: (论文摘要，未生成总结)")
            return None

        if not content:
            content = (
                result.get("raw_result", {}).get("content")
                or result.get("raw_result", {}).get("snippet")
                or result.get("raw_result", {}).get("raw_content")
                or ""
            )

        if not content:
            return None

        prompt = build_search_web_summary_prompt(
            title=title or (result.get("raw_result", {}) or {}).get("title") or query,
            query=query,
            content=content,
            date_str=get_today_str(),
        )

        try:
            file_summary = await structured_model.ainvoke([
                HumanMessage(content=prompt)
            ])

            entry = {
                "query": query,
                "title": title,
                "url": url,
                "content": content,
                "filename": file_summary.filename,
                "summary": file_summary.summary,
                "source": source or "web",
            }
            return entry
        except Exception:
            return {
                "query": query,
                "title": title[:30] if title else "search_result",
                "url": url,
                "content": content,
                "filename": title[:30] if title else "search_result",
                "summary": content[:500],
                "source": source or "web",
            }

    tasks = [_summarize_single(result) for result in trimmed_results]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    for idx, result in enumerate(results):
        if isinstance(result, Exception):
            message_lines.append(f"- 项 {idx + 1}: 总结失败 ({result})")
            continue
        if result is None:
            continue
        summaries.append(result)
        preview = result.get("summary", "")
        message_lines.append(f"- {result.get('filename', result.get('title', '结果'))}: {preview[:50]}...")

    if not summaries and trimmed_results:
        message_lines.append("ℹ️ 未能生成结构化摘要，已回退到原始内容。")
        for result in trimmed_results:
            source = result.get("source", "web")
            channel = result.get("channel", source)
            metadata = result.get("metadata", {}) or {}
            title = (
                result.get("title")
                or metadata.get("title")
                or metadata.get("paper_title")
                or result.get("query")
                or "search_result"
            )
            url = (
                result.get("url")
                or metadata.get("url")
                or metadata.get("pdf_url")
                or (f"https://doi.org/{metadata.get('doi')}" if metadata.get("doi") else "")
                or ""
            )
            content = (
                result.get("content")
                or metadata.get("abstract")
                or metadata.get("summary")
                or metadata.get("description")
                or result.get("raw_result", {}).get("content")
                or result.get("raw_result", {}).get("snippet")
                or result.get("raw_result", {}).get("raw_content")
                or ""
            )
            if not content:
                content = "未提供摘要，建议查看原文链接。"
            fallback_summary = content[:500] if isinstance(content, str) else str(content)[:500]
            filename = title[:40].strip() or "search_result"
            entry: Dict[str, Any] = {
                "query": result.get("query", ""),
                "title": title,
                "url": url,
                "filename": filename,
                "summary": fallback_summary,
                "metadata": metadata,
                "tool": result.get("tool"),
            }
            if (channel or "").lower() == "paper" or source in {"paper", "google_scholar"}:
                entry.update({
                    "paper_id": metadata.get("paper_id"),
                    "authors": metadata.get("authors"),
                    "abstract": content,
                    "content": content,
                    "doi": metadata.get("doi"),
                    "published_date": metadata.get("published_date"),
                    "updated_date": metadata.get("updated_date"),
                    "pdf_url": metadata.get("pdf_url"),
                    "source": metadata.get("source") or source or "google_scholar",
                    "citations": metadata.get("citations"),
                    "keywords": metadata.get("keywords"),
                    "references": metadata.get("references"),
                })
            else:
                entry.update({
                    "content": content,
                    "source": source or "web",
                })
            entry = {k: v for k, v in entry.items() if v not in (None, "", [])}
            summaries.append(entry)
            message_lines.append(f"- {filename}: (未生成摘要，保留原始内容)")

    # Store summaries in search_results for next node
    
    # ========== 在对话框中显示每个结果的摘要 ==========
    summary_preview = ["", "📊 **搜索结果摘要**：", ""]
    for idx, summary in enumerate(summaries, 1):
        title = summary.get("title", "未知标题")
        summary_text = summary.get("summary", summary.get("abstract", summary.get("content", "")))
        
        # 截断摘要文本，避免过长
        if isinstance(summary_text, str):
            summary_snippet = summary_text[:300] + "..." if len(summary_text) > 300 else summary_text
        else:
            summary_snippet = str(summary_text)[:300]
        
        summary_preview.append(f"**{idx}. {title}**")
        summary_preview.append(f"   {summary_snippet}")
        summary_preview.append("")  # 空行分隔
    
    # 合并所有消息
    all_messages = [
        AIMessage(content="\n".join(message_lines)),
        AIMessage(content="\n".join(summary_preview)),
    ]
    
    return {
        "search_results": summaries,  # Replace with summarized results
        "followup_channel": None,
        "messages": all_messages,
    }


async def confirm_save_files_node(state: SearchState, runtime: Runtime[Context]) -> Dict:
    ctx = get_context(state, runtime)
    mode_value = getattr(ctx, "search_save_mode", "prompt")
    mode = str(mode_value).strip().lower()
    if mode not in {"prompt", "always", "never"}:
        mode = "prompt"

    if mode == "prompt" and getattr(ctx, "execution_mode", "autonomous") == "autonomous":
        mode = "always"

    if not state.search_results:
        note = "ℹ️ 当前没有可保存的检索摘要，已跳过保存步骤。"
        return {
            "save_files_consent": False,
            "messages": [AIMessage(content=note)],
        }

    if mode == "always":
        return {
            "save_files_consent": True,
            "messages": [AIMessage(content="💾 已根据配置自动保存检索结果。")],
        }
    if mode == "never":
        return {
            "save_files_consent": False,
            "messages": [AIMessage(content="ℹ️ 已根据配置跳过保存检索结果。")],
        }

    response = interrupt({
        "type": "choice",
        "prompt": (
            "是否将本次检索总结保存为 markdown 文件？\n"
            "保存路径: search-agent-file/"
        ),
        "options": ["yes", "no"],
    })

    def _extract_choice(value: Any) -> Optional[str]:
        """Normalize interrupt返回值，兼容多种结构."""

        if value is None:
            return None
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, str):
            return value
        if isinstance(value, (list, tuple)):
            for item in value:
                text = _extract_choice(item)
                if text:
                    return text
            return None
        if isinstance(value, dict):
            for key in ("value", "choice", "selected", "selection", "answer", "result", "id", "label", "text", "name", "title"):
                if key in value:
                    text = _extract_choice(value[key])
                    if text:
                        return text
        return None

    choice_text = _extract_choice(response)
    consent = False
    if choice_text:
        normalized = choice_text.strip().lower()
        if normalized in {"yes", "y", "true", "1", "save", "confirm"}:
            consent = True
        elif normalized in {"no", "n", "false", "0", "skip", "cancel"}:
            consent = False
        else:
            # 未能解析为明确选择，保留默认 False
            pass

    note = "💾 用户选择保存检索结果。" if consent else "ℹ️ 用户选择不保存检索结果。"
    return {
        "save_files_consent": consent,
        "messages": [AIMessage(content=note)],
    }


async def save_files_node(state: SearchState, runtime: Runtime[Context]) -> Dict:
    """Save summarized search results to a single consolidated file."""
    if not state.search_results:
        return {"messages": [AIMessage(content="⚠️ 没有内容可以保存")]}

    if not state.save_files_consent:
        return {
            "messages": [AIMessage(content="ℹ️ 已跳过保存检索结果文件。")],
        }

    # Create output directory (async)
    output_dir = Path(os.getenv("SEARCH_AGENT_OUTPUT_DIR", "search-agent-file"))
    await asyncio.to_thread(output_dir.mkdir, parents=True, exist_ok=True)

    # Generate single consolidated filename with topic
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = base64.urlsafe_b64encode(uuid.uuid4().bytes).rstrip(b"=").decode("ascii")[:8]

    # Create topic slug from objective or first query
    topic = state.objective or (state.search_queries[0] if state.search_queries else "search")
    # Clean topic for filename (remove special chars, limit length)
    topic_slug = "".join(c if c.isalnum() or c in (' ', '-', '_') else '' for c in topic)
    topic_slug = topic_slug.strip().replace(' ', '-')[:40]  # Max 40 chars

    filename = f"{topic_slug}_{timestamp}_{uid}.md"
    filepath = output_dir / filename

    # Build consolidated markdown content
    content_sections = []

    # Header section
    objective = state.objective or "检索任务"
    queries_summary = ", ".join(state.search_queries[:3]) if state.search_queries else "N/A"
    if len(state.search_queries) > 3:
        queries_summary += f" ... (共 {len(state.search_queries)} 个)"

    header = f"""# 检索总结：{objective}

**生成时间：** {get_today_str()} {datetime.now().strftime("%H:%M:%S")}
**检索查询：** {queries_summary}
**结果数量：** {len(state.search_results)}
**渠道：** {state.selected_channel.upper() if state.selected_channel else 'MIXED'}

---

"""
    content_sections.append(header)

    # Group results by query
    results_by_query: Dict[str, List[Dict[str, Any]]] = {}
    for result in state.search_results:
        query = result.get("query", "未知查询")
        if query not in results_by_query:
            results_by_query[query] = []
        results_by_query[query].append(result)

    # Add each query section
    for query_idx, (query, results) in enumerate(results_by_query.items(), start=1):
        query_section = f"## Query {query_idx}: {query}\n\n"

        for result_idx, result in enumerate(results, start=1):
            title = result.get("title") or "Search Result"
            metadata = result.get("metadata") or {}
            url = (
                result.get("url")
                or metadata.get("url")
                or metadata.get("pdf_url")
                or metadata.get("link")
                or result.get("raw_result", {}).get("url")
                or ""
            )
            summary = result.get("summary") or result.get("content") or "（暂无摘要）"
            content = result.get("content") or result.get("abstract") or ""
            source_label = (
                result.get("source")
                or result.get("channel")
                or metadata.get("source")
                or "web"
            )
            normalized_source = source_label.upper()

            result_section = f"### {query_idx}.{result_idx} {title}\n\n"
            if url:
                result_section += f"**URL:** {url}\n"
            result_section += f"**Source:** {normalized_source}\n"

            # Add metadata for papers (Google Scholar 等)
            is_paper = (result.get("channel") == "paper") or source_label in {"paper", "google_scholar"}
            if is_paper:
                authors = result.get("authors") or metadata.get("authors")
                if isinstance(authors, (list, tuple)):
                    authors = ", ".join(authors)
                if authors:
                    result_section += f"**Authors:** {authors}\n"
                if result.get("paper_id"):
                    result_section += f"**Paper ID:** {result.get('paper_id')}\n"
                doi = result.get("doi") or metadata.get("doi")
                if doi:
                    result_section += f"**DOI:** {doi}\n"
                published = result.get("published_date") or metadata.get("published_date")
                if published:
                    result_section += f"**Published:** {published}\n"
                citations = result.get("citations") or metadata.get("citations")
                if citations:
                    result_section += f"**Citations:** {citations}\n"
                keywords = result.get("keywords") or metadata.get("keywords")
                if keywords:
                    if isinstance(keywords, (list, tuple)):
                        keywords = ", ".join(str(k) for k in keywords)
                    result_section += f"**Keywords:** {keywords}\n"

            result_section += f"\n#### 摘要\n{summary}\n\n"

            if content:
                result_section += f"#### 原始内容\n{content}\n\n"

            result_section += "---\n\n"
            query_section += result_section

        content_sections.append(query_section)

    # Combine all sections
    final_content = "".join(content_sections)

    # Write consolidated file (async)
    saved_files: List[str] = list(state.saved_files)
    try:
        await asyncio.to_thread(filepath.write_text, final_content, encoding="utf-8")
        saved_files.append(str(filepath))

        message = f"""💾 保存检索结果到综合文件:
- {filename}
- 包含 {len(state.search_results)} 个结果
- 覆盖 {len(results_by_query)} 个查询

✅ 已保存到 search-agent-file/
💡 使用 'rag index search-agent-file/' 来索引此文件"""

    except Exception as exc:
        message = f"❌ 保存失败: {exc}"

    return {
        "saved_files": saved_files,
        "messages": [AIMessage(content=message)],
    }


def _route_after_analyze(state: SearchState) -> Literal["prepare_web_queries", "prepare_paper_queries"]:
    if state.selected_channel == "paper":
        return "prepare_paper_queries"
    return "prepare_web_queries"


def _route_after_validate(state: SearchState) -> Literal[
    "prepare_web_queries", "prepare_paper_queries", "summarize_results"
]:
    if state.followup_channel == "paper":
        return "prepare_paper_queries"
    if state.followup_channel == "web":
        return "prepare_web_queries"
    return "summarize_results"


def _route_after_confirm(state: SearchState) -> Literal["save_files", "__end__"]:
    return "save_files" if state.save_files_consent else "__end__"


def build_search_agent_graph() -> StateGraph[SearchState]:
    builder = StateGraph(SearchState, input_schema=SearchInput, context_schema=Context)
    builder.add_node("analyze_queries", analyze_queries_node)
    builder.add_node("prepare_web_queries", prepare_web_queries_node)
    builder.add_node("execute_web_queries", execute_web_queries_node)
    builder.add_node("prepare_paper_queries", prepare_paper_queries_node)
    builder.add_node("execute_paper_queries", execute_paper_queries_node)
    builder.add_node("think_and_validate", think_and_validate_node)  # NEW: quality check
    builder.add_node("summarize_results", summarize_results_node)
    builder.add_node("confirm_save_files", confirm_save_files_node)
    builder.add_node("save_files", save_files_node)

    builder.add_edge("__start__", "analyze_queries")
    builder.add_conditional_edges("analyze_queries", _route_after_analyze)

    builder.add_edge("prepare_web_queries", "execute_web_queries")
    builder.add_edge("execute_web_queries", "think_and_validate")  # Add validation

    builder.add_edge("prepare_paper_queries", "execute_paper_queries")
    builder.add_edge("execute_paper_queries", "think_and_validate")  # Add validation

    builder.add_conditional_edges("think_and_validate", _route_after_validate)
    builder.add_edge("summarize_results", "confirm_save_files")
    builder.add_conditional_edges("confirm_save_files", _route_after_confirm)
    builder.add_edge("save_files", "__end__")

    return builder.compile(name="Search Agent")
MAX_PLAN_QUERIES = 6
