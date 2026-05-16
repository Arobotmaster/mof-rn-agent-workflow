"""Planner agent that generates a structured research plan and key questions."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import json
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from common.context import Context
from common.prompts import (
    build_planner_fallback_prompt,
    build_planner_prompt,
)
from common.utils import load_chat_model


@dataclass
class PlannerInput:
    objective: str
    context: Optional[str] = None


@dataclass
class PlannerState:
    objective: str = ""
    context: Optional[str] = None
    plan_steps: List[Dict[str, str]] = field(default_factory=list)
    key_questions: List[str] = field(default_factory=list)
    plan_summary: Optional[str] = None
    todos: List[Dict[str, str]] = field(default_factory=list)
    planning_prompt: Optional[str] = None
    raw_plan: Optional[Dict[str, Any]] = None
    messages: List[AIMessage] = field(default_factory=list)


class PlanStep(BaseModel):
    step: str = Field(description="Short title of the step")
    rationale: str = Field(description="Why this step is needed")
    deliverable: str = Field(description="Expected output or decision")
    recommended_agent: str = Field(
        default="human",
        description=(
            "Name of the agent best suited to execute this step. "
            "Choose from planner, search, rag, memory, or human."
        )
    )


class PlannerOutput(BaseModel):
    summary: str = Field(description="High-level summary of the approach")
    steps: List[PlanStep] = Field(description="Ordered list of steps")
    key_questions: List[str] = Field(description="Key questions to investigate")


async def prepare_prompt_node(state: PlannerState, runtime: Runtime[Context]) -> Dict:
    """Assemble the structured prompt used for planning.

    Minimal enhancement: inject current agent capabilities and recent context so the
    planned steps are executable under the user's current settings. We keep this
    lightweight to avoid changing downstream schema/logic.
    """
    # Gather lightweight capability hints from the runtime Context
    ctx = runtime.context if (runtime and getattr(runtime, "context", None)) else Context()
    workflow_mode = getattr(ctx, "execution_mode", "autonomous")
    rag_index_mode = getattr(ctx, "rag_index_mode", "ocr_index")
    rag_ocr_required = getattr(ctx, "rag_require_deepseek_ocr", False)
    caps = [
        f"- Paper Search: {'ON' if getattr(ctx, 'enable_paper_search', True) else 'OFF'}",
        f"- RAG Tools: {'ON' if getattr(ctx, 'enable_rag_tools', False) else 'OFF'}",
        f"- Workflow Mode: {workflow_mode}",
        f"- RAG Index Mode: {rag_index_mode}",
        f"- DeepSeek OCR Required: {'YES' if rag_ocr_required else 'NO'}",
        f"- Max Search Rounds: {getattr(ctx, 'default_search_max_rounds', 3)}",
        f"- Max Web Results/Query: {getattr(ctx, 'default_search_max_web_results', 5)}",
        f"- Max Paper Results/Query: {getattr(ctx, 'default_search_max_paper_results', 8)}",
    ]

    # Compose an enhanced background context for the planner prompt
    context_text = (state.context or "").strip()
    enhanced_context = "\n".join(
        part for part in [
            context_text,
            "----\n[Agent Capabilities]\n" + "\n".join(caps),
        ] if part
    ) or None

    # Domain-specific switch: if objective/context mentions MOF + HT/HTCS/high-throughput
    text_for_match = f"{state.objective}\n{enhanced_context or ''}".lower()
    is_ht = any(k in text_for_match for k in ["htcs", "高通量", "high-throughput"])

    prompt = build_planner_prompt(state.objective, enhanced_context)
    preview = prompt.splitlines()[0] if prompt else "规划中"
    return {
        "planning_prompt": prompt,
        "messages": [AIMessage(content=f"🧭 规划准备: {preview}")],
    }


async def invoke_planner_model_node(state: PlannerState, runtime: Runtime[Context]) -> Dict:
    """Call the LLM with structured output to obtain the raw plan."""
    prompt = state.planning_prompt
    if not prompt:
        # Fallback in case prompt not prepared (defensive)
        prompt = build_planner_fallback_prompt(state.objective, state.context)

    ctx = runtime.context if (runtime and getattr(runtime, "context", None)) else Context()
    model = load_chat_model(ctx.model)
    structured = model.with_structured_output(PlannerOutput)

    fallback_used = False
    steps_payload = []
    key_questions = []
    summary = ""
    error_message = ""

    try:
        result = await structured.ainvoke([
            {"role": "user", "content": prompt}
        ])

        steps_payload = [step.dict() for step in result.steps]
        key_questions = list(result.key_questions)
        summary = result.summary

    except Exception as e:
        # Catch any JSON parsing errors or validation errors
        fallback_used = True
        error_message = f"模型输出解析失败: {str(e)[:200]}"
        # Keep empty lists to trigger fallback below
    if not steps_payload:
        # Provide a deterministic fallback plan when the model fails
        fallback_used = True
        summary = summary or "制定了解 MOF 的基础研究路线。"
        steps_payload = [
            {
                "step": "澄清目标",
                "rationale": "确认想了解的 MOF 维度（概念、应用、最新研究等），避免范围过大。",
                "deliverable": "聚焦后的研究问题清单",
                "recommended_agent": "planner",
            },
            {
                "step": "资料检索 [paper]",
                "rationale": "通过 search 代理或外部检索渠道获取权威入门资料和综述。",
                "deliverable": "基础资料链接和摘要",
                "recommended_agent": "search",
            },
            {
                "step": "深入分析与整合",
                "rationale": "使用 RAG 整合重点信息并形成最终输出。",
                "deliverable": "结构化的总结与行动建议",
                "recommended_agent": "rag",
            },
        ]
        if not key_questions:
            key_questions = [
                "MOF 的核心结构与性能优势是什么？",
                "MOF 在哪些能源或环境场景中应用最广泛？",
                "近两年 MOF 研究有哪些值得关注的突破？",
            ]

    plan_payload: Dict[str, Any] = {
        "summary": summary,
        "steps": steps_payload,
        "key_questions": key_questions,
    }
    
    if fallback_used and error_message:
        status_note = f"⚠️ {error_message}\n已启用兜底方案（{len(steps_payload)} 个步骤）"
    elif fallback_used:
        status_note = f"⚠️ 规划模型返回异常，已启用兜底方案（{len(steps_payload)} 个步骤）"
    else:
        status_note = f"✅ 规划模型完成: 共生成 {len(steps_payload)} 个步骤"
    return {
        "raw_plan": plan_payload,
        "messages": [
            AIMessage(content=f"🤖 {status_note}"),
        ],
    }


async def format_plan_node(state: PlannerState, runtime: Runtime[Context]) -> Dict:
    """Transform raw model output into planner state artifacts."""
    from datetime import datetime

    plan_payload = state.raw_plan or {}
    steps = plan_payload.get("steps", [])
    summary = plan_payload.get("summary")
    key_questions = plan_payload.get("key_questions", [])

    if not steps:
        return {
            "messages": [
                AIMessage(content="⚠️ 规划失败：未生成有效步骤")
            ],
        }

    ctx = runtime.context if (runtime and getattr(runtime, "context", None)) else Context()
    rag_mode = getattr(ctx, "rag_index_mode", "ocr_index")

    def _normalize_summary_text(raw: Any) -> str:
        if raw is None:
            return ""
        if isinstance(raw, str):
            text = raw.strip()
            lines = []
            for line in text.splitlines() or [""]:
                stripped = line.strip()
                if stripped.startswith(">"):
                    stripped = stripped.lstrip("> ").strip()
                if stripped:
                    lines.append(stripped)
            text = "\n".join(lines).strip()
            # If the text looks like JSON, try to flatten it.
            if text.startswith("{") or text.startswith("["):
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    return text
                return _normalize_summary_text(parsed)
            return text
        if isinstance(raw, dict):
            parts: List[str] = []
            for key, value in raw.items():
                if not value:
                    continue
                parts.append(f"{key}: {_normalize_summary_text(value)}")
            return "；".join(parts) if parts else ""
        if isinstance(raw, (list, tuple, set)):
            items = [str(_normalize_summary_text(item)).strip() for item in raw if item]
            return "；".join(item for item in items if item)
        return str(raw)

    def _detect_search_channel(title: str) -> Optional[str]:
        lower = title.lower()
        if "[web+paper" in lower or ("[web" in lower and "[paper" in lower):
            return "web+paper"
        if "[web" in lower:
            return "web"
        if "[paper" in lower:
            return "paper"
        return None

    def _default_search_channel() -> str:
        # Search agent supports both channels by default.
        return "web+paper"

    def _rag_operation_label(mode: str) -> str:
        mapping = {
            "ocr": "OCR→检索",
            "index": "索引→检索",
            "ocr_index": "OCR→索引→检索",
            "disabled": "检索（使用现有索引）",
        }
        return mapping.get(mode, "检索")

    summary_text = _normalize_summary_text(summary) or "待补充"

    todos: List[Dict[str, Any]] = []
    normalized_steps: List[Dict[str, Any]] = []
    summary_lines = [
        "📋 规划结果:",
        f"总览: {summary_text}",
        "🗂️ 待办清单:",
    ]

    def _sanitize_deliverable_text(text: str) -> str:
        """Remove rigid numeric quotas from deliverable text.

        Keeps the description but strips patterns like "2-3 篇", "≤1 页", "3 个" 等，
        以符合“按能力规划，不限定具体数量”的要求。
        """
        if not isinstance(text, str):
            return str(text)
        s = text
        # ranges like 2-3 篇 / 4–6 个
        s = re.sub(r"\b\d+\s*[\-–~]\s*\d+\s*(篇|个|份|页|条|项|例|条目)\b", "", s)
        # simple count like 1 页/3 个/2 篇/10 条/100 字
        s = re.sub(r"(≤|≥|≈)?\s*\d+\s*(页|字|篇|个|份|条|项|例|条目)\b", "", s)
        # clean extra spaces and punctuation leftovers
        s = re.sub(r"\s{2,}", " ", s)
        s = s.strip(" 、，,.:：")
        return s

    for idx, step in enumerate(steps, 1):
        agent_label = step.get("recommended_agent") or "human"
        agent_hint = agent_label.lower()
        step_title = step.get("step", "未命名任务")
        deliverable = _sanitize_deliverable_text(step.get("deliverable", ""))
        rationale = step.get("rationale", "")

        detail_parts: List[str] = []
        if agent_hint == "search":
            channel = _detect_search_channel(step_title) or _default_search_channel()
            detail_parts.append(f"渠道: {channel}")
            step_channel_hint = channel
        elif agent_hint == "rag":
            operation = _rag_operation_label(rag_mode)
            detail_parts.append(f"操作: {operation}")
            step_channel_hint = None
        else:
            step_channel_hint = None

        detail_text = ""
        if detail_parts:
            detail_text = " — " + " — ".join(detail_parts)

        content = f"{idx}. {step_title}{detail_text} — 产出: {deliverable}"

        # 创建增强型 todo 项
        todo_payload = {
            "id": str(idx),
            "content": content,
            "status": "pending",
            "recommended_agent": agent_label,
            "rationale": rationale,
            "deliverable": deliverable,
            "started_at": None,
            "completed_at": None,
            "output": None,
        }
        todos.append(todo_payload)

        step_enriched = dict(step)
        if detail_parts:
            step_enriched["execution_hint"] = "；".join(detail_parts)
        if agent_hint == "search":
            step_enriched["search_channel"] = step_channel_hint or _default_search_channel()
        elif agent_hint == "rag":
            step_enriched["rag_operation"] = _rag_operation_label(rag_mode)
        step_enriched["recommended_agent"] = agent_label
        normalized_steps.append(step_enriched)

        summary_lines.append(f"⏳ ({agent_label}) {content}")
        summary_lines.append(f"  理由: {rationale}")

    if key_questions:
        summary_lines.append("🔍 关键问题:")
        summary_lines.extend([f"- {q}" for q in key_questions])

    summary_lines.append("")
    summary_lines.append("💡 提示: 使用任务管理工具执行任务:")
    summary_lines.append("  - list_all_tasks() 查看所有任务")
    summary_lines.append("  - start_task_execution(\"1\") 开始执行任务1")
    summary_lines.append("  - get_current_task() 查看当前任务")

    return {
        "plan_steps": normalized_steps or steps,
        "key_questions": key_questions,
        "plan_summary": summary_text,
        "todos": todos,
        "plan_created_at": datetime.now().isoformat(),
        "messages": [
            AIMessage(content="\n".join(summary_lines))
        ],
    }


def build_planner_agent_graph() -> StateGraph[PlannerState]:
    builder = StateGraph(PlannerState, input_schema=PlannerInput, context_schema=Context)
    builder.add_node("prepare_prompt", prepare_prompt_node)
    builder.add_node("invoke_planner_model", invoke_planner_model_node)
    builder.add_node("format_plan", format_plan_node)

    builder.add_edge("__start__", "prepare_prompt")
    builder.add_edge("prepare_prompt", "invoke_planner_model")
    builder.add_edge("invoke_planner_model", "format_plan")
    builder.add_edge("format_plan", "__end__")

    return builder.compile(name="Planner Agent")
