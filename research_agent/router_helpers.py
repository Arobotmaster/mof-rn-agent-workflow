"""Helper functions for human_router node.

This module contains extracted logic from the human_router to improve
maintainability and testability.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.runtime import Runtime

from common.context import Context
from common.prompts import build_router_system_prompt, format_status_dashboard
from common.utils import load_chat_model

try:
    from .state import ResearchState
except ImportError:
    from research_agent.state import ResearchState


# Todo status emoji mapping (aligned with todo_tools.py and graph.py)
TODO_EMOJI = {
    "pending": "⏳",
    "in_progress": "🔄",
    "awaiting_confirmation": "⏸️",  # 等待用户确认
    "completed": "✅",
}


@dataclass
class RouterSuggestion:
    """Guidance for next action recommended by the router."""

    hint_id: str
    message: str
    agent: Optional[str] = None
    updates: Dict[str, Any] = field(default_factory=dict)
    auto_invoke: bool = False


def _guess_search_channel(text: str) -> Optional[str]:
    """Heuristically determine preferred search channel from todo text."""

    lowered = (text or "").lower()
    if not lowered:
        return None

    if "[paper]" in lowered or "论文" in lowered or "综述" in lowered or "journal" in lowered:
        return "paper"
    if "[web]" in lowered or "数据库" in lowered or "工具" in lowered or "网站" in lowered or "案例" in lowered:
        return "web"
    if "权威" in lowered or "核心" in lowered or "定义" in lowered or "foundation" in lowered:
        return "paper"
    if "最新" in lowered or "趋势" in lowered or "应用" in lowered or "案例" in lowered:
        return "web"
    return None


# ==================== Task Dispatch (direct tool calls via router) ====================

try:
    from .task_management_tools import TASK_MANAGEMENT_TOOLS
except ImportError:  # pragma: no cover
    from research_agent.task_management_tools import TASK_MANAGEMENT_TOOLS

_TOOLS_BY_NAME = {tool.name: tool for tool in TASK_MANAGEMENT_TOOLS}

def _invoke_task_tool(tool_name: str, args: Dict[str, Any], state: ResearchState):
    """Invoke a task management tool directly from the router.

    Returns Command or dict with messages, mirroring tool behavior.
    """
    tool = _TOOLS_BY_NAME.get(tool_name)
    if not tool:
        return None
    tool_args = dict(args or {})
    # Inject state via explicit arg; InjectedToolCallId must be part of top-level ToolCall
    tool_args["state"] = state
    call_id = f"router:{tool_name}"
    tool_call = {
        "type": "tool_call",
        "name": tool_name,
        "args": tool_args,
        # LangChain BaseTool may read either 'id' or 'tool_call_id' depending on version
        "id": call_id,
        "tool_call_id": call_id,
    }
    return tool.invoke(tool_call)

def dispatch_task_command(user_text: str, state: ResearchState, runtime: Runtime[Context]):
    """Handle simple task commands directly in router.

    - start_task_execution('id') 或 中文触发“开始执行/下一步/继续”
    - complete_task(task_id='x', output='...')
    - list_all_tasks() / get_current_task()
    """
    import re
    text = (user_text or "").strip()
    lower = text.lower()

    # 1) 显式函数：start_task_execution('id')
    m = re.search(r"start_task_execution\s*\(\s*['\"]?(\d+)['\"]?\s*\)", lower)
    if m:
        return _invoke_task_tool("start_task_execution", {"task_id": m.group(1)}, state)

    # 2) 显式函数：complete_task(task_id='x', output='...')
    m = re.search(r"complete_task\s*\(\s*task_id\s*=\s*['\"]?(\d+)['\"]?\s*,\s*output\s*=\s*['\"](.+?)['\"]\s*\)", text)
    if m:
        return _invoke_task_tool("complete_task", {"task_id": m.group(1), "output": m.group(2)}, state)

    # 3) 中文快速触发：开始执行/下一步/继续
    if any(k in lower for k in ["开始执行", "开始任务", "启动任务", "下一步", "继续"]):
        first_pending = next((t.get("id") for t in (state.todos or []) if t.get("status") == "pending"), None)
        if first_pending:
            return _invoke_task_tool("start_task_execution", {"task_id": str(first_pending)}, state)

    # 4) 查询类
    if lower in {"list_all_tasks()", "任务列表", "所有任务"}:
        msg = _invoke_task_tool("list_all_tasks", {}, state)
        return msg
    if lower in {"get_current_task()", "当前任务"}:
        msg = _invoke_task_tool("get_current_task", {}, state)
        return msg

    return None


# ==================== User Input Extraction ====================

def extract_user_input_and_check_duplicate(
    state: ResearchState,
) -> Tuple[str, int, bool]:
    """Extract latest user input and check if already processed.

    Args:
        state: Current research state

    Returns:
        Tuple of (user_text, human_count, already_processed)
    """
    messages = list(state.messages)
    human_count = sum(1 for msg in messages if getattr(msg, "type", None) == "human")

    def _coerce_content(value: Any) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts: List[str] = []
            for part in value:
                if isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str):
                        parts.append(text)
                elif isinstance(part, str):
                    parts.append(part)
            if parts:
                return "".join(parts)
        return str(value)

    user_text = ""
    for msg in reversed(messages):
        if hasattr(msg, "type") and msg.type == "human":
            user_text = _coerce_content(msg.content)
            break

    already_processed = human_count <= state.processed_human_messages

    return user_text, human_count, already_processed


# ==================== Tool Settings Management ====================

class ToolSettingsManager:
    """Manages tool configuration and settings."""

    def __init__(self, tool_configs: Dict[str, Dict[str, Any]]):
        self.tool_configs = tool_configs
        self.current_settings: Dict[str, bool] = {}
        self.updates: Dict[str, Any] = {}

    def sync_settings(
        self,
        state: ResearchState,
        runtime: Runtime[Context]
    ) -> Dict[str, bool]:
        """Synchronize tool settings from runtime context.

        Returns:
            Current tool settings dictionary
        """
        # Safely get context
        ctx = runtime.context if (runtime and getattr(runtime, "context", None)) else Context()

        for key, cfg in self.tool_configs.items():
            attr = cfg["attr"]
            current_value = bool(getattr(ctx, attr, False))

            # Apply defaults on first sync
            if not state.tool_settings_initialized and cfg.get("default") is not None:
                desired_default = bool(cfg["default"])
                if current_value != desired_default:
                    # Try to update context if possible
                    if runtime and getattr(runtime, "context", None):
                        setattr(runtime.context, attr, desired_default)
                    current_value = desired_default

            self.current_settings[key] = current_value

        # Track updates
        if (not state.tool_settings_initialized) or (state.tool_settings != self.current_settings):
            self.updates["tool_settings"] = self.current_settings.copy()
        if not state.tool_settings_initialized:
            self.updates["tool_settings_initialized"] = True

        return self.current_settings

    def format_summary(self, separator: str = "，") -> str:
        """Format tool settings as a readable string."""
        if not self.current_settings:
            return "无可用工具"

        parts: List[str] = []
        for key, cfg in self.tool_configs.items():
            label = cfg["label"]
            status = "开" if self.current_settings.get(key, False) else "关"
            parts.append(f"{label}:{status}")

        return separator.join(parts)

    def set_tool_flag(
        self,
        tool_key: str,
        enabled: bool,
        runtime: Runtime[Context]
    ) -> bool:
        """Enable or disable a tool.

        Returns:
            True if the setting changed, False otherwise
        """
        cfg = self.tool_configs[tool_key]
        attr = cfg["attr"]
        
        ctx = runtime.context if (runtime and getattr(runtime, "context", None)) else Context()
        current = bool(getattr(ctx, attr, False))

        if current != enabled:
            if runtime and getattr(runtime, "context", None):
                setattr(runtime.context, attr, enabled)

        self.current_settings[tool_key] = enabled
        self.updates["tool_settings"] = self.current_settings.copy()

        return current != enabled


# ==================== Status Dashboard ====================

def render_status_dashboard(
    state: ResearchState,
    tool_summary: str,
    *,
    workflow_mode_label: Optional[str] = None,
    rag_index_mode: Optional[str] = None,
) -> str:
    """Render the status dashboard showing current research state."""

    return format_status_dashboard(
        objective=state.objective,
        plan_summary=state.plan_summary,
        todos=list(state.todos),
        tool_summary=tool_summary,
        rag_answer=state.rag_answer,
        memory_snippet=state.memory_updated_content,
        workflow_mode=workflow_mode_label,
        rag_index_mode=rag_index_mode,
    )


# ==================== Command Handling ====================

def handle_tool_toggle_commands(
    user_text: str,
    tool_configs: Dict[str, Dict[str, Any]],
    tool_manager: ToolSettingsManager,
    runtime: Runtime[Context],
) -> Optional[str]:
    """Handle tool enable/disable commands.

    Returns:
        Response message if command matched, None otherwise
    """
    user_lower = user_text.lower().strip()
    enable_triggers = ["enable", "开启", "启用", "打开", "启动"]
    disable_triggers = ["disable", "关闭", "禁用", "停用"]

    for tool_key, cfg in tool_configs.items():
        aliases = cfg.get("aliases", [])
        alias_hit = any(alias in user_lower for alias in aliases)
        if not alias_hit:
            continue

        # Enable command
        if any(trigger in user_lower for trigger in enable_triggers):
            changed = tool_manager.set_tool_flag(tool_key, True, runtime)
            label = cfg["label"]
            hint = cfg.get("hint")

            if changed:
                content = f"🛠️ 已开启 {label}。"
                if hint:
                    content += f"\n提示: {hint}"
            else:
                content = f"ℹ️ {label} 已处于开启状态。"

            return content

        # Disable command
        if any(trigger in user_lower for trigger in disable_triggers):
            changed = tool_manager.set_tool_flag(tool_key, False, runtime)
            label = cfg["label"]

            if changed:
                content = f"🛠️ 已关闭 {label}。"
            else:
                content = f"ℹ️ {label} 已经是关闭状态。"

            return content

    return None


def handle_tool_status_command(
    user_text: str,
    tool_configs: Dict[str, Dict[str, Any]],
    current_tool_settings: Dict[str, bool],
) -> Optional[str]:
    """Handle tool status query commands.

    Returns:
        Status message if command matched, None otherwise
    """
    user_lower = user_text.lower().strip()
    normalized_lower = user_lower.replace("：", ":")
    stripped_command = normalized_lower.strip()

    tool_status_commands = {
        "tools", "tool", "工具", "工具状态", "tools status", "tool status",
    }

    if stripped_command in tool_status_commands:
        status_lines = ["🛠️ 当前工具状态:"]
        for key, cfg in tool_configs.items():
            label = cfg["label"]
            status = "开启" if current_tool_settings.get(key, False) else "关闭"
            status_lines.append(f"- {label}: {status}")
        status_lines.append("使用 '开启 <工具名>' / '关闭 <工具名>' 或 'enable/disable <tool>' 调整设置。")
        return "\n".join(status_lines)

    return None


def handle_todo_list_command(user_text: str, state: ResearchState) -> Optional[str]:
    """Handle todo list query commands.

    Returns:
        Todo list message if command matched, None otherwise
    """
    user_lower = user_text.lower().strip()
    normalized_lower = user_lower.replace("：", ":")
    stripped_command = normalized_lower.strip()

    todo_list_commands = {"todo", "todos", "任务", "任务列表", "todo list"}

    if stripped_command in todo_list_commands:
        all_todos = list(state.todos)
        if not all_todos:
            return "📋 当前没有任务"

        status_lines = ["📋 任务列表:"]
        for idx, todo in enumerate(all_todos, 1):
            status_emoji = TODO_EMOJI.get(todo.get("status"), "❓")
            agent_hint = todo.get("recommended_agent")
            agent_prefix = f"[{agent_hint}] " if agent_hint else ""
            status = todo.get("status", "unknown")
            status_lines.append(
                f"{idx}. {status_emoji} {agent_prefix}{todo.get('content', '')} ({status})"
            )
        return "\n".join(status_lines)

    return None


def handle_complete_task_command(user_text: str, state: ResearchState) -> Optional[Tuple[str, Optional[Dict]]]:
    """Handle manual task completion commands.

    Returns:
        Tuple of (message, state_update) if command matched, None otherwise
    """
    user_lower = user_text.lower().strip()
    all_todos = list(state.todos)

    if user_lower.startswith(("complete ", "完成 ")):
        match = re.search(r"(\d+)", user_text)
        if match:
            task_num = int(match.group(1))
            if 1 <= task_num <= len(all_todos):
                updated_todos = [dict(todo) for todo in all_todos]
                updated_todos[task_num - 1]["status"] = "completed"
                content = updated_todos[task_num - 1].get("content", "")
                message = f"✅ 已标记任务 {task_num} 为完成: {content}"
                return message, {"todos": updated_todos}
            else:
                message = f"❌ 无效的任务编号: {task_num}（有效范围: 1-{len(all_todos)}）"
                return message, None
        else:
            message = "❌ 请指定任务编号，例如: 'complete 1' 或 '完成 2'"
            return message, None

    return None


def handle_task_confirmation_command(user_text: str, state: ResearchState) -> Optional[Tuple[str, Optional[Dict]]]:
    """Handle user confirmation or retry for tasks in awaiting_confirmation status.

    Supports commands:
    - confirm / 确认 / ok: Mark awaiting_confirmation task as completed
    - retry / 重试: Mark awaiting_confirmation task back to pending for re-execution

    Returns:
        Tuple of (message, state_update) if command matched, None otherwise
    """
    user_lower = user_text.lower().strip()
    all_todos = list(state.todos)

    # Find the first task awaiting confirmation
    awaiting_todo = None
    awaiting_idx = -1
    for idx, todo in enumerate(all_todos):
        if todo.get("status") == "awaiting_confirmation":
            awaiting_todo = todo
            awaiting_idx = idx
            break

    if not awaiting_todo:
        return None  # No task awaiting confirmation

    # Handle confirm command
    confirm_triggers = ["confirm", "确认", "ok", "好的", "完成"]
    if any(trigger in user_lower for trigger in confirm_triggers):
        updated_todos = [dict(todo) for todo in all_todos]
        updated_todos[awaiting_idx]["status"] = "completed"
        content = updated_todos[awaiting_idx].get("content", "")
        output = updated_todos[awaiting_idx].get("output", "")
        
        message = f"✅ 已确认任务完成: {content}"
        if output:
            message += f"\n产出: {output}"
        
        return message, {"todos": updated_todos}

    # Handle retry command
    retry_triggers = ["retry", "重试", "重新执行", "再试一次"]
    if any(trigger in user_lower for trigger in retry_triggers):
        updated_todos = [dict(todo) for todo in all_todos]
        updated_todos[awaiting_idx]["status"] = "pending"
        # Clear previous output and timestamp
        updated_todos[awaiting_idx].pop("output", None)
        updated_todos[awaiting_idx].pop("completed_at", None)
        content = updated_todos[awaiting_idx].get("content", "")
        
        message = f"🔄 已将任务设为待执行，可重新执行: {content}"
        
        return message, {"todos": updated_todos}

    return None


# ==================== Agent Routing ====================


def _find_todo_by_id(todos: List[Dict[str, Any]], todo_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not (todos and todo_id):
        return None
    for todo in todos:
        if todo.get("id") == todo_id:
            return todo
    return None


def _find_first_todo_with_status(todos: List[Dict[str, Any]], status: str) -> Optional[Dict[str, Any]]:
    for todo in todos:
        if todo.get("status") == status:
            return todo
    return None


def _sanitize_hint_text(value: Optional[str], fallback: str) -> str:
    if value:
        stripped = value.strip()
        if stripped:
            return stripped
    return fallback


def generate_proactive_suggestion(state: ResearchState) -> Optional[RouterSuggestion]:
    """Generate a proactive hint for the user based on current workflow state."""

    todos = list(state.todos or [])
    last_hint = getattr(state, "last_router_hint", None)
    workflow_mode = getattr(state, "workflow_mode", "autonomous")
    rag_abort_reason = getattr(state, "rag_abort_reason", None)

    if rag_abort_reason:
        hint_id = "hint_rag_abort"
        if last_hint != hint_id:
            message = (
                f"⚠️ RAG 执行已终止：{rag_abort_reason}"
                "。请提供现有 collection_name 或在设置中启用索引后重试。"
            )
            return RouterSuggestion(
                hint_id=hint_id,
                message=message,
                agent=None,
                auto_invoke=False,
            )

    # No plan / no objective -> encourage planner
    if not todos:
        if not state.objective:
            hint_id = "hint_no_objective"
            if last_hint == hint_id:
                return None
            message = (
                "📌 当前尚未设定研究目标。可输入 `planner <研究目标>` 生成计划。"
            )
            # Auto-invoke planner when user已输入自然语言查询但未显式写 planner
            return RouterSuggestion(
                hint_id=hint_id,
                message=message,
                agent="planner_agent",
                auto_invoke=(workflow_mode == "autonomous"),
            )
        if state.plan_status != "active":
            hint_id = f"hint_plan_status_{state.plan_status}"
            if last_hint == hint_id:
                return None
            message = (
                "📋 当前计划状态为暂停或已完成。若需继续，请输入 `planner <新任务>` 创建新的研究计划。"
            )
            return RouterSuggestion(
                hint_id=hint_id,
                message=message,
                agent="planner_agent",
                auto_invoke=(workflow_mode == "autonomous"),
            )
        return None

    # Active task in progress → recommend appropriate agent
    current_todo = _find_todo_by_id(todos, state.current_task_id)
    if state.execution_mode == "executing" and current_todo:
        recommended_agent = (current_todo.get("recommended_agent") or "").lower()
        todo_id = current_todo.get("id", "?")
        content = current_todo.get("content", "")
        deliverable = current_todo.get("deliverable", "")
        description = content or deliverable or "当前任务"

        if recommended_agent in {"search", "rag", "memory"}:
            hint_id = f"hint_task_{todo_id}_{recommended_agent}"
            if last_hint == hint_id:
                return None

            agent_map = {
                "search": "search_agent",
                "rag": "rag_agent",
                "memory": "memory_agent",
            }
            sample_query = _sanitize_hint_text(
                current_todo.get("content") or current_todo.get("deliverable"),
                state.objective or "MOF 研究问题",
            )
            message = (
                f"🔄 任务 {todo_id} 正在执行，需要 {recommended_agent} 代理配合。"
                f" 建议输入 `{recommended_agent} {sample_query}` 继续推进。"
            )

            updates: Dict[str, Any] = {}
            auto_invoke = False

            if recommended_agent == "search":
                channel_hint = _guess_search_channel(
                    f"{current_todo.get('content', '')} {current_todo.get('deliverable', '')}"
                )
                override_query = sample_query
                if channel_hint == "paper":
                    override_query = f"paper: {override_query}"
                elif channel_hint == "web":
                    override_query = f"web: {override_query}"
                updates["search_query_override"] = override_query
                auto_invoke = True
            elif recommended_agent == "rag":
                updates["rag_question"] = sample_query
                has_collection = bool(getattr(state, "rag_collection_name", None))
                has_index = bool(getattr(state, "rag_index_paths", None))
                prefer_mode = (getattr(state, "rag_index_mode_pref", None) or "").lower()
                rag_auto = True
                disable_note = ""

                if prefer_mode == "disabled" and not has_collection:
                    rag_auto = False
                    disable_note = "当前索引模式已禁用自动索引，请指定现有 collection_name 或在设置中启用索引后再执行。"
                    updates["rag_index_paths"] = None
                elif not (has_collection or has_index):
                    if getattr(state, "saved_files", None):
                        updates["rag_index_paths"] = "search-agent-file/"
                    else:
                        rag_auto = False

                if disable_note:
                    message += f" {disable_note}"

                auto_invoke = rag_auto
            elif recommended_agent == "memory":
                observation = _sanitize_hint_text(
                    current_todo.get("deliverable") or current_todo.get("content"),
                    state.rag_answer or "",
                )
                if observation:
                    updates["memory_observation"] = observation
                    auto_invoke = True

            return RouterSuggestion(
                hint_id=hint_id,
                message=message,
                agent=agent_map.get(recommended_agent),
                updates=updates,
                auto_invoke=(auto_invoke and bool(updates) and workflow_mode == "autonomous"),
            )

        if recommended_agent == "planner":
            hint_id = f"hint_task_{todo_id}_planner"
            if last_hint == hint_id:
                return None
            message = (
                f"🗂️ 任务 {todo_id} 属于规划工作。可输入 `planner {description}` "
                f"调整或细化研究计划。"
            )
            return RouterSuggestion(hint_id=hint_id, message=message, agent="planner_agent")

        if recommended_agent == "human":
            hint_id = f"hint_task_{todo_id}_human"
            if last_hint == hint_id:
                return None
            message = (
                f"📝 任务 {todo_id} 需要人工处理：{description}。完成后可使用 "
                f"`complete_task('{todo_id}', output=...)` 记录结果。"
            )
            return RouterSuggestion(hint_id=hint_id, message=message)

    # No active task → suggest next pending task
    pending = _find_first_todo_with_status(todos, "pending")
    if pending:
        hint_id = f"hint_pending_{pending.get('id')}"
        if last_hint == hint_id:
            return None
        message = (
            f"➡️ 下一步可执行任务 {pending.get('id')}: {pending.get('content', '')}。"
            f" 输入 `start_task_execution('{pending.get('id')}')` 开始执行。"
        )

        recommended_agent = (pending.get("recommended_agent") or "").lower()
        if recommended_agent in {"search", "rag", "memory"}:
            agent_map = {
                "search": "search_agent",
                "rag": "rag_agent",
                "memory": "memory_agent",
            }
            sample_query = _sanitize_hint_text(
                pending.get("content") or pending.get("deliverable"),
                state.objective or "研究任务",
            )
            updates: Dict[str, Any] = {}
            auto_invoke = False

            if recommended_agent == "search":
                channel_hint = _guess_search_channel(
                    f"{pending.get('content', '')} {pending.get('deliverable', '')}"
                )
                override_query = sample_query
                if channel_hint == "paper":
                    override_query = f"paper: {override_query}"
                elif channel_hint == "web":
                    override_query = f"web: {override_query}"
                updates["search_query_override"] = override_query
                auto_invoke = True
            elif recommended_agent == "rag":
                updates["rag_question"] = sample_query
                has_collection = bool(getattr(state, "rag_collection_name", None))
                has_index = bool(getattr(state, "rag_index_paths", None))
                rag_auto = True
                if not (has_collection or has_index):
                    if getattr(state, "saved_files", None):
                        updates["rag_index_paths"] = "search-agent-file/"
                    else:
                        rag_auto = False
                auto_invoke = rag_auto
            elif recommended_agent == "memory":
                observation = _sanitize_hint_text(
                    pending.get("deliverable") or pending.get("content"),
                    state.rag_answer or "",
                )
                if observation:
                    updates["memory_observation"] = observation
                    auto_invoke = True

            return RouterSuggestion(
                hint_id=hint_id,
                message=message,
                agent=agent_map.get(recommended_agent),
                updates=updates,
                auto_invoke=(auto_invoke and bool(updates) and workflow_mode == "autonomous"),
            )

        # 不再路由到 task_agent，直接给出提示由 human_router 处理
        return RouterSuggestion(hint_id=hint_id, message=message, agent=None)

    return None

def route_to_agent(
    user_text: str,
    state: ResearchState,
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Route user input to appropriate agent based on keywords.

    Uses improved pattern matching with exclusions to reduce false positives.

    Args:
        user_text: User input text
        state: Current research state

    Returns:
        Tuple of (agent_name, state_updates) if route found, None otherwise
    """
    user_lower = user_text.lower().strip()

    # (Task commands已在 human_router 的 dispatch_task_command 里处理，这里不再匹配)

    # Priority-ordered agent patterns with exclusions（移除 task_agent）
    # 方案 C：优化顺序和匹配规则，确保 search 优先级高于 planner
    agent_patterns = [
        # Search agent - 提高优先级，支持直接搜索（不触发规划）
        (
            "search_agent",
            [
                r"^search\s+\S+",  # Explicit search with arguments
                r"(搜索|检索|查找)\s+(?!任务|计划|工具|列表)",  # Exclude meta-commands
            ]
        ),
        # RAG agent - match specific analysis keywords
        (
            "rag_agent",
            [
                r"^rag\s+",  # Explicit rag command
                r"(分析|总结|综述)\s+(?!任务|计划|工具)",  # Exclude meta-commands
            ]
        ),
        # Memory agent
        (
            "memory_agent",
            [
                r"^memory\s+",
                r"(记忆|保存|存储)\s+(?!任务|计划|工具)",
            ]
        ),
        # Planner agent - 降低优先级，确保不误匹配 search
        (
            "planner_agent",
            [
                r"^planner\s+",
                r"^(计划|规划)\s+",
            ]
        ),
    ]

    for agent_name, patterns in agent_patterns:
        for pattern in patterns:
            if re.search(pattern, user_lower):
                # Extract agent-specific parameters
                state_updates = _extract_agent_parameters(
                    agent_name, user_text, user_lower, state
                )

                return agent_name, state_updates

    return None


def _extract_agent_parameters(
    agent_name: str,
    user_text: str,
    user_lower: str,
    state: ResearchState,
) -> Dict[str, Any]:
    """Extract agent-specific parameters from user input.

    Args:
        agent_name: Target agent name
        user_text: Original user text
        user_lower: Lowercased user text
        state: Current research state

    Returns:
        Dictionary of state updates for the agent
    """
    updates: Dict[str, Any] = {}

    if agent_name == "planner_agent":
        # Extract research objective
        raw_input = user_text.strip()
        cleaned_input = raw_input
        prefixes = ["planner", "计划", "规划"]

        for prefix in prefixes:
            if cleaned_input.lower().startswith(prefix.lower()):
                cleaned_input = cleaned_input[len(prefix):].lstrip(" ：:").strip()
                break

        if not cleaned_input:
            cleaned_input = raw_input

        if not state.objective or cleaned_input != state.objective:
            updates["objective"] = cleaned_input

    elif agent_name == "search_agent":
        # Extract search query
        raw_query = user_text.strip()
        cleaned_query = raw_query

        if user_lower.startswith("search"):
            cleaned_query = raw_query[len("search"):].lstrip(" ：:").strip() or raw_query
        else:
            for prefix in ["搜索", "检索"]:
                if raw_query.startswith(prefix):
                    cleaned_query = raw_query[len(prefix):].lstrip(" ：:").strip() or raw_query
                    break

        if not state.objective:
            updates["objective"] = cleaned_query

        updates["search_query_override"] = cleaned_query

    elif agent_name == "rag_agent":
        # Check for indexing vs query mode
        if "index" in user_lower:
            # Extract path for indexing
            path_pattern = r'([~/][\w\/\-\.]+|search-agent-file[\w\/\-\.]*)'
            path_match = re.search(path_pattern, user_text)

            if path_match:
                extracted_path = path_match.group(1)
                if extracted_path.startswith("search-agent-file"):
                    extracted_path = os.getenv("SEARCH_AGENT_OUTPUT_DIR", "search-agent-file")
                updates["rag_index_paths"] = extracted_path
                updates["rag_question"] = ""  # Index mode
            else:
                # Default to search-agent-file
                updates["rag_index_paths"] = os.getenv("SEARCH_AGENT_OUTPUT_DIR", "search-agent-file")
                updates["rag_question"] = ""
        else:
            # Query mode
            stripped_input = user_text.strip()
            if stripped_input:
                updates["rag_question"] = stripped_input

    elif agent_name == "memory_agent":
        # Extract memory observation
        raw_input = user_text.strip()
        cleaned_input = raw_input
        prefixes = ["memory", "记忆", "保存", "存储"]

        for prefix in prefixes:
            lowered = prefix.lower()
            if cleaned_input.lower().startswith(lowered):
                cleaned_input = cleaned_input[len(prefix):].lstrip(" ：:").strip()
                break

        if not cleaned_input:
            cleaned_input = raw_input

        updates["memory_observation"] = cleaned_input

    return updates


# ==================== General Conversation ====================

async def handle_general_conversation(
    _user_text: str,
    state: ResearchState,
    runtime: Runtime[Context],
) -> AIMessage:
    """Handle general conversation using LLM.

    Args:
        _user_text: User input text (unused, included in conversation history)
        state: Current research state
        runtime: Runtime context

    Returns:
        AI response message
    """
    ctx = runtime.context if (runtime and getattr(runtime, "context", None)) else Context()
    model = load_chat_model(ctx.model)

    # Build todo preview
    all_todos = list(state.todos)
    todo_preview = "无"
    if all_todos:
        preview_segments = []
        for todo in all_todos[:3]:
            mark = "x" if todo.get("status") == "completed" else " "
            agent_hint = todo.get("recommended_agent")
            agent_prefix = f"{agent_hint} " if agent_hint else ""
            preview_segments.append(f"[{mark}] {agent_prefix}{todo.get('content', '')}")
        if len(all_todos) > 3:
            preview_segments.append(f"... 共 {len(all_todos)} 项")
        todo_preview = " | ".join(preview_segments)

    objective_text = (
        state.objective
        or "待设定（建议用户先调用 planner 制定研究目标）"
    )
    plan_text = (
        state.plan_summary
        or "待制定（建议调用 planner 生成系统化研究方案）"
    )
    rag_snippet = (
        (state.rag_answer or "")[:150]
        if state.rag_answer
        else "无（建议先 search 检索文献，再 rag 分析）"
    )
    memory_snippet = (
        (state.memory_updated_content or "")[:100]
        if state.memory_updated_content
        else "无（可用 memory 存储筛选标准等关键发现）"
    )
    workflow_mode = getattr(state, "workflow_mode", getattr(ctx, "execution_mode", "autonomous"))
    raw_index_mode = getattr(ctx, "rag_index_mode", "ocr_index")

    system_prompt = build_router_system_prompt(
        objective=objective_text,
        plan_summary=plan_text,
        todo_preview=todo_preview,
        rag_snippet=rag_snippet,
        memory_snippet=memory_snippet,
        workflow_mode=workflow_mode,
        rag_index_mode=str(raw_index_mode),
    )

    # Build chat messages with conversation history
    conversation_history = []
    for msg in state.messages:
        if hasattr(msg, 'type') and msg.type in ('human', 'ai'):
            conversation_history.append(msg)

    chat_messages = [SystemMessage(content=system_prompt)] + conversation_history

    response = await model.ainvoke(chat_messages)
    return AIMessage(content=response.content)
