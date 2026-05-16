"""Enhanced task management tools for research agent.

Extends the basic todo_tools pattern with:
- Task execution workflow (start → execute → complete)
- Agent routing and coordination
- Task output tracking
- Execution plan management
"""

from __future__ import annotations

from datetime import datetime
import re
from typing import Annotated, Any, Dict

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

# ==================== Task Query Tools ====================

@tool(parse_docstring=True)
def list_all_tasks(
    state: Annotated[Any, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> str:
    """列出当前执行计划的所有任务及其状态。

    Args:
        state: 注入的研究状态
        tool_call_id: 工具调用标识符

    Returns:
        格式化的任务列表字符串
    """
    todos = getattr(state, "todos", []) or []
    if not todos:
        return "⚠️ 当前没有任务。"

    emoji_map = {"pending": "⏳", "in_progress": "🔄", "completed": "✅"}

    lines = [
        f"📋 研究目标: {getattr(state, 'objective', '') or '未设定'}",
        f"📝 计划概要: {getattr(state, 'plan_summary', '') or '无'}",
        "",
        "🗂️ 任务列表:",
    ]

    for task in todos:
        status = task.get("status", "pending")
        emoji = emoji_map.get(status, "❓")
        task_id = task.get("id", "?")
        content = task.get("content", "")
        agent = task.get("recommended_agent", "unknown")
        deliverable = task.get("deliverable", "")

        lines.append(f"{emoji} [{task_id}] {content}")
        lines.append(f"   代理: {agent} | 产出: {deliverable}")

    return "\n".join(lines)


@tool(parse_docstring=True)
def get_current_task(
    state: Annotated[Any, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> str:
    """获取当前正在执行或下一个待执行的任务。

    优先返回状态为 in_progress 的任务，如果没有则返回第一个 pending 任务。

    Args:
        state: 注入的研究状态
        tool_call_id: 工具调用标识符

    Returns:
        当前任务的详细信息或提示消息
    """
    todos = getattr(state, "todos", []) or []

    # 查找 in_progress 任务
    for task in todos:
        if task.get("status") == "in_progress":
            return _format_task_details(task, "当前正在执行")

    # 查找第一个 pending 任务
    for task in todos:
        if task.get("status") == "pending":
            return _format_task_details(task, "下一个待执行任务")

    return "✅ 所有任务已完成！"


@tool(parse_docstring=True)
def get_task_by_id(
    task_id: str,
    state: Annotated[Any, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> str:
    """根据任务ID查询任务详情。

    Args:
        task_id: 任务ID（如 "1", "2", "3"）
        state: 注入的研究状态
        tool_call_id: 工具调用标识符

    Returns:
        任务详细信息或错误消息
    """
    todos = getattr(state, "todos", []) or []
    task = next((t for t in todos if t.get("id") == task_id), None)

    if not task:
        return f"❌ 任务 {task_id} 不存在"

    return _format_task_details(task, "任务详情")


def _format_task_details(task: dict, title: str) -> str:
    """格式化任务详情（内部辅助函数）"""
    status_emoji = {"pending": "⏳", "in_progress": "🔄", "completed": "✅"}
    emoji = status_emoji.get(task.get("status", "pending"), "❓")

    lines = [
        f"📋 {title}:",
        "",
        f"{emoji} 任务 [{task.get('id')}]: {task.get('content')}",
        f"📝 理由: {task.get('rationale', '未说明')}",
        f"🎯 预期产出: {task.get('deliverable', '未说明')}",
        f"🤖 推荐代理: {task.get('recommended_agent', 'unknown')}",
        f"📊 状态: {task.get('status', 'pending')}"
    ]

    if task.get("started_at"):
        lines.append(f"⏰ 开始时间: {task.get('started_at')}")

    if task.get("completed_at"):
        lines.append(f"✅ 完成时间: {task.get('completed_at')}")

    if task.get("output"):
        lines.append(f"\n📦 任务产出:\n{task.get('output')}")

    return "\n".join(lines)


# ==================== Task Execution Tools ====================

@tool(parse_docstring=True)
def start_task_execution(
    task_id: str,
    state: Annotated[Any, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """标记任务开始执行。

    这个工具会：
    1. 验证任务存在且状态为 pending
    2. 更新任务状态为 in_progress
    3. 记录开始时间
    4. 返回执行提示（由 human_router 负责路由）

    Args:
        task_id: 要执行的任务ID
        state: 注入的研究状态
        tool_call_id: 工具调用标识符

    Returns:
        Command 对象，包含状态更新和提示消息
    """
    plan_status = getattr(state, "plan_status", "active")
    if plan_status != "active":
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="❌ 没有活跃计划，无法执行任务",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    todos = getattr(state, "todos", [])
    if not todos:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="❌ 没有任务列表",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    task_idx = next((i for i, t in enumerate(todos) if t.get("id") == task_id), None)

    if task_idx is None:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"❌ 任务 {task_id} 不存在",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    task = todos[task_idx]

    if task.get("status") == "completed":
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"⚠️ 任务 {task_id} 已完成，无需重复执行",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    # 更新任务状态
    updated_task = dict(task)
    updated_task["status"] = "in_progress"
    updated_task["started_at"] = datetime.now().isoformat()

    updated_todos = list(todos)
    updated_todos[task_idx] = updated_task

    # Normalize recommended_agent to base token (e.g., "search（web+paper）" -> "search")
    raw_agent = (task.get("recommended_agent") or "human").lower()
    agent_name = (
        "search" if "search" in raw_agent else
        "rag" if "rag" in raw_agent else
        "memory" if "memory" in raw_agent else
        "planner" if "planner" in raw_agent else
        "human"
    )

    # 生成执行提示
    agent_hints = {
        "search": "使用 'search <查询内容>' 来执行检索",
        "rag": "使用 'rag <问题>' 来进行知识问答",
        "memory": "使用 'memory <记忆内容>' 来记录信息",
        "planner": "使用 'planner <新目标>' 来进行规划",
        "human": "此任务需要人工完成，请提供任务产出"
    }

    hint = agent_hints.get(agent_name, f"请使用 {agent_name} 相关命令执行任务")

    message_content = f"""✅ 任务 {task_id} 已标记为执行中

📋 任务信息:
- 内容: {task.get('content')}
- 推荐代理: {agent_name}
- 预期产出: {task.get('deliverable')}

💡 下一步: {hint}"""

    # 根据推荐代理决定是否自动路由到对应 agent
    workflow_mode = getattr(state, "workflow_mode", "autonomous")

    agent_to_node = {
        "search": "search_agent",
        "rag": "rag_agent",
        "memory": "memory_agent",
    }
    goto_target = agent_to_node.get(agent_name)

    # 从任务文案中提取一个简洁的查询/问题，便于自动填充子 agent 的输入
    def _extract_title(text: str) -> str:
        if not isinstance(text, str):
            return str(text)
        s = re.sub(r"^\s*\d+\.?\s*", "", text)  # 去除前缀序号
        s = s.split("—")[0].strip()  # 去除“— 产出:”之后的说明
        return s or text

    derived_updates = {}
    title = _extract_title(task.get("content", ""))
    objective = getattr(state, "objective", "")
    if agent_name == "search":
        # 为 search_agent 提供立即可用的查询
        derived_updates["search_query_override"] = f"{title}" if title else objective
    elif agent_name == "rag":
        derived_updates["rag_question"] = f"{title}" if title else objective
        # 如果没有现成 collection/index，先回退到检索，避免 RAG 立即报错
        has_collection = bool(getattr(state, "rag_collection_name", None))
        has_index = bool(getattr(state, "rag_index_paths", None))
        if not (has_collection or has_index):
            goto_target = "search_agent"
            derived_updates["search_query_override"] = derived_updates.pop("rag_question")
            message_content += "\n⚠️ 未检测到 RAG 的 collection/index，已先跳转到 search_agent 进行资料检索。"
    elif agent_name == "memory":
        derived_updates["memory_observation"] = task.get("deliverable") or title

    if workflow_mode != "autonomous":
        goto_target = None

    return Command(
        goto=goto_target,
        update={
            "todos": updated_todos,
            "current_task_id": task_id,
            "execution_mode": "executing",
            **derived_updates,
            "workflow_mode": workflow_mode,
            "messages": [
                ToolMessage(
                    content=message_content,
                    tool_call_id=tool_call_id,
                )
            ],
        }
    )


@tool(parse_docstring=True)
def complete_task(
    task_id: str,
    output: str,
    state: Annotated[Any, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """标记任务完成并记录产出。

    这个工具会：
    1. 验证任务存在且状态为 in_progress 或 pending
    2. 更新任务状态为 completed
    3. 记录完成时间和任务产出
    4. 生成完成报告
    5. 提示下一个任务（如果有）

    Args:
        task_id: 已完成的任务ID
        output: 任务产出内容
        state: 注入的研究状态
        tool_call_id: 工具调用标识符

    Returns:
        Command 对象，包含状态更新和完成报告
    """
    todos = getattr(state, "todos", []) or []
    if not todos:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="❌ 没有任务列表",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    task_idx = next((i for i, t in enumerate(todos) if t.get("id") == task_id), None)

    if task_idx is None:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"❌ 任务 {task_id} 不存在",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    task = todos[task_idx]
    if task.get("status") != "in_progress":
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"⚠️ 任务 {task_id} 尚未处于执行中状态，请先调用 start_task_execution。",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    completed_at = datetime.now().isoformat()

    # 更新任务状态
    updated_task = dict(task)
    updated_task["status"] = "completed"
    updated_task["completed_at"] = completed_at
    updated_task["output"] = output

    updated_todos = list(todos)
    updated_todos[task_idx] = updated_task

    # 生成完成报告
    report_lines = [
        "✅ 任务完成报告:",
        "",
        "📋 任务信息:",
        f"- 任务编号: {task_id}",
        f"- 任务内容: {task.get('content')}",
        f"- 完成时间: {completed_at}",
        "",
        "🎯 交付产出:",
        output,
        "",
        "📝 说明:",
        f"- 推荐代理: {task.get('recommended_agent')}",
        f"- 预期产出: {task.get('deliverable')}",
    ]

    # 查找下一个任务
    next_task = None
    for todo in updated_todos:
        if todo.get("status") == "pending":
            next_task = todo
            break

    if next_task:
        report_lines.extend([
            "",
            f"📌 下一个任务: [{next_task.get('id')}] {next_task.get('content')}",
            f"推荐使用 start_task_execution('{next_task.get('id')}') 继续执行"
        ])
    else:
        report_lines.extend([
            "",
            "🎉 所有任务已完成！"
        ])

    report = "\n".join(report_lines)

    execution_mode = "executing" if next_task else "free"
    plan_status = "active" if next_task else "completed"

    # 若有下一任务且开启自动委派，则直接路由并预填子 agent 输入
    goto_target = None if not next_task else None
    workflow_mode = getattr(state, "workflow_mode", "autonomous")

    derived_updates: Dict[str, Any] = {}
    if next_task and workflow_mode == "autonomous":
        agent_to_node = {"search": "search_agent", "rag": "rag_agent", "memory": "memory_agent"}
        raw_agent = (next_task.get("recommended_agent") or "human").lower()
        agent_name = (
            "search" if "search" in raw_agent else
            "rag" if "rag" in raw_agent else
            "memory" if "memory" in raw_agent else
            "planner" if "planner" in raw_agent else
            "human"
        )
        goto_target = agent_to_node.get(agent_name)

        def _extract_title(text: str) -> str:
            if not isinstance(text, str):
                return str(text)
            s = re.sub(r"^\s*\d+\.?\s*", "", text)
            s = s.split("—")[0].strip()
            return s or text

        title = _extract_title(next_task.get("content", ""))
        objective = getattr(state, "objective", "")
        if agent_name == "search":
            derived_updates["search_query_override"] = title or objective
        elif agent_name == "rag":
            derived_updates["rag_question"] = title or objective
            # 若无 RAG 资源，先回退到检索
            has_collection = bool(getattr(state, "rag_collection_name", None))
            has_index = bool(getattr(state, "rag_index_paths", None))
            if not (has_collection or has_index):
                goto_target = "search_agent"
                derived_updates["search_query_override"] = derived_updates.pop("rag_question")
        elif agent_name == "memory":
            derived_updates["memory_observation"] = next_task.get("deliverable") or title

    if workflow_mode == "autonomous":
        goto_destination = goto_target if next_task else "planner_agent"
    else:
        goto_destination = None

    return Command(
        goto=goto_destination,
        update={
            "todos": updated_todos,
            "current_task_id": next_task.get("id") if next_task else None,
            "execution_mode": execution_mode,
            "plan_status": plan_status,
            **derived_updates,
            "workflow_mode": workflow_mode,
            "messages": [
                ToolMessage(
                    content=report,
                    tool_call_id=tool_call_id,
                )
            ],
        }
    )


# ==================== User Intent Recognition ====================

@tool(parse_docstring=True)
def parse_task_intent(
    user_input: str,
    state: Annotated[Any, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> str:
    """解析用户的任务执行意图。

    识别用户是否想要：
    - 执行特定任务（如"执行任务1"、"第2个任务"）
    - 继续下一个任务（如"下一步"、"继续"）
    - 从头开始（如"第一个任务"、"从头开始"）
    - 查看任务列表（如"任务列表"、"所有任务"）

    Args:
        user_input: 用户输入文本
        state: 注入的研究状态
        tool_call_id: 工具调用标识符

    Returns:
        JSON格式的意图识别结果
    """
    import json
    import re

    user_lower = user_input.lower().strip()
    todos = getattr(state, "todos", []) or []

    # 执行特定任务
    task_patterns = [
        r"第?\s*(\d+)\s*个?任务",
        r"任务\s*[#]?(\d+)",
        r"task\s*[#]?(\d+)",
        r"执行\s*任务?\s*(\d+)",
    ]
    for pattern in task_patterns:
        match = re.search(pattern, user_lower)
        if match:
            task_id = match.group(1)
            return json.dumps({
                "intent": "execute_specific_task",
                "task_id": task_id,
                "confidence": 0.9,
                "suggestion": f"使用 start_task_execution('{task_id}') 执行任务"
            }, ensure_ascii=False)

    # 继续/下一步
    if any(kw in user_lower for kw in ["下一步", "继续", "下一个", "next", "continue"]):
        next_task = next((t for t in todos if t.get("status") == "pending"), None)
        if next_task:
            return json.dumps({
                "intent": "continue_next_task",
                "task_id": next_task.get("id"),
                "confidence": 0.9,
                "suggestion": f"使用 start_task_execution('{next_task.get('id')}') 继续执行"
            }, ensure_ascii=False)
        return json.dumps({
            "intent": "continue_next_task",
            "confidence": 0.9,
            "error": "没有可继续的任务"
        }, ensure_ascii=False)

    # 从第一个任务开始
    if any(kw in user_lower for kw in ["第一个任务", "从头开始", "开始执行", "从规划"]):
        if todos:
            first_task = todos[0]
            return json.dumps({
                "intent": "start_from_first",
                "task_id": first_task.get("id"),
                "confidence": 0.85,
                "suggestion": f"使用 start_task_execution('{first_task.get('id')}') 开始执行"
            }, ensure_ascii=False)

    # 查看任务列表
    if any(kw in user_lower for kw in ["任务列表", "所有任务", "查看计划", "task list", "show tasks"]):
        return json.dumps({
            "intent": "list_tasks",
            "confidence": 0.9,
            "suggestion": "使用 list_all_tasks() 查看所有任务"
        }, ensure_ascii=False)

    # 未识别
    return json.dumps({
        "intent": "unknown",
        "confidence": 0.0,
        "message": "未能识别任务相关意图"
    }, ensure_ascii=False)


# Export all tools for registration
TASK_MANAGEMENT_TOOLS = [
    list_all_tasks,
    get_current_task,
    get_task_by_id,
    start_task_execution,
    complete_task,
    parse_task_intent,
]
