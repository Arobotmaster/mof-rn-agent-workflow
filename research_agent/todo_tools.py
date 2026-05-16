"""TODO management tools scoped to research_agent state."""

from __future__ import annotations

from typing import Annotated, List

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from .state import BaseState, Todo


@tool(parse_docstring=True)
def write_todos(
    todos: List[Todo],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Create or update the agent's TODO list.

    Args:
        todos: Updated list of TODO entries with content and status fields.
        tool_call_id: Tool call identifier injected by LangChain.

    Returns:
        Command that stores the todos on state and emits a ToolMessage summary.
    """
    summary = "\n".join(
        f"{idx+1}. ({item['status']}) {item['content']}" for idx, item in enumerate(todos)
    ) or "(empty)"

    return Command(
        update={
            "todos": todos,
            "messages": [
                ToolMessage(
                    content=f"Updated TODO list:\n{summary}",
                    tool_call_id=tool_call_id,
                )
            ],
        }
    )


@tool(parse_docstring=True)
def read_todos(
    state: Annotated[BaseState, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> str:
    """Return a formatted view of current TODOs.

    Args:
        state: Injected agent state containing todos.
        tool_call_id: Tool call identifier for tracing.

    Returns:
        Human-readable string listing TODO entries and their statuses.
    """
    todos = state.todos or []
    if not todos:
        return "TODO list is empty."

    lines = ["Current TODO List:"]
    emoji = {"pending": "⏳", "in_progress": "🔄", "completed": "✅"}
    for idx, item in enumerate(todos, 1):
        lines.append(
            f"{idx}. {emoji.get(item['status'], '❓')} {item['content']} ({item['status']})"
        )
    return "\n".join(lines)

