"""State structures for research_agent graphs (Planner/Search/RAG/Memory).

We keep this minimal and focused on RAG + Memory since Planner/Search will
reuse deep-agents-from-scratch tools/flows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from langgraph.managed import IsLastStep
from typing_extensions import Annotated


class Todo(TypedDict, total=False):
    """Enhanced TODO item for planning and execution workflows."""

    id: str  # 任务ID，如 "1", "2", "3"
    content: str
    status: Literal["pending", "in_progress", "completed"]
    recommended_agent: str
    rationale: str  # 任务理由
    deliverable: str  # 预期产出
    started_at: Optional[str]  # 开始时间
    completed_at: Optional[str]  # 完成时间
    output: Optional[str]  # 任务产出内容


class ExecutionRecord(TypedDict, total=False):
    """AgentFlow-style execution trace record for one micro step.

    We intentionally keep the schema simple and ASCII-only so it can be
    serialized in test fixtures or displayed directly in the chat log.

    Fields:
        turn: 1-based index of the turn within the current execution session
        phase: one of 'plan' | 'execute' | 'verify'
        sub_goal: short description of the current sub-goal
        selected_agent: which sub-agent executed (e.g. 'search', 'rag', 'memory')
        tool_context: important parameters/context for the tool
        command_preview: human-readable preview of the command to be executed
        result_summary: compact summary of the execution result
        verification_status: 'pass' | 'fail' | 'revise' | 'info'
        verification_notes: brief reasoning or next-step suggestions
        timestamp: ISO8601 timestamp
    """

    turn: int
    phase: Literal["plan", "execute", "verify"]
    sub_goal: Optional[str]
    selected_agent: Optional[str]
    tool_context: Optional[str]
    command_preview: Optional[str]
    result_summary: Optional[str]
    verification_status: Optional[Literal["pass", "fail", "revise", "info"]]
    verification_notes: Optional[str]
    timestamp: Optional[str]


@dataclass
class BaseState:
    """Common base state with messages for HITL-friendly logging.

    We mirror react_agent.state to keep UI behavior consistent.
    """

    messages: Annotated[Sequence[AnyMessage], add_messages] = field(
        default_factory=list
    )
    is_last_step: IsLastStep = field(default=False)
    todos: List[Todo] = field(default_factory=list)
    files: Dict[str, str] = field(default_factory=dict)


@dataclass
class RAGInput:
    """Input schema for the RAGAgent.

    - question: primary query to answer
    - collection_name: existing RAG collection to query (required unless index_paths provided)
    - index_paths: optional, comma-separated paths to index (files/dirs). If provided
      and collection_name is not set, an index step will create a deterministic collection.
    - use_grading: enable doc relevance grading
    - allow_hitl: if True, add interrupt gates at key steps
    """

    question: str
    collection_name: Optional[str] = None
    index_paths: Optional[str] = None
    use_grading: bool = True
    allow_hitl: bool = True
    index_mode: Optional[Literal["ocr", "index", "ocr_index", "disabled"]] = None


@dataclass
class RAGState(BaseState):
    """Working state for the RAGAgent flow."""

    # Inputs / routing
    question: str = ""
    working_query: str = ""
    collection_name: Optional[str] = None
    index_paths: Optional[str] = None
    use_grading: bool = True
    allow_hitl: bool = True
    index_mode: Literal["ocr", "index", "ocr_index", "disabled"] = "ocr_index"
    pending_pdf_paths: List[str] = field(default_factory=list)
    pending_text_paths: List[str] = field(default_factory=list)

    # Retrieval/answer
    retrieved_ok: bool = False
    retrieved_sources: List[str] = field(default_factory=list)
    retrieved_docs: List[Dict[str, Any]] = field(default_factory=list)
    answer_draft: Optional[str] = None

    # QC / iteration
    hallucination_flag: Optional[bool] = None
    hallucination_reason: Optional[str] = None
    revised_query: Optional[str] = None
    loop_count: int = 0
    max_loops: int = 3
    abort_reason: Optional[str] = None
    index_performed: bool = False

    # Timestamps / audit
    started_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    
    # AgentFlow 验证信号
    verification_signal: Optional[Dict[str, Any]] = None


@dataclass
class SearchInput:
    """Input schema for SearchAgent."""

    topic: str
    queries: Optional[Sequence[str]] = None
    max_web_results: int = 3
    max_paper_results: int = 5
    use_web_search: bool = True
    use_paper_search: bool = True
    save_raw: bool = True


@dataclass
class SearchState(BaseState):
    """State for SearchAgent web/paper retrieval."""

    topic: str = ""
    queries: List[str] = field(default_factory=list)
    max_web_results: int = 3
    max_paper_results: int = 5
    use_web_search: bool = True
    use_paper_search: bool = True
    save_raw: bool = True

    current_query_index: int = 0
    search_results: List[Dict[str, Any]] = field(default_factory=list)
    saved_files: List[str] = field(default_factory=list)
    summaries: List[str] = field(default_factory=list)
    
    # AgentFlow 验证信号
    verification_signal: Optional[Dict[str, Any]] = None


@dataclass
class MemoryInput:
    """Input schema for MemoryAgent.

    namespace: list/tuple of segments to scope long-term memory (e.g. ["research_agent","mof"])
    key: identifier inside namespace (e.g. "screening_preferences")
    new_observation: optional new content to merge into memory
    query: optional semantic/literal query for retrieving similar memories
    default: fallback memory content when nothing stored yet
    metadata: arbitrary structured data stored alongside the memory
    
    # 新增：Planner 显式决策参数（方案B：渐进式重构）
    explicit_namespace: 如果提供，跳过自动推断，直接使用该命名空间
    explicit_key: 如果提供，跳过自动推断，直接使用该 key
    explicit_strategy: 如果提供，跳过自动决策，直接使用该合并策略 (replace/merge/append)
    """

    namespace: Sequence[str]
    key: str
    new_observation: Optional[str] = None
    query: Optional[str] = None
    default: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    search_limit: int = 5
    require_confirmation: bool = False
    # 新增：Planner 显式决策参数（方案B：渐进式重构）
    explicit_namespace: Optional[Sequence[str]] = None
    explicit_key: Optional[str] = None
    explicit_strategy: Optional[Literal["replace", "merge", "append"]] = None


@dataclass
class MemoryState(BaseState):
    """Working state for MemoryAgent commit flow."""

    namespace: Tuple[str, ...] = field(default_factory=tuple)
    key: str = ""
    new_observation: Optional[str] = None
    query: Optional[str] = None
    default: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    search_limit: int = 5
    require_confirmation: bool = False
    # 新增：Planner 显式决策参数（方案B：渐进式重构）
    explicit_namespace: Optional[Tuple[str, ...]] = None
    explicit_key: Optional[str] = None
    explicit_strategy: Optional[Literal["replace", "merge", "append"]] = None

    existing_content: str = ""
    loaded_value: Dict[str, Any] = field(default_factory=dict)
    loaded_updated_at: Optional[str] = None
    search_results: List[Dict[str, Any]] = field(default_factory=list)
    search_context: str = ""
    query_all_namespaces: bool = False  # 是否跨所有 namespace 检索
    merge_decision: Optional[str] = None  # return_existing / merge_update / create_new
    updated_content: Optional[str] = None
    chain_of_thought: Optional[str] = None
    version_history: List[Dict[str, Any]] = field(default_factory=list)
    conflict_detected: Optional[bool] = None
    conflict_resolution: Optional[str] = None
    merge_strategy: Optional[str] = None
    confidence: Optional[float] = None
    
    # AgentFlow 验证信号
    verification_signal: Optional[Dict[str, Any]] = None


class ResearchInput(TypedDict, total=False):
    """Input schema for the overall research graph."""

    messages: Annotated[Sequence[AnyMessage], add_messages]
    objective: str
    context: Optional[str]
    rag_collection_name: Optional[str]
    rag_index_paths: Optional[str]
    rag_use_grading: bool
    memory_namespace: Sequence[str]
    memory_key: Optional[str]
    memory_observation: Optional[str]
    memory_query: Optional[str]
    memory_require_confirmation: bool


@dataclass
class ResearchState(BaseState):
    """Top-level state shared across Planner/Search/RAG/Memory agents."""

    objective: str = ""
    context: Optional[str] = None

    # Planner outputs
    plan_steps: List[Dict[str, Any]] = field(default_factory=list)
    plan_summary: Optional[str] = None
    key_questions: List[str] = field(default_factory=list)
    tool_settings: Dict[str, bool] = field(default_factory=dict)
    tool_settings_initialized: bool = False
    use_web_search: bool = True
    use_paper_search: bool = True
    max_search_queries: Optional[int] = None
    max_web_results: Optional[int] = None
    max_paper_results: Optional[int] = None

    # Task execution management
    execution_mode: Literal["free", "planning", "executing"] = "free"
    current_task_id: Optional[str] = None  # 当前执行的任务ID
    plan_created_at: Optional[str] = None  # 计划创建时间
    plan_status: Literal["active", "paused", "completed"] = "active"  # 计划状态
    workflow_mode: Literal["autonomous", "human_in_loop"] = "autonomous"

    # Search outputs
    search_queries: List[str] = field(default_factory=list)
    search_results: List[Dict[str, Any]] = field(default_factory=list)
    saved_files: List[str] = field(default_factory=list)
    search_query_override: Optional[str] = None

    # RAG inputs/outputs
    rag_collection_name: Optional[str] = None
    rag_index_paths: Optional[str] = None
    rag_use_grading: bool = True
    rag_question: Optional[str] = None
    rag_answer: Optional[str] = None
    rag_sources: List[str] = field(default_factory=list)
    rag_hallucination_flag: Optional[bool] = None
    rag_hallucination_reason: Optional[str] = None
    rag_index_mode_pref: Optional[str] = None
    rag_abort_reason: Optional[str] = None

    # Memory parameters / outputs
    memory_namespace: Tuple[str, ...] = field(default_factory=tuple)
    memory_key: str = ""
    memory_observation: Optional[str] = None
    memory_query: Optional[str] = None
    memory_require_confirmation: bool = False
    memory_updated_content: Optional[str] = None
    memory_confidence: Optional[float] = None

    last_decision: Optional[str] = None
    last_processed_user_text: Optional[str] = None
    processed_human_messages: int = 0
    last_router_hint: Optional[str] = None

    # AgentFlow-style instrumentation
    execution_trace: List[ExecutionRecord] = field(default_factory=list)
    turn_index: int = 0
    
    # AgentFlow 验证层
    last_verification_signal: Optional[Dict[str, Any]] = None
    verification_history: List[Dict[str, Any]] = field(default_factory=list)
