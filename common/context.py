"""Define the configurable parameters for the agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

from . import prompts


# ============================================================================
# 🔴 Load .env file BEFORE defining Context class
# ============================================================================
try:
    from dotenv import load_dotenv
    # Try to find .env file in project root (up 2 levels from src/common)
    _context_file = Path(__file__)
    _project_root = _context_file.parent.parent.parent  # src/common -> src -> project_root
    _env_file = _project_root / ".env"
    if _env_file.exists():
        load_dotenv(_env_file, override=True)  # Override existing env vars
except ImportError:
    # dotenv not available, env vars will be loaded by LangGraph
    pass


# ============================================================================
# 🔴 Environment Variable Helpers - Make .env the source of truth for defaults
# ============================================================================

def _env_str(key: str, default: str) -> str:
    """Get string from environment variable or return default."""
    return os.getenv(key, default)


def _env_int(key: str, default: int) -> int:
    """Get integer from environment variable or return default."""
    val = os.getenv(key)
    if val is None:
        return default
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


def _env_bool(key: str, default: bool) -> bool:
    """Get boolean from environment variable or return default."""
    val = os.getenv(key)
    if val is None:
        return default
    return val.lower() in ("true", "1", "yes", "on")


def _env_literal(key: str, default: str, allowed: set) -> str:
    """Get literal value from environment variable or return default."""
    val = os.getenv(key, default).lower()
    return val if val in allowed else default


@dataclass(kw_only=True)
class Context:
    """The context for the agent."""

    system_prompt: str = field(
        default=prompts.SYSTEM_PROMPT,
        metadata={
            "description": "The system prompt to use for the agent's interactions. "
            "This prompt sets the context and behavior for the agent.",
        },
    )

    model: Annotated[str, {"__template_metadata__": {"kind": "llm"}}] = field(
        default="siliconflow:moonshotai/Kimi-K2-Instruct-0905",
        metadata={
            "description": "The name of the language model to use for the agent's main interactions. "
            "Should be in the form: provider:model-name.",
            "json_schema_extra": {"langgraph_nodes": ["call_model"]},
        },
    )

    max_search_results: int = field(
        default=5,
        metadata={
            "description": "The maximum number of search results to return for each search query.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    enable_deepwiki: bool = field(
        default_factory=lambda: _env_bool("ENABLE_DEEPWIKI", False),
        metadata={
            "description": "Whether to enable the DeepWiki MCP tool for accessing open source project documentation.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    enable_sequential_thinking: bool = field(
        default_factory=lambda: _env_bool("ENABLE_SEQUENTIAL_THINKING", False),
        metadata={
            "description": "Whether to enable the Sequential Thinking MCP tool (runs via npx).",
            "json_schema_extra": {"langgraph_nodes": ["tools", "human_router"]},
        },
    )

    execution_mode: Literal["autonomous", "human_in_loop"] = field(
        default_factory=lambda: _env_literal("EXECUTION_MODE", "autonomous", {"autonomous", "human_in_loop"}),
        metadata={
            "description": "Agent workflow mode: autonomous runs planner/search/RAG/memory automatically; human_in_loop waits for confirmation each step.",
        },
    )

    # 注意：此参数在 search_agent 中被解释为“最大搜索轮次（rounds）”，而非“每轮查询条数”。
    # 每轮的单次查询返回数量由 `default_search_max_web_results` / `default_search_max_paper_results` 控制。
    default_search_max_queries: int = field(
        default_factory=lambda: _env_int("DEFAULT_SEARCH_MAX_QUERIES", 3),
        metadata={
            "description": "最大搜索轮次（rounds）。每轮可在不同渠道补充检索；单轮返回条数由 Web/Paper 结果上限控制。",
            "json_schema_extra": {"langgraph_nodes": ["search_agent"]},
        },
    )

    # 新增同义配置项，便于理解；若两者同时设置，search_agent 将优先使用该字段。
    default_search_max_rounds: int = field(
        default_factory=lambda: _env_int("DEFAULT_SEARCH_MAX_ROUNDS", 3),
        metadata={
            "description": "同 default_search_max_queries，表示最大搜索轮次（rounds）",
            "json_schema_extra": {"langgraph_nodes": ["search_agent"]},
        },
    )

    default_search_max_paper_results: int = field(
        default_factory=lambda: _env_int("DEFAULT_SEARCH_MAX_PAPER_RESULTS", 8),
        metadata={
            "description": "Maximum number of papers to retain per query before summarization.",
            "json_schema_extra": {"langgraph_nodes": ["search_agent"]},
        },
    )

    default_search_max_web_results: int = field(
        default_factory=lambda: _env_int("DEFAULT_SEARCH_MAX_WEB_RESULTS", 5),
        metadata={
            "description": "Maximum number of web results to retain per query.",
            "json_schema_extra": {"langgraph_nodes": ["search_agent"]},
        },
    )

    search_summary_mode: Literal["detailed", "fast"] = field(
        default_factory=lambda: _env_literal("SEARCH_SUMMARY_MODE", "detailed", {"detailed", "fast"}),
        metadata={
            "description": "summarize_results 模式：detailed 使用 LLM 逐条总结，fast 直接输出精简要点。",
            "json_schema_extra": {"langgraph_nodes": ["search_agent"]},
        },
    )

    search_summary_top_k: int = field(
        default_factory=lambda: _env_int("SEARCH_SUMMARY_TOP_K", 6),
        metadata={
            "description": "Summaries include at most this many top-ranked search results.",
            "json_schema_extra": {"langgraph_nodes": ["search_agent"]},
        },
    )

    search_save_mode: Literal["prompt", "always", "never"] = field(
        default_factory=lambda: _env_literal("SEARCH_SAVE_MODE", "prompt", {"prompt", "always", "never"}),
        metadata={
            "description": "保存检索文件策略：prompt 每次询问，always 自动保存，never 跳过保存。",
            "json_schema_extra": {"langgraph_nodes": ["search_agent"]},
        },
    )

    enable_rag_tools: bool = field(
        default_factory=lambda: _env_bool("ENABLE_RAG_TOOLS", False),
        metadata={
            "description": "Whether to expose the RAG tools to the agent.",
            "json_schema_extra": {"langgraph_nodes": ["tools", "call_model"]},
        },
    )

    rag_vector_db_dir: str = field(
        default_factory=lambda: _env_str("RAG_VECTOR_DB_DIR", ".langgraph_api/vector_db"),
        metadata={
            "description": "Directory for persisted RAG collections.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_embedding_model: str = field(
        default_factory=lambda: _env_str("RAG_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-8B"),
        metadata={
            "description": "Embedding model used for RAG indexing.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_llm_model: str = field(
        default_factory=lambda: _env_str("RAG_LLM_MODEL", "moonshotai/Kimi-K2-Instruct-0905"),
        metadata={
            "description": "Chat model used to synthesize RAG answers.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_grader_model: str = field(
        default_factory=lambda: _env_str("RAG_GRADER_MODEL", "Qwen/Qwen3-Next-80B-A3B-Instruct"),
        metadata={
            "description": "Model used to grade retrieved documents for relevance.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_chunk_size: int = field(
        default_factory=lambda: _env_int("RAG_CHUNK_SIZE", 1000),
        metadata={
            "description": "Chunk size used when splitting documents for RAG.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_chunk_overlap: int = field(
        default_factory=lambda: _env_int("RAG_CHUNK_OVERLAP", 200),
        metadata={
            "description": "Token overlap used when splitting documents for RAG.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_default_top_k: int = field(
        default_factory=lambda: _env_int("RAG_DEFAULT_TOP_K", 8),
        metadata={
            "description": "Default number of documents retrieved for RAG queries.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_use_grading_default: bool = field(
        default_factory=lambda: _env_bool("RAG_USE_GRADING_DEFAULT", False),
        metadata={
            "description": "Whether to grade retrieved documents by default.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_pdf_ocr_mode: Literal["auto", "always", "never", "disabled", "fallback", "force", "empty_pages"] = field(
        default="always",
        metadata={
            "description": "PDF OCR strategy: auto (fallback on empty text), always (force OCR), never/disabled.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_pdf_ocr_prompt: str = field(
        default_factory=lambda: _env_str("RAG_PDF_OCR_PROMPT", "<|grounding|>Convert the document to markdown."),
        metadata={
            "description": "Prompt sent to the OCR model.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_pdf_ocr_dpi: int = field(
        default_factory=lambda: _env_int("RAG_PDF_OCR_DPI", 96),
        metadata={
            "description": "Rendering DPI when rasterizing PDF pages for OCR.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_pdf_ocr_output_dir: str = field(
        default_factory=lambda: _env_str("RAG_PDF_OCR_OUTPUT_DIR", "paper"),
        metadata={
            "description": "Directory to store OCR markdown exports (blank disables saving).",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_deepseek_home: str = field(
        default_factory=lambda: _env_str("RAG_DEEPSEEK_HOME", ""),
        metadata={
            "description": "Path to DeepSeek-OCR vLLM project for local OCR (run_dpsk_ocr_pdf.py).",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_deepseek_model_path: str = field(
        default_factory=lambda: _env_str("RAG_DEEPSEEK_MODEL_PATH", ""),
        metadata={
            "description": "Local DeepSeek-OCR model directory used by vLLM backend.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_deepseek_cuda_devices: str = field(
        default_factory=lambda: _env_str("RAG_DEEPSEEK_CUDA_DEVICES", "0"),
        metadata={
            "description": "CUDA_VISIBLE_DEVICES value when invoking local DeepSeek-OCR.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    rag_index_mode: Literal["ocr", "index", "ocr_index", "disabled"] = field(
        default="ocr_index",
        metadata={
            "description": "RAG indexing strategy: ocr (DeepSeek OCR for PDFs), index (text-only), ocr_index (OCR first, then text indexing), disabled (no auto indexing).",
            "json_schema_extra": {"langgraph_nodes": ["planner_agent"]},
        },
    )

    rag_require_deepseek_ocr: bool = field(
        default_factory=lambda: _env_bool("RAG_REQUIRE_DEEPSEEK_OCR", False),
        metadata={
            "description": "If true, require DeepSeek-OCR configuration when rag_index_mode is 'ocr'.",
            "json_schema_extra": {"langgraph_nodes": ["rag_agent"]},
        },
    )

    # ---- AgentFlow-style instrumentation switches ----
    agentflow_style_trace: bool = field(
        default_factory=lambda: _env_bool("AGENTFLOW_STYLE_TRACE", True),
        metadata={
            "description": "Enable AgentFlow-style plan/execute/verify trace messages and execution records.",
        },
    )

    agentflow_verifier_strict: bool = field(
        default_factory=lambda: _env_bool("AGENTFLOW_VERIFIER_STRICT", False),
        metadata={
            "description": "If true, the verifier marks more executions as 'revise' and suggests next steps.",
        },
    )

    require_task_confirmation: bool = field(
        default_factory=lambda: _env_bool("REQUIRE_TASK_CONFIRMATION", False),
        metadata={
            "description": "If true, tasks are marked as 'awaiting_confirmation' after completion and require user confirmation ('confirm' or 'complete_task') before being marked as 'completed'.",
            "json_schema_extra": {"langgraph_nodes": ["human_router"]},
        },
    )


    def __post_init__(self) -> None:
        """Fetch env vars for attributes that were not passed as args.
        
        🔴 PRIORITY: Environment variables (.env) ALWAYS override LangGraph configurable.
        This ensures .env is the single source of truth for all configuration.
        """
        import os
        from dataclasses import fields

        for f in fields(self):
            if not f.init:
                continue

            current_value = getattr(self, f.name)
            default_value = f.default
            env_var_name = f.name.upper()
            env_value = os.environ.get(env_var_name)

            # 🔴 MODIFIED: Environment variables ALWAYS override (highest priority)
            # This is intentional: .env should be the single source of truth
            if env_value is not None:
                if isinstance(default_value, bool):
                    # Handle boolean environment variables
                    env_bool_value = env_value.lower() in ("true", "1", "yes", "on")
                    setattr(self, f.name, env_bool_value)
                elif isinstance(default_value, int):
                    # Handle integer environment variables
                    try:
                        setattr(self, f.name, int(env_value))
                    except (ValueError, TypeError):
                        # Fallback to current value if conversion fails
                        pass
                else:
                    setattr(self, f.name, env_value)

        # Normalize execution mode (also backward compatible with AUTO_DELEGATE_TASKS env)
        mode = getattr(self, "execution_mode", "autonomous")
        if isinstance(mode, str):
            normalized = mode.strip().lower()
            if normalized not in {"autonomous", "human_in_loop"}:
                normalized = "autonomous"
        else:
            normalized = "autonomous"
        self.execution_mode = normalized  # type: ignore[assignment]

        # Legacy env support: if AUTO_DELEGATE_TASKS provided, respect it for autonomous preference
        legacy_auto = os.environ.get("AUTO_DELEGATE_TASKS")
        if legacy_auto is not None:
            legacy_flag = legacy_auto.lower() in ("true", "1", "yes", "on")
            if legacy_flag:
                self.execution_mode = "autonomous"
            else:
                self.execution_mode = "human_in_loop"

        # Normalize RAG index mode
        index_mode_raw = getattr(self, "rag_index_mode", "ocr_index")
        if isinstance(index_mode_raw, str):
            index_mode = index_mode_raw.strip().lower()
        else:
            index_mode = "ocr_index"
        if index_mode not in {"ocr", "index", "ocr_index", "disabled"}:
            index_mode = "ocr_index"
        self.rag_index_mode = index_mode  # type: ignore[assignment]

        # Ensure rag_require_deepseek_ocr is boolean
        self.rag_require_deepseek_ocr = bool(getattr(self, "rag_require_deepseek_ocr", False))

        # Adjust default OCR mode based on index strategy (without overriding explicit config)
        default_pdf_mode = Context.__dataclass_fields__["rag_pdf_ocr_mode"].default  # type: ignore[index]
        if self.rag_index_mode in {"disabled", "index"} and self.rag_pdf_ocr_mode == default_pdf_mode:
            self.rag_pdf_ocr_mode = "disabled"
        elif (
            self.rag_index_mode in {"ocr", "ocr_index"}
            and self.rag_pdf_ocr_mode in {"disabled", "never"}
            and self.rag_require_deepseek_ocr
        ):
            self.rag_pdf_ocr_mode = "auto"
