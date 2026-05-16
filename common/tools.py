"""This module provides example tools for web scraping and search functionality.

It includes a basic Tavily search function (as an example)

These tools are intended as free examples to get started. For production use,
consider implementing more robust and specialized tools tailored to your needs.
"""

import logging
from typing import Any, Callable, List, Optional, cast

from langchain_tavily import TavilySearch
from langgraph.runtime import get_runtime

from common.context import Context
from common.mcp import (
    get_deepwiki_tools,
    get_sequential_thinking_tools,
    get_paper_search_tools,
)
from common.rag.tools import rag_collections, rag_index, rag_query

logger = logging.getLogger(__name__)


async def web_search(query: str, max_results: Optional[int] = None) -> Optional[dict[str, Any]]:
    """Search for general web results.

    This function performs a search using the Tavily search engine, which is designed
    to provide comprehensive, accurate, and trusted results. It's particularly useful
    for answering questions about current events.
    """
    runtime = get_runtime(Context)
    limit = max_results if max_results is not None else runtime.context.max_search_results
    wrapped = TavilySearch(max_results=limit)
    return cast(dict[str, Any], await wrapped.ainvoke({"query": query}))


async def get_tools() -> List[Callable[..., Any]]:
    """Get all available tools based on configuration."""
    tools = [web_search]

    runtime = get_runtime(Context)

    if runtime.context.enable_deepwiki:
        deepwiki_tools = await get_deepwiki_tools()
        tools.extend(deepwiki_tools)
        logger.info(f"Loaded {len(deepwiki_tools)} deepwiki tools")

    if runtime.context.enable_sequential_thinking:
        st_tools = await get_sequential_thinking_tools()
        tools.extend(st_tools)
        logger.info(f"Loaded {len(st_tools)} sequential-thinking tools")

    ps_tools = await get_paper_search_tools()
    if ps_tools:
        tools.extend(ps_tools)
        logger.info(f"Loaded {len(ps_tools)} paper-search tools")

    if runtime.context.enable_rag_tools:
        tools.extend([rag_index, rag_query, rag_collections])
        logger.info("RAG tools enabled")

    return tools
