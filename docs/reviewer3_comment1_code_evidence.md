# Reviewer 3 Comment 1: Code Evidence Summary

This repository supports the response to Reviewer #3, Comment 1 by exposing the implementation of the human-in-the-loop agent workflow.

## What Is Agentic Here

The code demonstrates agentic behavior within a supervised scientific workflow:

- `research_agent/graph.py` defines the LangGraph orchestration graph.
- `research_agent/planner_agent.py` decomposes high-level objectives into executable tasks.
- `research_agent/router_helpers.py` routes user instructions and task state to specialized agents.
- `research_agent/search_agent.py` plans web/paper-search queries and collects evidence.
- `research_agent/rag_agent.py` indexes and retrieves literature evidence.
- `research_agent/memory_agent.py` stores validated findings as persistent research memory.
- `research_agent/task_management_tools.py` tracks task status and human confirmation.

## What Remains Human-In-The-Loop

The system does not claim full end-to-end autonomy. The following steps remain under researcher supervision:

- defining the scientific objective;
- confirming key task transitions;
- running large-scale GCMC and ML jobs;
- validating physical interpretation;
- deciding which rules enter the final screening protocol.

This distinction is the basis for describing the system as a **human-in-the-loop AI-agent workflow** rather than a fully autonomous screening platform.
