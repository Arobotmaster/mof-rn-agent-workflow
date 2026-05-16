# MOF Rn-Capture Agent Workflow

This repository contains the source code for the human-in-the-loop AI-agent workflow used in the manuscript:

**AI Agent-Driven Discovery of Metal-Organic Frameworks for Radon Capture: Integrating Machine Learning and Molecular Simulation**

The code is provided as technical evidence for the agentic components discussed in the response to Reviewer #3. It is not a fully autonomous end-to-end laboratory platform. Instead, it implements a **human-in-the-loop LangGraph workflow** for screening-protocol generation, literature/RAG support, tool routing, task management, and memory update.

## Scope

The public release includes:

- `research_agent/`: LangGraph nodes for planner, router, search, RAG, memory, and task-management agents.
- `common/`: shared context, model-loading, prompts, MCP setup, web search, and RAG/OCR utilities.
- `scripts/`: representative scripts for reproducing the Rn literature-search workflow and MOF-design workflow.
- `langgraph.json`: LangGraph graph entry point.
- `.env.example`: environment-variable template.

The public release excludes local runtime artifacts, private `.env` files, vector stores, checkpoints, PDF/full-text literature files, generated search logs, and cached outputs.

## Agentic Evidence

Within a human-in-the-loop workflow, the agent system can:

1. Decompose a high-level research goal into subtasks.
2. Route subtasks to planner, search, RAG, and memory agents.
3. Generate search queries and collect evidence from web/paper-search tools.
4. Index and retrieve literature evidence through RAG.
5. Convert retrieved evidence into screening-rule candidates.
6. Update persistent research memory with validated screening knowledge.
7. Surface task state and request human confirmation at key decision points.

Research-objective definition, large-scale GCMC/ML execution, and final scientific interpretation remain under researcher supervision.

## Installation

```bash
git clone https://github.com/Arobotmaster/mof-rn-agent-workflow.git
cd mof-rn-agent-workflow
python -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

Fill `.env` with the providers you need. Most integrations are optional; unavailable tools are skipped or fail with explicit configuration errors.

## Run With LangGraph

```bash
langgraph dev
```

The graph entry point is configured in `langgraph.json`:

```json
{
  "graphs": {
    "research_agent": "./research_agent/graph.py:graph"
  }
}
```

## Representative Scripts

Run a representative Rn-capture literature-search workflow:

```bash
python scripts/run_rn_experiment.py
```

Run a MOF-design workflow:

```bash
python scripts/run_mof_design.py
```

Run OCR for a PDF directory when a local DeepSeek-OCR installation is configured:

```bash
python scripts/ocr_pdf_pages.py --input-dir ./pdf --output-dir ./paper
```

## Configuration Notes

- `TAVILY_API_KEY`: optional web-search provider.
- `SERPAPI_API_KEY` and `PAPER_SEARCH_MCP_DIR`: optional paper-search MCP integration.
- `SILICONFLOW_API_KEY`, `DASHSCOPE_API_KEY`, or `OPENAI_API_KEY`: optional LLM providers.
- `RAG_DEEPSEEK_HOME` and `RAG_DEEPSEEK_MODEL_PATH`: optional local DeepSeek-OCR integration.
- `SEARCH_AGENT_OUTPUT_DIR`: optional directory for saved search summaries.

No private API keys or local runtime databases are included in this repository.

## Citation

If you use this code, please cite the associated manuscript once available.
