
import asyncio
import os
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from research_agent.graph import research_graph
from common.context import Context

# Load environment variables
load_dotenv()

async def main():
    # Prompt designed to replicate the "discovery" of the criteria
    # We start with "planner" to trigger the autonomous workflow.
    # This allows us to demonstrate the agent's ability to plan and then self-correct 
    # (e.g., if web search fails, switching to paper search)
    prompt = (
        "planner [Goal: Identify High-Selectivity Rn MOF Papers]\n"
        "Task: I need to find academic papers on 'high-throughput computational screening of MOFs for high-selectivity Radon capture'.\n"
        "Please generate effective academic search queries, especially using Boolean logic for paper search, and list the relevant papers."
    )

    print(f"\n--- Starting Research Agent Experiment ---\n")
    print(f"Objective: {prompt}\n")

    inputs = {
        "messages": [HumanMessage(content=prompt)],
        "objective": "Determine MOF screening criteria for Radon capture from literature."
    }

    # Config for LangGraph with context_schema
    # We use a checkpointer to persist state across turns in the loop
    from langgraph.checkpoint.memory import MemorySaver
    checkpointer = MemorySaver()
    
    # Re-compile graph with checkpointer for this script run
    research_graph_mem = research_graph
    research_graph_mem.checkpointer = checkpointer

    config = {
        "configurable": {
            "execution_mode": "autonomous",
            "thread_id": "rn_experiment_v1",
            "recursion_limit": 50,
        }
    }
    
    print(f"--- Starting Research Agent Experiment (Autonomous Loop) ---\n")
    
    # Initial input
    current_input = inputs
    
    step_count = 0
    max_steps = 15 
    
    while step_count < max_steps:
        step_count += 1
        print(f"\n--- Step {step_count} ---\n")
        
        event_emitted = False
        # Use the graph with checkpointer
        async for event in research_graph_mem.astream(current_input, config):
            event_emitted = True
            for node_name, state_update in event.items():
                print(f"[Node: {node_name}]")
                
                if "rag_answer" in state_update and state_update["rag_answer"]:
                     print(f"\n🌟 RAG Final Answer:\n{state_update['rag_answer']}\n")
                     # We can stop if we got the answer, but let's let the router decide
                
                if "messages" in state_update:
                    msgs = state_update["messages"]
                    if msgs:
                        last_msg = msgs[-1]
                        if last_msg.type == "ai":
                             content = last_msg.content
                             print(f"Agent Output: {content[:200]}..." if len(content) > 200 else f"Agent Output: {content}")

        # After one turn, check if we need to continue
        # We can inspect the state from the checkpointer
        snapshot = research_graph_mem.get_state(config)
        state_data = snapshot.values
        
        todos = state_data.get("todos", [])
        pending = [t for t in todos if t.get("status") == "pending"]
        
        if not pending and step_count > 1:
            print("\n✅ All tasks completed.")
            break
            
        if pending:
            print(f"\n🔄 Auto-continuing: {len(pending)} tasks pending...")
            # Send a dummy message to trigger the next step in the loop
            current_input = {"messages": [HumanMessage(content="continue")]}
        else:
            # If no pending tasks but just started (e.g. planner just finished), we should continue
            if step_count == 1:
                 current_input = {"messages": [HumanMessage(content="continue")]}
            else:
                 print("\nℹ️ No pending tasks found.")
                 break

    print("\n--- Experiment Finished ---")

if __name__ == "__main__":
    asyncio.run(main())
