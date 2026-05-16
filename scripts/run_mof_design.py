
import asyncio
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from research_agent.graph import research_graph
from common.context import Context
from common.prompts import build_mof_design_expert_prompt

# Load environment variables
load_dotenv()

async def main():
    # 1. Define the Target MOF (The "Patient")
    target_mof = "IRMOF-1"
    target_features = (
        "Topology: pcu. Linker: 1,4-benzenedicarboxylate (BDC). "
        "PLD: ~11.2 Å (Very large). "
        "Void Fraction (VF): ~0.80 (Very high). "
        "Hydrophilicity: Moderate (Zn4O cluster is somewhat hydrophilic, linker is non-polar but no hydrophobic groups)."
    )

    # 2. Build the Expert Prompt (The "Knowledge Injection")
    expert_instruction = build_mof_design_expert_prompt(target_mof, target_features)
    
    print(f"\n--- Starting MOF Design Experiment (Section 3.4) ---\
")
    print(f"Target: {target_mof}")
    print(f"Features: {target_features}\n")
    
    # 3. Create the input message
    # We send the System Prompt content as a Human Instruction to ensure the Agent follows it strictly.
    prompt = (
        f"{expert_instruction}\n\n"
        "IMPORTANT: Please DIRECTLY perform the diagnosis and prescription acting as the expert. "
        "DO NOT recommend other agents. Output the analysis report immediately."
    )

    inputs = {
        "messages": [HumanMessage(content=prompt)],
        "objective": f"Optimize {target_mof} for Radon capture based on ML insights."
    }

    # Config for LangGraph with context_schema
    # We pass the configuration dict which maps to the Context dataclass fields
    config = {
        "configurable": {
            "execution_mode": "autonomous",
            # Ensure model is set if required, otherwise it uses default from Context
        }
    }
    
    print("Agent is thinking... (This utilizes 3.1 Literature, 3.2 Simulation, and 3.3 ML Knowledge)\n")

    try:
        async for event in research_graph.astream(inputs, config):
            for node_name, state_update in event.items():
                if "messages" in state_update:
                    msgs = state_update["messages"]
                    if msgs:
                        last_msg = msgs[-1]
                        if last_msg.type == "ai":
                             content = last_msg.content
                             # If we get a long response from the router, it's likely our answer
                             if node_name == "human_router" and len(content) > 50:
                                 print(f"\n[{node_name} Output - The Design Report]\n")
                                 print(content)
                                 print("\n" + "="*50 + "\n")
                                 return # Stop after receiving the report

    except Exception as e:
        print(f"Error executing graph: {e}")

if __name__ == "__main__":
    asyncio.run(main())
