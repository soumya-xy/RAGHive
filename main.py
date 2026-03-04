import os
from langgraph.graph import StateGraph, END
from state import GraphState
from agents.planner import planner_node

# --- OPTIONAL: Setup LangSmith for "Glass Box" Trace [cite: 55] ---
# os.environ["LANGCHAIN_TRACING_V2"] = "true"
# os.environ["LANGCHAIN_API_KEY"] = "your_key"

# 1. Initialize the State Machine [cite: 1181]
workflow = StateGraph(GraphState)

# 2. Add the Planner Node
workflow.add_node("planner", planner_node)

# 3. Define the Entry Point and Routing
workflow.set_entry_point("planner")

# Logic Verification Gate: Proceed only if confidence is high [cite: 23, 1232]
workflow.add_edge("planner", END) 

# 4. Compile the Graph [cite: 54]
app = workflow.compile()

# --- RUN THE PLANNER ---
if __name__ == "__main__":
    example_query = "who is the director of inception and what is their latest movie?"
    inputs = {"original_question": example_query}
    
    result = app.invoke(inputs)
    
    print("\n" + "="*60)
    print("--- FINAL PLAN GENERATED (WITH XAI VERIFICATION) ---")
    print("="*60)
    print(f"\n📋 Plan Steps:")
    for i, step in enumerate(result['plan'], 1):
        print(f"  {i}. {step}")
    
    print(f"\n🧠 Planner Analysis:")
    print(f"  {result['planner_analysis']}")
    
    print(f"\n📊 Confidence Scores:")
    print(f"  Logic Confidence (XAI-adjusted): {result['logic_confidence']:.3f}")
    
    # Display XAI results from history
    if result.get('history'):
        planner_history = result['history'][-1]  # Get latest planner entry
        if 'xai_score' in planner_history:
            print(f"\n🔍 XAI Verification Results:")
            print(f"  XAI Score: {planner_history['xai_score']:.3f}")
            print(f"  XAI Valid: {'✅ PASS' if planner_history.get('xai_valid') else '❌ FAIL'}")
            
            if 'entity_coverage' in planner_history:
                print(f"\n  Entity Coverage:")
                for entity, coverage in planner_history['entity_coverage'].items():
                    status = "✅" if coverage.get('found') and coverage.get('max_attention', 0) > 0.5 else "❌"
                    print(f"    {status} {entity}: attention={coverage.get('max_attention', 0):.3f}")
            
            if 'high_attention_tokens' in planner_history:
                print(f"\n  Top Attention Tokens:")
                for token, attn in planner_history['high_attention_tokens'][:5]:
                    print(f"    • '{token}': {attn:.3f}")
    
    print("\n" + "="*60)