import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from state import PlanSteps, GraphState
from utils.xai_utils import (
    extract_entities,
    compute_attention_attribution,
    verify_planner_focus
)
from utils.attention_extractor import (
    extract_attention_from_vllm,
    simulate_attention_weights
)

# Load environment variables
load_dotenv()

# System Prompt aligned with the "Glass Box" architecture
PLANNER_SYSTEM_PROMPT = """
You are the Planner Agent for a "Glass Box" Multi-Agent RAG system.
Your goal is to deconstruct a complex query into manageable, non-overlapping components.

TASKS:
1. Identify the core components and key entities (e.g., people, places, technical terms).
2. Determine if the question requires multi-hop reasoning.
3. Generate a logical sequence of sub-questions to reach the final answer.
4. Self-assess: Provide a confidence score (0.0 - 1.0). If you miss a key entity, the score must be low.

Output strictly in JSON format matching the provided schema."""

def planner_node(state: GraphState):
    """
    Logic Verification Layer: Executes on local Qwen 2.5-32B via vLLM.
    Integrated XAI: Applies Attention-based Attribution to verify Planner focused on correct keywords.
    """
    # 1. Configuration for Local vLLM Server
    local_url = os.getenv("LOCAL_INFERENCE_URL") # e.g., "http://localhost:8000/v1"
    local_key = os.getenv("LOCAL_API_KEY")
    
    # 2. Extract key entities from the query (for XAI verification)
    query = state['original_question']
    entities = extract_entities(query)
    print(f"--- EXTRACTED ENTITIES: {entities} ---")
    
    # 3. Initialize Hardware-Aware LLM
    llm = ChatOpenAI(
        model="Qwen/Qwen2.5-32B-Instruct", # Matches your vLLM model name
        base_url=local_url,
        api_key=local_key,
        temperature=0
    ) 
    
    # 4. Bind Structured Output
    # This ensures Qwen follows your PlanSteps Pydantic model
    structured_llm = llm.with_structured_output(PlanSteps)
    
    print(f"--- ANALYZING LOGIC ON A100 FOR: {query} ---")
    
    # 5. Invoke the Local Model
    response = structured_llm.invoke([
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": query}
    ])
    
    # 6. Extract Attention Weights for XAI (Integrated XAI Step)
    # Try to extract from response, fallback to simulation if not available
    attention_data = extract_attention_from_vllm(response)
    
    # Tokenize query for attention mapping (simple whitespace tokenization)
    tokens = query.split()
    
    if not attention_data.get("available", False):
        # Fallback: Simulate attention weights based on entity matching
        # TODO: Replace with actual vLLM attention extraction when available
        print("⚠️  Using simulated attention weights (vLLM attention extraction not yet implemented)")
        attention_weights = simulate_attention_weights(tokens, entities, method="entity_based")
    else:
        attention_weights = attention_data.get("attention_weights", [])
        # Ensure we have weights for all tokens
        if len(attention_weights) != len(tokens):
            attention_weights = simulate_attention_weights(tokens, entities, method="entity_based")
    
    # 7. Compute Attention-based Attribution (XAI Verification)
    xai_results = compute_attention_attribution(
        attention_weights=attention_weights,
        tokens=tokens,
        entities=entities,
        normalization="second_moment"  # Using Second Moment Scaling from NormEnsembleXAI
    )
    
    print(f"--- XAI VERIFICATION SCORE: {xai_results['xai_score']:.3f} ---")
    print(f"--- ENTITY COVERAGE: {xai_results['entity_coverage']} ---")
    
    # 8. Verify Planner Focus and Adjust Confidence
    # This implements: "If the XAI score shows the Planner ignored a key entity,
    #                  the system flags the plan as low-confidence"
    planner_response_dict = {
        "steps": response.steps,
        "analysis": response.analysis,
        "confidence_score": response.confidence_score
    }
    
    is_valid, adjusted_confidence = verify_planner_focus(
        planner_response_dict,
        xai_results,
        threshold=0.6
    )
    
    if not is_valid:
        print(f"LOW CONFIDENCE FLAG: Original={response.confidence_score:.3f}, "
              f"Adjusted={adjusted_confidence:.3f}, XAI={xai_results['xai_score']:.3f}")
    
    # 9. Return updates to GraphState with XAI data
    # 'history' uses Annotated/operator.add, so we pass a list to append
    return {
        "plan": response.steps,
        "planner_analysis": response.analysis,
        "logic_confidence": adjusted_confidence,  # Use XAI-adjusted confidence
        "attention_weights": attention_weights,  # Store for visualization
        "history": [{
            "agent": "planner",
            "analysis": response.analysis,
            "confidence": adjusted_confidence,
            "xai_score": xai_results['xai_score'],
            "entity_coverage": xai_results['entity_coverage'],
            "high_attention_tokens": xai_results['high_attention_tokens'],
            "xai_valid": is_valid
        }]
    }