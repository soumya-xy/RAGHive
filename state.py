from typing import List, TypedDict, Annotated, Union , Optional
import operator
from pydantic import BaseModel, Field

# 1. Structured Output Schema (The Plan)
class PlanSteps(BaseModel):
    """The structured output from the Planner Agent"""
    analysis: str = Field(description="Step-by-step reasoning of how to solve the query")
    steps: List[str] = Field(description="List of independent, sequential sub-questions")
    confidence_score: float = Field(description="Score between 0-1 based on entity recognition")

# 2. The Internal Graph State (The Brain)
class GraphState(TypedDict):
    # User Input
    original_question: str 
    
    # Logic Layer
    plan: List[str] 
    planner_analysis: str
    logic_confidence: float
    
    # Evidence & XAI Layer (Glass Box)
    # Annotated[List, operator.add] ensures data is appended across the cyclic graph
    history: Annotated[List[dict], operator.add] 
    
    # Hardware-Aware Fields for NormEnsembleXAI
    # These will store internal model states once you connect to vLLM [cite: 39, 114]
    attention_weights: Optional[List[float]] 
    logit_outputs: Optional[List[float]]
    
    # Final Output
    final_answer: str 