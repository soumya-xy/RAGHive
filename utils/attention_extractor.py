"""
Attention Weight Extraction from vLLM/OpenAI-compatible API
Extracts attention weights from model inference for XAI analysis
"""
from typing import List, Optional, Dict
import json
import numpy as np


def extract_attention_from_vllm(response: any, 
                               return_logprobs: bool = True) -> Dict:
    """
    Extract attention weights and logits from vLLM API response.
    
    Note: vLLM's OpenAI-compatible API may not expose attention weights directly.
    This function handles different response formats and extracts what's available.
    
    For full attention extraction, you may need to:
    1. Use vLLM's internal API with return_attention=True
    2. Or use a proxy model (Qwen 2.5-7B) as mentioned in the synopsis
    
    Args:
        response: Response object from ChatOpenAI/OpenAI API
        return_logprobs: Whether to extract log probabilities if available
        
    Returns:
        Dictionary with:
        - attention_weights: List of attention weights per token (if available)
        - logits: Log probabilities (if available)
        - tokens: Tokenized input tokens (if available)
    """
    attention_weights = []
    logits = []
    tokens = []
    
    # Try to extract from response object
    # Note: Standard OpenAI API doesn't expose attention weights
    # This is a placeholder that will need to be adapted based on your vLLM setup
    
    if hasattr(response, 'response_metadata'):
        metadata = response.response_metadata
        if metadata and 'token_logprobs' in metadata:
            logits = metadata.get('token_logprobs', [])
    
    # For now, return empty structures
    # TODO: Implement actual extraction when vLLM attention is available
    # This might require:
    # 1. Custom vLLM endpoint that returns attention
    # 2. Or using the proxy model (Qwen 2.5-7B) mentioned in synopsis
    
    return {
        "attention_weights": attention_weights,
        "logits": logits,
        "tokens": tokens,
        "available": len(attention_weights) > 0
    }


def simulate_attention_weights(tokens: List[str], 
                                entities: List[str],
                                method: str = "entity_based") -> List[float]:
    """
    Simulate attention weights based on entity matching.
    This is a fallback when direct attention extraction isn't available.
    
    Used for development/testing until full vLLM attention extraction is implemented.
    
    Args:
        tokens: Tokenized input tokens
        entities: Key entities to focus on
        method: Simulation method ('entity_based', 'uniform', 'random')
        
    Returns:
        Simulated attention weights per token
    """
    if method == "entity_based":
        # Higher attention for tokens matching entities
        weights = []
        tokens_lower = [t.lower() for t in tokens]
        entities_lower = [e.lower() for e in entities]
        
        for token in tokens_lower:
            # Check if token matches any entity
            matches = sum(1 for e in entities_lower if e in token or token in e)
            if matches > 0:
                weights.append(0.8 + 0.2 * matches / len(entities_lower))
            else:
                weights.append(0.1 + 0.1 * np.random.random())
        
        # Normalize to sum to 1
        total = sum(weights)
        if total > 0:
            weights = [w / total for w in weights]
        else:
            weights = [1.0 / len(tokens)] * len(tokens)
            
    elif method == "uniform":
        weights = [1.0 / len(tokens)] * len(tokens)
    else:  # random
        weights = np.random.random(len(tokens)).tolist()
        total = sum(weights)
        weights = [w / total for w in weights]
    
    return weights
