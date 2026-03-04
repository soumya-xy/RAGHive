"""
XAI Utilities for Attention-based Attribution
Implements the NormEnsembleXAI approach for the Planner Agent
"""
from typing import List, Dict, Tuple, Optional
import numpy as np
from collections import Counter
import re


def extract_entities(query: str) -> List[str]:
    """
    Extract key entities (keywords) from the user query.
    Entities include: proper nouns, important verbs, and domain-specific terms.
    
    Args:
        query: The user's input query
        
    Returns:
        List of identified key entities/keywords
    """
    # Convert to lowercase for processing
    query_lower = query.lower()
    
    # Extract proper nouns (capitalized words)
    proper_nouns = re.findall(r'\b[A-Z][a-z]+\b', query)
    
    # Extract important question words and verbs
    important_words = ['who', 'what', 'where', 'when', 'why', 'how', 
                      'director', 'movie', 'film', 'actor', 'author', 
                      'book', 'year', 'date', 'location', 'company']
    
    found_important = [word for word in important_words if word in query_lower]
    
    # Extract domain-specific terms (longer words that might be entities)
    words = re.findall(r'\b\w{4,}\b', query_lower)
    # Filter out common stop words
    stop_words = {'that', 'this', 'with', 'from', 'have', 'been', 'were', 
                  'their', 'there', 'these', 'which', 'would', 'could', 'should'}
    domain_terms = [w for w in words if w not in stop_words and len(w) > 3]
    
    # Combine and deduplicate
    all_entities = list(set(proper_nouns + found_important + domain_terms[:5]))
    
    return all_entities


def normalize_attention_weights(attention_weights: List[float], 
                                method: str = "second_moment") -> List[float]:
    """
    Normalize attention weights using different normalization methods.
    Based on NormEnsembleXAI paper.
    
    Args:
        attention_weights: Raw attention weights per token
        method: Normalization method ('second_moment', 'standard', 'robust')
        
    Returns:
        Normalized attention weights
    """
    if not attention_weights:
        return []
    
    attn_array = np.array(attention_weights)
    
    if method == "second_moment":
        # Second moment scaling (Equation 3 from NormEnsembleXAI paper)
        std_estimate = np.std(attn_array)
        if std_estimate > 0:
            normalized = attn_array / std_estimate
        else:
            normalized = attn_array
    elif method == "standard":
        # Normal standardization (Equation 1)
        mean_val = np.mean(attn_array)
        std_val = np.std(attn_array)
        if std_val > 0:
            normalized = (attn_array - mean_val) / std_val
        else:
            normalized = attn_array - mean_val
    elif method == "robust":
        # Robust standardization (Equation 2)
        median_val = np.median(attn_array)
        q75, q25 = np.percentile(attn_array, [75, 25])
        iqr = q75 - q25
        if iqr > 0:
            normalized = (attn_array - median_val) / iqr
        else:
            normalized = attn_array - median_val
    else:
        normalized = attn_array
    
    return normalized.tolist()


def compute_attention_attribution(attention_weights: List[float],
                                 tokens: List[str],
                                 entities: List[str],
                                 normalization: str = "second_moment") -> Dict:
    """
    Compute Attention-based Attribution scores and verify entity coverage.
    
    This implements the core XAI verification for the Planner Agent:
    - Normalizes attention weights
    - Identifies which tokens received high attention
    - Checks if key entities align with high-attention tokens
    
    Args:
        attention_weights: Attention weights per token (from model)
        tokens: Tokenized input tokens
        entities: Key entities extracted from query
        normalization: Normalization method to use
        
    Returns:
        Dictionary with:
        - attribution_scores: Normalized attention scores per token
        - entity_coverage: Which entities were covered by high attention
        - xai_score: Overall XAI verification score (0-1)
        - high_attention_tokens: Tokens with top attention
    """
    if not attention_weights or not tokens:
        return {
            "attribution_scores": [],
            "entity_coverage": {},
            "xai_score": 0.0,
            "high_attention_tokens": []
        }
    
    # Normalize attention weights
    normalized_attn = normalize_attention_weights(attention_weights, normalization)
    
    # Get top-k tokens by attention (k = min(10, len(tokens)))
    k = min(10, len(tokens))
    top_indices = np.argsort(normalized_attn)[-k:][::-1]
    high_attention_tokens = [(tokens[i], normalized_attn[i]) for i in top_indices]
    
    # Check entity coverage: which entities appear in high-attention tokens?
    entity_coverage = {}
    tokens_lower = [t.lower() for t in tokens]
    
    for entity in entities:
        entity_lower = entity.lower()
        # Check if entity appears in tokens
        entity_indices = [i for i, tok in enumerate(tokens_lower) 
                         if entity_lower in tok or tok in entity_lower]
        
        if entity_indices:
            # Get max attention for this entity
            max_attn = max([normalized_attn[i] for i in entity_indices], default=0.0)
            entity_coverage[entity] = {
                "found": True,
                "max_attention": float(max_attn),
                "indices": entity_indices
            }
        else:
            entity_coverage[entity] = {
                "found": False,
                "max_attention": 0.0,
                "indices": []
            }
    
    # Calculate XAI Score: fraction of entities with high attention
    # High attention = above median of normalized attention
    median_attn = np.median(normalized_attn)
    entities_with_high_attn = sum(
        1 for e in entity_coverage.values() 
        if e["found"] and e["max_attention"] >= median_attn
    )
    
    total_entities = len(entities) if entities else 1
    xai_score = entities_with_high_attn / total_entities if total_entities > 0 else 0.0
    
    return {
        "attribution_scores": normalized_attn,
        "entity_coverage": entity_coverage,
        "xai_score": float(xai_score),
        "high_attention_tokens": high_attention_tokens[:5],  # Top 5 for visualization
    }


def verify_planner_focus(planner_response: Dict,
                        xai_results: Dict,
                        threshold: float = 0.6) -> Tuple[bool, float]:
    """
    Verify that the Planner focused on correct keywords using XAI.
    
    This is the core verification step mentioned in the project synopsis:
    "If the XAI score shows the Planner ignored a key entity, 
     the system flags the plan as low-confidence."
    
    Args:
        planner_response: The PlanSteps response from the planner
        xai_results: Results from compute_attention_attribution
        threshold: Minimum XAI score to consider plan valid (default 0.6)
        
    Returns:
        Tuple of (is_valid, adjusted_confidence)
        - is_valid: Whether the plan passes XAI verification
        - adjusted_confidence: Original confidence adjusted by XAI score
    """
    original_confidence = planner_response.get("confidence_score", 0.0)
    xai_score = xai_results.get("xai_score", 0.0)
    
    # Adjust confidence: blend original confidence with XAI verification
    # If XAI shows low entity coverage, reduce confidence
    adjusted_confidence = original_confidence * (0.5 + 0.5 * xai_score)
    
    # Plan is valid if both original confidence and XAI score are above threshold
    is_valid = original_confidence >= threshold and xai_score >= threshold
    
    return is_valid, adjusted_confidence
