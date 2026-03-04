# RAGHive  
### MA-RAG-XAI: Multi-Agent Retrieval-Augmented Generation with Intrinsic Explainability

## Overview
**RAGHive** is a "glass-box" Multi-Agent Retrieval-Augmented Generation (MA-RAG) framework developed as part of my **Bachelor’s Thesis**.

Traditional RAG systems operate as **black boxes**, where intermediate reasoning steps are hidden.  
This project introduces **Multi-Agent Orchestration combined with Explainable AI (XAI)** to ensure that every reasoning step is:

- Transparent
- Measurable
- Evidence-grounded

The system integrates a **NormEnsembleXAI Layer** that mathematically validates retrieved evidence using **gradient-based normalization and ensemble aggregation techniques**, allowing the model to justify its reasoning process.

---

# System Architecture

The framework decomposes complex queries into a collaborative workflow between specialized AI agents.

### Planner Agent
Deconstructs multi-hop queries into a logical sequence of reasoning steps.

### Step Definer
Generates context-aware search queries for each reasoning step.

### Evidence Extractor *(Upcoming)*
Uses **XAI-based metrics** to filter and verify retrieved documents.

### QA Agent
Synthesizes the final answer with full **source attribution and reasoning trace**.

---

# Tech Stack

| Component | Technology |
|--------|--------|
| Orchestration | LangGraph (state-based agent workflows) |
| Local Inference | vLLM running on NVIDIA A100 |
| Language Model | Qwen 2.5-32B-Instruct (OpenAI-compatible API) |
| Vector Database | ChromaDB |
| Embeddings | BAAI/bge-m3 (Hybrid Retrieval) |
| XAI Layer | NormEnsembleXAI implementation |

---

# Project Roadmap

## Phase 1 — Logic Orchestration
- [x] Setup **vLLM server on A100**
- [x] Implement **planner_node with structured output**
- [x] Define **global GraphState for reasoning traces**

## Phase 2 — Retrieval & Extraction
- [ ] Integrate **ChromaDB with BGE-M3 embeddings**
- [ ] Implement **step_definer for dynamic sub-query generation**

## Phase 3 — Explainability Layer
- [ ] Implement **NormEnsembleXAI for evidence verification**
- [ ] Create **Reasoning Trace Visualization for users**

---

# Current Progress (Planner Logic)

The **Planner Agent** is currently operational and runs on the **local A100 cluster**.

It uses **guided decoding** to enforce a strict **JSON schema** for downstream agent communication.


---

# Academic References

This project is inspired by the following research works:

**MA-RAG**  
Multi-Agent Retrieval-Augmented Generation via Collaborative Chain-of-Thought Reasoning.

**NormEnsembleXAI**  
Unveiling the Strengths and Weaknesses of XAI Ensemble Techniques.

---

# Future Work

Planned improvements include:

- Full **multi-hop retrieval pipeline**
- **Explainability dashboards**
- **Real-time reasoning trace visualization**
- Improved **agent collaboration protocols**

---

# Disclaimer

This repository is part of an **ongoing Bachelor's Thesis project**.  
The implementation is under active development and will be updated iteratively as research progresses.
