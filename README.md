# RAGHive 
##A MA-RAG-XAI: Multi-Agent RAG with Intrinsic Explainability 
Overview
This repository contains my Bachelor Thesis Project : a "Glass Box" Multi-Agent Retrieval-Augmented Generation (RAG) framework. While standard RAG systems operate as "black boxes," this project integrates Multi-Agent Orchestration with Explainable AI (XAI) to ensure every reasoning hop is transparent, measurable, and grounded.

The core of the system is the NormEnsembleXAI Layer, which mathematically validates evidence extraction using gradient-based normalization and aggregation techniques.

System Architecture
The framework decomposes complex queries into a collaborative workflow between specialized agents:

Planner Agent: Deconstructs multi-hop queries into a logical sequence of sub-tasks.

Step Definer: Generates context-aware search queries for each reasoning step.

Evidence Extractor: (Upcoming) Uses XAI metrics to filter and verify retrieved documents.

QA Agent: Synthesizes the final answer with full source attribution.

🛠️ Tech Stack
Orchestration: LangGraph (State-based agentic workflows)

Local Inference: vLLM running on NVIDIA A100

Language Model: Qwen 2.5-32B-Instruct (via OpenAI-compatible API)

Vector DB: ChromaDB

Embeddings: BAAI/bge-m3 (Hybrid Retrieval)

XAI Library: Implementation based on the NormEnsembleXAI research paper.

🚀 Project Roadmap
[x] Phase 1: Logic Orchestration

[x] Setup vLLM server on A100.

[x] Implement planner_node with structured output.

[x] Define global GraphState for reasoning traces.

[ ] Phase 2: Retrieval & Extraction

[ ] Integrate ChromaDB with BGE-M3 embeddings.

[ ] Implement step_definer for dynamic sub-querying.

[ ] Phase 3: Explainability Layer

[ ] Implement NormEnsembleXAI for evidence verification.

[ ] Create a "Reasoning Trace" visualization for end-users.

💻 Current Progress (Planner Logic)
The Planner Agent is currently operational, executing on the local A100 cluster. It utilizes guided decoding to ensure the plan follows a strict JSON schema for downstream agents.

Sample Trace:

Plaintext
--- ANALYZING LOGIC ON A100 ---
User: "Who is the director of Inception and what is their latest movie?"
Plan: 
  1. Identify the director of the movie "Inception".
  2. Search for the most recent film directed by [Director Name].
Confidence Score: 1.0
📝 Academic References
This project implements concepts from the following research:

MA-RAG: Multi-Agent Retrieval-Augmented Generation via Collaborative Chain-of-Thought Reasoning.

NormEnsembleXAI: Unveiling the Strengths and Weaknesses of XAI Ensemble Techniques.

🛡️ Disclaimer
This project is under active development as part of my Bachelor's Thesis. Code is updated iteratively as the research progresses.
