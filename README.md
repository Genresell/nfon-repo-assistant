# Repo Assistant – Hybrid KG + RAG Codebase Chatbot

AI Engineer Case Study – John Macatangay  

This project implements a **RepoChat-inspired assistant** for code repositories.  
It enables engineers to interact with any GitHub codebase via **natural language questions**, supported by:

- **Neo4j Knowledge Graph** for structural insights  
- **RAG (Retrieval-Augmented Generation)** for semantic code understanding  
- **Agentic reasoning** to choose the right tool per query  
- **Graceful fallback** so the system always returns an answer

---

## 🧩 1. Business Problem

Engineering teams need to:

- Understand new codebases fast
- Explore relationships (files, authors, commits, endpoints)
- Investigate recent change impact
- Improve onboarding & debugging efficiency

Conventional code search and pure LLM-QA fail because they lack:

- **explicit structure**  
- **context-aware reasoning**  
- **explainability**

📌 Solution: A unified assistant combining a **Knowledge Graph** and **Semantic Retrieval**.

---

## 🏗️ 2. Architecture

```text
               ┌─────────────────────────┐
               │   Streamlit Frontend    │
               │  Repo select & chat UI  │
               └────────┬────────────────┘
                        │ /chat HTTP
                        ▼
             ┌──────────────────────┐
             │ FastAPI Backend      │
             │ backend.py           │
             └───────┬──────────────┘
                     │ classify_question()
  ┌──────────────────┴─────────────────────┐
  │                                        │
  ▼                                        ▼
┌────────────────────┐         ┌─────────────────────┐
│ GRAPH QA Path      │         │ RAG QA Path         │
│ generate_cypher()  │         │ rag_answer()        │
│ run_cypher()       │         │ Vector search + LLM │
│ explain_graph_answer│        └───────────┬────────┘
└────────┬───────────┘                    │
         │         Fallback if no data ───┘
         ▼
Always return a successful answer

        ▲                                   ▲
        │                                   │
┌───────┴───────────┐             ┌────────┴──────────┐
│ Neo4j Graph DB    │             │ ChromaDB Vector DB │
│ ingestion.py      │             │ ingestion.py       │
└───────────────────┘             └────────────────────┘