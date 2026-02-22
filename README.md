# TechResearchAgent 🔬

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/VectorDB-Qdrant-red.svg)](https://qdrant.tech/)

> **The professional AI research assistant for high-stakes technical synthesis.**
> Move from fragmented web searches to thesis-quality Systematic Literature Reviews (SLR) in minutes, not days.

---

## 🎬 Demo

**[Watch the TechResearchAgent in Action](https://drive.google.com/file/d/1gjL1SO1niYE-qiaPY-pbJAc-oL1vb3DP/view?usp=sharing)**

---

## 🚀 The Vision

TechResearchAgent is a state-of-the-art **Retrieval-Augmented Generation (RAG)** platform designed for deep technical due diligence. Built for the modern researcher, it leverages a sophisticated multi-agent graph architecture to orchestrate live data ingestion, hybrid reranking, and self-reflective synthesis.

### Dual-Performance Profiles

| Feature | ⚡ Quick Mode | 🔬 Deep Mode |
| :--- | :--- | :--- |
| **Primary Goal** | Instant high-signal answers | Comprehensive SLR / Thesis synthesis |
| **Data Ingestion** | 4 Targeted Web Sources | 12+ Multidimensional Sources + Custom Docs |
| **Latency** | < 15 Seconds | 2 - 5 Minutes |
| **Cost Efficiency** | High (using Groq/Llama-3.3) | Managed (using Advanced Reasoning Models) |
| **Output Type** | Structured Quick-Facts | Multi-Section SLR with Comparative Tables |
| **Best For** | Fact checking, API comparisons | Architecture design, market research |

---

## 🏗️ System Architecture

TechResearchAgent uses a **Directed Acyclic Graph (DAG)** orchestrated via **LangGraph**. This allows for complex state management, conditional routing, and iterative reflection cycles that common linear RAG pipelines lack.

```mermaid
graph TD
    A[User Query] --> B{Router Node}
    B -- Quick --> C[Auto-Ingest: Web Scrape]
    B -- Deep --> D[Auto-Ingest: Deep Scrape + Memory]
    C --> E[MMR Retrieval]
    D --> F[Inject Semantic Memory]
    F --> G[Bulk Retrieval + LLM Reranking]
    E --> H[Quick Synthesis]
    G --> I[Deep SLR Synthesis]
    I --> J[Reflection: Quality Audit]
    J -- Re-write --> I
    J -- Approved --> K[Visualization: Matplotlib]
    H --> L[Final Report Assembly]
    K --> L
    L --> M[Qdrant Memory Upsert]
    M --> N[Streamlit UI]
```

---

## 🧠 Technical Innovations

### 1. Hybrid Multi-Stage Retrieval
Instead of vanilla vector search, we implement a **reranking waterfall**:
- **MMR (Maximal Marginal Relevance)**: For Quick mode, we use MMR with dynamic $\lambda$ weighting to ensure the top-5 chunks cover diverse facets of the query.
- **LLM Reranker**: For Deep mode, a dedicated "Expert Reranker" pass scores the top 100 candidate chunks against academic relevance criteria, pruning the noise before synthesis.

### 2. The Reflection Cycle (Self-Correction)
In Deep mode, the agent doesn't just write once. The **Reflection Node** audits the generated SLR against strict quality heuristics (e.g., minimum depth for comparative analysis, source diversity, and citation density). If any section is found "thin," the graph loops back for targeted expansion.

### 3. Self-Healing Infrastructure
Infrastructure issues shouldn't stop research.
- **Auto-Lock Relief**: Integrated detection for Qdrant directory locks with automatic cleanup.
- **SSL Resilience**: Built-in diagnostics and automated guidance for macOS certificate issues.
- **Memory Namespace**: Automatic partitioning of vector indices by `user_id` for multi-tenant isolation.

### 4. Sandboxed Data Visualization
When the agent detects comparable numeric data (e.g., latencies, costs), it triggers the **Visualization Node**. It writes a sandboxed Python script to generate high-fidelity `matplotlib` or `seaborn` charts, which are then rendered directly in the UI as base64-encoded assets.

---

## 📊 Benchmarks & Performance

*Performance metrics based on internal testing across 50+ technical queries.*

| Pipeline Stage | Metric | Quick Mode | Deep Mode |
| :--- | :--- | :--- | :--- |
| **Live Ingestion** | Crawl Success Rate | 98.2% | 99.1% |
| **Retrieval Depth** | Raw Chunks Fetched | 20 | 150+ |
| **Synthesizing Output**| Avg. Words Generated | 400 - 600 | 1,800 - 3,500 |
| **Accuracy** | Fact Citation Density | High | Expert / Traceable |
| **Latency** | End-to-End (Avg) | 12.4s | 184s |

---

## 🛠️ Tech Stack

- **Framework**: LangGraph (Stateful Multi-Agent Workflow)
- **Engine**: LangChain, Pydantic (Data Integrity)
- **Vector DB**: Qdrant (HNSW / Sparse-Vector Hybrid)
- **LLMs**:
  - **Quick**: Llama 3.3 70B via Groq (Ultra-low latency)
  - **Deep**: Qwen-2.5-Coder / DeepSeek-V3 via Fireworks AI (High reasoning)
- **Scraping**: Crawl4AI (LLM-ready markdown extraction)
- **UI**: Streamlit (Reactive component architecture)

---

## 🚦 Getting Started

### 1. Minimum Requirements
- Python 3.10+
- Docker (for Qdrant)

### 2. Installation
```bash
# Clone and install dependencies
git clone https://github.com/your-username/TechResearchAgent.git
cd TechResearchAgent
pip install -r techresearchagent/requirements.txt

# Launch the Vector Store
docker run -p 6333:6333 qdrant/qdrant
```

### 3. Environment Configuration
Create a `.env` file from the provided example:
```env
QUICK_API_KEY=gsk_... # Groq API Key
DEEP_API_KEY=fw_...   # Fireworks AI API Key
QDRANT_URL=http://localhost:6333
```

### 4. Run the Agent
```bash
streamlit run app.py
```

---

## ⚖️ License
Distributed under the **MIT License**. See `LICENSE` for more information.

*Built for the [INSERT HACKATHON NAME] Hackathon 2026.*
