# TechResearchAgent

A production-grade, dual-mode RAG-powered research agent designed for technical and engineering audiences. Transforms raw research papers, documentation, blogs, code repositories, and web sources into high-signal, production-ready insights.

## Architecture

```
              ┌───────────┐
              │   Router   │
              │ (quick/deep)│
              └─────┬──────┘
            ┌───────┴───────┐
            │               │
     ┌──────▼──────┐  ┌────▼──────────┐
     │ Quick Mode  │  │ Inject Memory │
     │  (Qwen3 8B) │  │  (Qdrant)     │
     └──────┬──────┘  └────┬──────────┘
            │               │
            │         ┌─────▼─────────┐
            │         │ Deep Research  │
            │         │ (GLM/Fireworks)│
            │         └─────┬─────────┘
            │               │
            │         ┌─────▼─────┐
            │         │  Reflect  │
            │         └─────┬─────┘
            │               │
     ┌──────▼───────────────▼──────┐
     │        Synthesize           │
     │  (sources, cost, charts)    │
     └──────┬──────────────┬───────┘
            │              │
            ▼        ┌─────▼──────┐
           END       │ Memory     │
                     │ Upsert     │
                     └─────┬──────┘
                           ▼
                          END
```

## Key Capabilities

### Dual Modes

| Mode      | Latency | Model                | Retrieval              | Output                           |
| --------- | ------- | -------------------- | ---------------------- | -------------------------------- |
| **Quick** | <30 s   | Qwen3 8B (Groq)      | Top-5 MMR chunks       | Focused answer + 5 sources       |
| **Deep**  | <3 min  | GLM-4 9B (Fireworks) | 100→35 reranked chunks | Rich synthesis + charts + memory |

### Persistent Memory (Qdrant)

- Stores user preferences and auto-summarised session insights after every deep run
- Injects 3–6 relevant past summaries into every query
- Enables cross-conversation referencing that improves over time

### Controlled Ingestion (Deep Mode Only)

- **Web**: BeautifulSoup with JS-rendered Crawl4AI fallback
- **PDF**: PyPDFLoader
- **arXiv**: ArxivLoader
- User-approved; ingested content joins the persistent RAG knowledge base

### Production Features

- Token / cost tracking per query
- Tenacity retries with exponential backoff
- Structured Pydantic outputs (`ResearchReport` schema)
- Clean LangGraph architecture with SQLite checkpointer
- Sandboxed matplotlib chart generation for numeric comparisons
- Dual-provider LLM routing (separate API keys / base URLs for quick vs deep)

## Tech Stack

| Component     | Technology                                          |
| ------------- | --------------------------------------------------- |
| Orchestration | LangGraph 0.2+ (stateful graph + SQLite checkpoint) |
| Vector DB     | Qdrant (dense + filtered search)                    |
| Embeddings    | BAAI/bge-small-en-v1.5 via FastEmbed (384-dim)      |
| Quick LLM     | Qwen3 8B Instruct (Groq, OpenAI-compat)             |
| Deep LLM      | GLM-4 9B Chat (Fireworks, OpenAI-compat)            |
| UI            | Streamlit                                           |
| Config        | pydantic-settings + `.env`                          |
| Reliability   | Tenacity, graceful fallbacks                        |

## Setup

### 1. Prerequisites

- Python 3.10+
- Docker (for local Qdrant)
- Free API keys from **Groq** and/or **Fireworks** (see below)

### 2. Install

```bash
git clone <repo-url>
cd ResearchAgent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r techresearchagent/requirements.txt
pip install langgraph-checkpoint-sqlite
```

> **Note:** If `onnxruntime` fails to import, pin compatible versions:
>
> ```bash
> pip install "numpy==1.26.4" "onnxruntime==1.18.1"
> ```

### 3. Configure

```bash
cp .env.example .env
# Edit .env with your API keys
```

Key environment variables:

| Variable         | Where to get it                                                                            | Cost           |
| ---------------- | ------------------------------------------------------------------------------------------ | -------------- |
| `QUICK_API_KEY`  | [console.groq.com](https://console.groq.com) → API Keys                                    | Free           |
| `DEEP_API_KEY`   | [fireworks.ai](https://fireworks.ai) → Dashboard → API Keys                                | Free $1 credit |
| `QDRANT_API_KEY` | Leave blank for local Docker                                                               | Free           |
| `OPENAI_API_KEY` | _(optional fallback)_ [platform.openai.com/api-keys](https://platform.openai.com/api-keys) | Paid           |

### 4. Start Qdrant (local)

```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 5. Run

```bash
source .venv/bin/activate
streamlit run app.py
```

Open **http://localhost:8501** — use the sidebar **System Status** panel to verify all checks pass.

### 6. Run Tests

```bash
source .venv/bin/activate
pip install pytest
python -m pytest tests/ -v
```

40 tests covering config, models, MMR, visualise helpers, graph construction, router logic, token tracking, synthesise node, embeddings, rerank parsing, and memory injection.

## Cost Breakdown

| Mode  | Estimated Cost     | Provider  |
| ----- | ------------------ | --------- |
| Quick | ~$0.00 (free tier) | Groq      |
| Deep  | <$0.01 per query   | Fireworks |

## Project Structure

```
ResearchAgent/
├── app.py                          # Streamlit UI
├── .env                            # Your API keys (git-ignored)
├── .env.example                    # Environment template
├── tests/
│   └── test_agent.py               # 40-test functional suite
├── techresearchagent/
│   ├── __init__.py
│   ├── config.py                   # Centralised settings (pydantic-settings)
│   ├── graph.py                    # LangGraph orchestration (7 nodes)
│   ├── models.py                   # Pydantic schemas & AgentState
│   ├── requirements.txt            # Pinned dependencies
│   ├── prompts/
│   │   ├── rerank_prompt.j2        # LLM reranking prompt
│   │   ├── system_deep.j2          # Deep-mode system prompt
│   │   └── system_quick.j2         # Quick-mode system prompt
│   └── tools/
│       ├── __init__.py
│       ├── ingest.py               # Source ingestion (web, PDF, arXiv)
│       ├── memory.py               # Qdrant long-term memory
│       ├── retrieval.py            # Retrieval, MMR, LLM reranking
│       └── visualize.py            # Sandboxed chart generation
└── README.md
```

## Deployment

Deployable on free tiers:

- **Streamlit Cloud**: Connect repo, set secrets in dashboard
- **Railway**: Add `Procfile` with `web: streamlit run app.py --server.port $PORT --server.headless true`
- **Hugging Face Spaces**: Use Streamlit SDK space type
- **Docker**: Bring your own `Dockerfile` — the app needs only the `.venv` + a reachable Qdrant instance

## License

MIT
