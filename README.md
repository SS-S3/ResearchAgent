# TechResearchAgent 🔬

A dual-mode AI research assistant with RAG (Retrieval Augmented Generation). Supports **Quick** mode for fast responses and **Deep** mode for comprehensive research.

## Features

- ⚡ **Quick Mode**: Fast responses using MMR retrieval and lightweight models
- 🔬 **Deep Mode**: Comprehensive research with LLM reranking, reflection, and auto-generated visualizations
- 📚 **RAG System**: Qdrant vector database for memory and context retrieval
- 🧠 **Memory**: Session summaries stored for future context injection
- 📊 **Visualizations**: Auto-generated charts for numeric comparisons (deep mode)

## Requirements

- Python 3.11+
- Docker (for Qdrant vector database)
- API keys (see setup below)

## Quick Start

### 1. Clone and Setup

```bash
# Navigate to project
cd ResearchAgent

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Install dependencies
pip install -r techresearchagent/requirements.txt
```

### 2. Configure API Keys

```bash
# Copy the example env file
cp .env.example .env

# Edit .env with your API keys:
# - QUICK_API_KEY: Groq or OpenRouter (for quick mode)
# - DEEP_API_KEY: Fireworks or OpenRouter (for deep mode)
# - Or use OPENAI_API_KEY as fallback
```

### 3. Start Qdrant (Vector Database)

```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 4. Run the App

```bash
streamlit run app.py
```

## Configuration

All settings are in `.env`:

| Variable          | Description          | Default                                   |
| ----------------- | -------------------- | ----------------------------------------- |
| `QUICK_MODEL`     | Model for quick mode | `qwen/qwen3-8b`                           |
| `DEEP_MODEL`      | Model for deep mode  | `accounts/fireworks/models/glm-4-9b-chat` |
| `QDRANT_URL`      | Qdrant server URL    | `http://localhost:6333`                   |
| `EMBEDDING_MODEL` | Embedding model      | `BAAI/bge-small-en-v1.5`                  |

## Usage

1. **Select Mode**: Choose Quick (⚡) or Deep (🔬) mode
2. **Enter User ID**: Namespace for your memory/retrieval
3. **Ask Question**: Enter your research query
4. **View Results**: See findings, tradeoffs, recommendations, and sources

### Deep Mode Additional Features

- **Source Ingestion**: Add URLs, PDFs, or arXiv papers
- **Auto-Charts**: Numeric comparisons generate visualizations
- **Memory**: Session summaries stored for future context

## Architecture

```
TechResearchAgent/
├── app.py                 # Streamlit UI (minimalistic)
├── techresearchagent/
│   ├── config.py         # Settings & configuration
│   ├── graph.py          # LangGraph orchestration
│   ├── models.py         # Pydantic schemas
│   ├── prompts/          # Jinja2 templates
│   └── tools/
│       ├── retrieval.py  # Qdrant + MMR retrieval
│       ├── memory.py     # Session memory
│       ├── ingest.py    # Source ingestion
│       └── visualize.py # Chart generation
└── tests/                # Test suite
```

## Modes

### Quick Mode

- Fast retrieval (top-5 chunks via MMR)
- Lightweight model (Groq/OpenRouter)
- <30 second response time
- Best for simple queries

### Deep Mode

- Bulk retrieval (100 chunks) → LLM rerank (top-35)
- Reflection node for quality
- Auto-visualization for numeric data
- Session memory persistence
- Best for comprehensive research

## License

MIT
