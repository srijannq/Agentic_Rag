# Agentic RAG

An adaptive Retrieval-Augmented Generation (RAG) pipeline built with [LangGraph](https://github.com/langchain-ai/langgraph). The system intelligently routes questions between a local vector store and live web search, then self-grades its own outputs to ensure answers are grounded and relevant before returning them.

## How it works

The pipeline is a stateful graph where each node performs a discrete task:

```
question
   │
   ▼
[Router] ──────────────────────────────┐
   │ vectorstore                       │ websearch
   ▼                                   ▼
[Retrieve]                         [Web Search]
   │                                   │
   ▼                                   │
[Grade Documents] ─── not relevant ────┘
   │ relevant
   ▼
[Generate]
   │
   ▼
[Grade Hallucinations]
   ├── not supported ──► [Generate] (retry)
   ├── not useful    ──► [Web Search]
   └── useful        ──► END
```

### Nodes

| Node | Description |
|---|---|
| **Router** | Classifies the question — routes to vectorstore (agents, prompt engineering, adversarial attacks) or web search for everything else |
| **Retrieve** | Fetches relevant chunks from a local Chroma vector store |
| **Grade Documents** | Filters retrieved chunks, flagging irrelevant ones for web search fallback |
| **Web Search** | Queries Tavily Search API for up-to-date information |
| **Generate** | Produces an answer using the gathered context |
| **Grade Hallucinations** | Checks whether the answer is grounded in the source documents and actually addresses the question |

## Setup

### Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) (package manager)
- [Ollama](https://ollama.ai) running locally (for embeddings)

### Install dependencies

```bash
uv sync
```

### Environment variables

Create a `.env` file in the project root:

```env
NVIDIA_API_KEY=your_nvidia_api_key
TAVILY_API_KEY=your_tavily_api_key
```

- **NVIDIA API key** — used for the LLM (`openai/gpt-oss-120b` via NVIDIA AI Endpoints)
- **Tavily API key** — used for web search

### Ingest documents

The vector store is pre-populated from three Lilian Weng blog posts on agents, prompt engineering, and adversarial attacks. Run ingestion once to build the Chroma database:

```bash
# Uncomment the Chroma.from_documents block in ingestions.py, then run:
uv run python ingestions.py
```

## Usage

```bash
uv run python main.py
```

The graph also exports a visual diagram of the pipeline to `graph.png` on each run.

## Project structure

```
agentic_rag/
├── main.py                  # Entry point
├── ingestions.py            # Document loading and vector store setup
├── graph/
│   ├── graph.py             # LangGraph workflow definition and edge logic
│   ├── state.py             # GraphState TypedDict
│   ├── consts.py            # Node name constants
│   ├── nodes/
│   │   ├── retrieve.py      # Vector store retrieval
│   │   ├── grade_documents.py
│   │   ├── generate.py
│   │   └── web_search.py    # Tavily web search
│   └── chains/
│       ├── router.py        # Question routing chain
│       ├── retrieval_grader.py
│       ├── hallucination_grader.py
│       ├── answer_grader.py
│       └── generation.py
└── chroma/                  # Persisted vector store (generated)
```
