# garden-rag-agent

A small Python library for querying gardening PDFs with RAG.

It uses:

- LangChain for loading PDFs, chunking, embeddings, vector store retrieval, and prompt composition
- LangGraph for the ask/retrieve/answer workflow
- Ollama for local Llama-family models
- LangSmith for optional tracing and observability
- Chroma for local vector storage

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
```

Install Ollama and pull models:

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

Optional LangSmith tracing:

```bash
$env:LANGSMITH_TRACING="true"
$env:LANGSMITH_API_KEY="your_api_key_here"
$env:LANGSMITH_PROJECT="rag-knowledge-garden"
```

## Usage

Index a PDF:

```bash
garden-rag ingest path/to/gardening.pdf --collection pnw_gardening
```

Ask a question:

```bash
garden-rag ask "When should I water tomatoes in hot weather?" --collection pnw_gardening
```
