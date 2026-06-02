from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

from .config import GardenRagConfig
from .graph import ask as ask_question
from .indexing import ingest_pdf

load_dotenv()
app = typer.Typer(help="RAG over gardening PDFs using LangChain, LangGraph, Ollama, and LangSmith.")
console = Console()


def make_config(
    collection: str,
    persist_dir: str,
    llm_model: str,
    embedding_model: str,
    top_k: int,
) -> GardenRagConfig:
    return GardenRagConfig(
        collection_name=collection,
        persist_dir=Path(persist_dir),
        llm_model=llm_model,
        embedding_model=embedding_model,
        top_k=top_k,
    )


@app.command()
def ingest(
    pdf: Path,
    collection: str = "garden_docs",
    persist_dir: str = ".garden_rag_chroma",
    llm_model: str = "llama3.1",
    embedding_model: str = "nomic-embed-text",
    top_k: int = 4,
):
    """Load and index a gardening PDF."""
    config = make_config(collection, persist_dir, llm_model, embedding_model, top_k)
    count = ingest_pdf(pdf, config)
    console.print(Panel(f"Indexed {count} chunks into collection '{collection}'."))


@app.command()
def ask(
    question: str,
    collection: str = "garden_docs",
    persist_dir: str = ".garden_rag_chroma",
    llm_model: str = "llama3.1",
    embedding_model: str = "nomic-embed-text",
    top_k: int = 4,
):
    """Ask a grounded gardening question."""
    config = make_config(collection, persist_dir, llm_model, embedding_model, top_k)
    answer = ask_question(question, config)
    console.print(Panel(answer, title="Garden RAG Answer"))


if __name__ == "__main__":
    app()
