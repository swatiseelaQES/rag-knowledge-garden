from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GardenRagConfig:
    """Runtime configuration for the gardening RAG library."""

    persist_dir: Path = Path(".garden_rag_chroma")
    collection_name: str = "garden_docs"
    llm_model: str = "llama3.1"
    embedding_model: str = "nomic-embed-text"
    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 4
