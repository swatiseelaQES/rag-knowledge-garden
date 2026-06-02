from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import GardenRagConfig


def load_pdf(pdf_path: str | Path) -> list[Document]:
    """Load a PDF into LangChain Document objects."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got: {path.suffix}")

    loader = PyPDFLoader(str(path))
    docs = loader.load()
    for doc in docs:
        doc.metadata["source"] = str(path)
    return docs


def split_documents(docs: list[Document], config: GardenRagConfig) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def get_embeddings(config: GardenRagConfig) -> OllamaEmbeddings:
    return OllamaEmbeddings(model=config.embedding_model)


def get_vectorstore(config: GardenRagConfig) -> Chroma:
    return Chroma(
        collection_name=config.collection_name,
        persist_directory=str(config.persist_dir),
        embedding_function=get_embeddings(config),
    )


def ingest_pdf(pdf_path: str | Path, config: GardenRagConfig) -> int:
    """Ingest a gardening PDF into the local Chroma vector store."""
    docs = load_pdf(pdf_path)
    chunks = split_documents(docs, config)
    vectorstore = get_vectorstore(config)
    vectorstore.add_documents(chunks)
    return len(chunks)
