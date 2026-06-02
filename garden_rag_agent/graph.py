from typing import TypedDict

from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph

from .config import GardenRagConfig
from .indexing import get_vectorstore
from .prompts import GARDEN_QA_PROMPT


class GardenRagState(TypedDict):
    question: str
    documents: list[Document]
    answer: str


def format_docs(docs: list[Document]) -> str:
    blocks: list[str] = []
    for index, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page", "unknown")
        source = doc.metadata.get("source", "unknown source")
        blocks.append(
            f"[Source {index}: {source}, page {page}]\n{doc.page_content}"
        )
    return "\n\n".join(blocks)


def build_graph(config: GardenRagConfig):
    vectorstore = get_vectorstore(config)
    retriever = vectorstore.as_retriever(search_kwargs={"k": config.top_k})
    llm = ChatOllama(model=config.llm_model, temperature=0)

    def retrieve(state: GardenRagState) -> GardenRagState:
        docs = retriever.invoke(state["question"])
        return {**state, "documents": docs}

    def answer(state: GardenRagState) -> GardenRagState:
        context = format_docs(state["documents"])
        prompt = GARDEN_QA_PROMPT.invoke(
            {"question": state["question"], "context": context}
        )
        response = llm.invoke(prompt)
        return {**state, "answer": response.content}

    workflow = StateGraph(GardenRagState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("answer", answer)
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "answer")
    workflow.add_edge("answer", END)
    return workflow.compile()


def ask(question: str, config: GardenRagConfig) -> str:
    graph = build_graph(config)
    result = graph.invoke({"question": question, "documents": [], "answer": ""})
    return result["answer"]
