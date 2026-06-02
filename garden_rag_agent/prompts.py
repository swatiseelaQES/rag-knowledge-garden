from langchain_core.prompts import ChatPromptTemplate

GARDEN_QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a careful gardening assistant. Answer only from the provided context. "
            "If the context is insufficient, say what is missing. "
            "Prefer practical advice, but do not invent plant, pesticide, fertilizer, or safety guidance. "
            "When possible, mention the source page numbers used.",
        ),
        (
            "human",
            "Question:\n{question}\n\nContext:\n{context}\n\nAnswer with:\n"
            "1. Direct answer\n2. Practical steps\n3. Source notes",
        ),
    ]
)
