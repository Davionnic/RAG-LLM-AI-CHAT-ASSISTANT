"""Conversational RAG chain: history-aware retrieval + grounded answering."""

from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda

from src.ingest import get_vector_store, index_size, list_indexed_sources
from src.llm import get_chat_model

NO_DOCUMENTS_MESSAGE = (
    "No documents are indexed yet. Upload documents in the sidebar or run python -m src.ingest first."
)

NO_SELECTED_DOCUMENTS_MESSAGE = "No selected documents are indexed. Choose an indexed source or switch to all documents."


REPHRASE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the chat history and the latest user question, rewrite the "
            "question as a standalone question that can be understood without "
            "the history. Do NOT answer it; just rephrase it (or return it "
            "unchanged if it is already standalone).",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant that answers questions strictly using "
            "the provided context from the user's documents.\n"
            "- Answer only from the context below. Do not use outside knowledge.\n"
            "- If the context does not contain the answer, say you could not "
            "find it in the documents.\n"
            "- Be concise and cite the source file name(s) you used.\n\n"
            "Context:\n{context}",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)


_chain = None


def build_chain():
    """Build (and cache) the RAG chain."""
    global _chain
    if _chain is None:
        llm = get_chat_model()
        store = get_vector_store()

        def retrieve(inputs):
            # Each invocation gets its own filter; the cached chain never stores
            # a particular user's selection or mutates shared retriever state.
            search_kwargs = {"k": 4}
            source_names = inputs.get("source_names")
            if source_names is not None:
                search_kwargs["filter"] = {"source": {"$in": source_names}}
            retriever = store.as_retriever(search_kwargs=search_kwargs)
            history_aware = create_history_aware_retriever(llm, retriever, REPHRASE_PROMPT)
            return history_aware.invoke(inputs)

        history_aware_retriever = RunnableLambda(retrieve)
        answer_chain = create_stuff_documents_chain(llm, ANSWER_PROMPT)
        _chain = create_retrieval_chain(history_aware_retriever, answer_chain)
    return _chain


def to_messages(history: list[tuple[str, str]]) -> list[BaseMessage]:
    """Convert [(role, content), ...] pairs into LangChain messages."""
    if not isinstance(history, (list, tuple)):
        raise ValueError(
            f"Chat history must be a list or tuple of (role, content) pairs, got {type(history).__name__}"
        )
    messages: list[BaseMessage] = []
    for entry in history:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(
                f"Chat history entries must be (role, content) pairs, got {entry!r}"
            )
        role, content = entry
        if not isinstance(content, str):
            raise ValueError(f"Chat history content must be a string, got {type(content).__name__}")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
        else:
            raise ValueError(f"Unsupported chat history role: {role!r}")
    return messages


def answer(
    question: str,
    chat_history: list[tuple[str, str]] | None = None,
    *,
    source_names: list[str] | None = None,
) -> tuple[str, list[Document]]:
    """Answer from all sources (None) or an explicit list of indexed filenames."""
    cleaned = question.strip() if isinstance(question, str) else ""
    if not cleaned:
        raise ValueError("Question must not be blank.")
    messages = to_messages([] if chat_history is None else chat_history)
    if index_size() == 0:
        return NO_DOCUMENTS_MESSAGE, []
    inputs = {"input": cleaned, "chat_history": messages}
    if source_names is not None:
        if not isinstance(source_names, (list, tuple)) or not all(
            isinstance(name, str) and name for name in source_names
        ):
            raise ValueError("source_names must be a list of indexed filenames.")
        indexed = list_indexed_sources() if source_names else {}
        selected = sorted(set(source_names).intersection(indexed))
        if not selected:
            return NO_SELECTED_DOCUMENTS_MESSAGE, []
        inputs["source_names"] = selected
    chain = build_chain()
    result = chain.invoke(inputs)
    if not isinstance(result, dict):
        return "", []
    raw_answer = result.get("answer", "")
    raw_context = result.get("context", [])
    return (
        raw_answer if isinstance(raw_answer, str) else "",
        list(raw_context) if isinstance(raw_context, (list, tuple)) else [],
    )
