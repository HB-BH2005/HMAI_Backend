from typing import Annotated

from langchain_core.callbacks import dispatch_custom_event
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from app.rag.vectorstore import vectorstore
from app.rag.ingest import ensure_document_chunks_indexed


@tool
def retrieve_document(
    query: str,
    conversation_id: Annotated[
        str,
        InjectedState("conversation_id"),
    ],
    config: RunnableConfig = None,
) -> str:
    """
    Search uploaded PDF documents.

    Use this tool ONLY for specific factual questions
    about information contained in uploaded documents.

    Do NOT use for:
    - conversational memory
    - "What is my name?"
    - "Who am I?"
    - general knowledge
    - "What is machine learning?"
    - full-document summaries
    """

    try:
        if not conversation_id and config and isinstance(config, dict):
            configurable = config.get("configurable", {})
            conversation_id = configurable.get("conversation_id") or configurable.get("thread_id")

        if not conversation_id:
            return "No conversation context provided to locate uploaded documents."

        # Smart Lazy Indexing: Ensure vector chunks are generated in ChromaDB if not already indexed
        ensure_document_chunks_indexed(conversation_id)

        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 5,
                "filter": {
                    "conversation_id": conversation_id,
                },
            },
        )

        docs = retriever.invoke(query)

        if not docs:
            return (
                "No relevant information was found "
                "in the uploaded documents."
            )

        results: list[str] = []
        raw_contexts: list[dict] = []

        for index, doc in enumerate(docs, start=1):
            metadata = doc.metadata or {}

            # CHANGED:
            # Keep richer metadata for the external QA platform.
            document_id = metadata.get(
                "document_id"
            )

            filename = metadata.get(
                "filename"
            )

            if not filename:
                filename = metadata.get(
                    "source",
                    "Unknown",
                )

            page = metadata.get(
                "page"
            )

            chunk_id = metadata.get(
                "chunk_id"
            )

            raw_contexts.append(
                {
                    "document_id": document_id,
                    "filename": filename,
                    "page": page,
                    "chunk_id": chunk_id,
                    "content": doc.page_content,
                }
            )

            results.append(
                f"[Document {index}]\n"
                f"Filename: {filename}\n"
                f"Page: {page}\n"
                f"{doc.page_content}"
            )

        # CHANGED:
        # This event is consumed by /chat/stream.
        # It gives the external QA platform the exact contexts
        # returned by the retriever.
        dispatch_custom_event(
            "rag_contexts",
            {
                "query": query,
                "contexts": raw_contexts,
            },
            config=config,
        )

        return "\n\n".join(results)

    except Exception as exc:
        return f"Retrieval error: {str(exc)}"