from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from app.memory.documents import get_conversation_documents

@tool
def list_conversation_documents(
    conversation_id: Annotated[str, InjectedState("conversation_id")],
    config: RunnableConfig = None,
) -> str:
    """
    List the PDF documents uploaded to the current conversation.

    Use this tool ONLY when the user explicitly asks about:
    - uploaded PDFs
    - uploaded files
    - PDF names
    - attached documents

    CRITICAL ROUTING RULES:
    - Do NOT use this tool for conversational memory (e.g., "What is my name?", "Who am I?").
    - Do NOT use this tool for general conversation.
    """
    if not conversation_id and config and isinstance(config, dict):
        configurable = config.get("configurable", {})
        conversation_id = configurable.get("conversation_id") or configurable.get("thread_id")

    if not conversation_id:
        return "Document listing error: conversation_id is missing."

    documents = get_conversation_documents(conversation_id)

    print("documents =", documents)

    if not documents:
        return "No documents have been uploaded to this conversation."

    results = []

    for document in documents:
        results.append(
            f"Document ID: {document['document_id']}\n"
            f"Filename: {document['filename']}\n"
            f"Pages: {document['pages']}\n"
            f"Chunks: {document['chunks']}"
        )

    return "\n\n".join(results)


######################
#Previous code
###############""

# from typing import Annotated

# from langchain.tools import ToolRuntime, tool
# from langgraph.prebuilt import InjectedState

# from app.memory.documents import get_conversation_documents

# @tool
# def list_conversation_documents(
#     conversation_id: Annotated[str, InjectedState("conversation_id")],
#     runtime: ToolRuntime | None = None,
# ) -> str:
#     """
#     List the PDF documents uploaded to the current conversation.

#     Use this tool only when the user asks about:
#     - uploaded PDFs
#     - uploaded files
#     - PDF names
#     - attached documents
#     - which documents are available
#     """

#     if runtime is not None:
#         print("========== DOCUMENT TOOL EXECUTED ==========")
#         print("runtime.state =", runtime.state)

#     print("conversation_id =", conversation_id)

#     if not conversation_id and runtime is not None:
#         conversation_id = runtime.state.get("conversation_id")
#         print("fallback conversation_id from runtime.state =", conversation_id)

#     if not conversation_id:
#         return "Document listing error: conversation_id is missing."

#     documents = get_conversation_documents(conversation_id)

#     print("documents =", documents)

#     if not documents:
#         return "No documents have been uploaded to this conversation."

#     results = []

#     for document in documents:
#         results.append(
#             f"Document ID: {document['document_id']}\n"
#             f"Filename: {document['filename']}\n"
#             f"Pages: {document['pages']}\n"
#             f"Chunks: {document['chunks']}"
#         )

#     return "\n\n".join(results)