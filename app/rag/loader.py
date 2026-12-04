from pathlib import Path

from app.config import DOCUMENTS_DIR
from langchain_community.document_loaders import PyPDFLoader


def load_documents(conversation_id: str):
    """
    Load all PDF documents belonging to a specific conversation.

    PDFs are stored under:
        app/documents/<conversation_id>/

    Args:
        conversation_id: ID of the current conversation.

    Returns:
        A list of LangChain Document objects.
    """

    conversation_dir = DOCUMENTS_DIR / conversation_id

    if not conversation_dir.exists():
        raise FileNotFoundError(
            f"No document directory found for conversation "
            f"{conversation_id}"
        )

    pdf_files = list(conversation_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF found for conversation {conversation_id}"
        )

    documents = []

    for pdf in pdf_files:
        loader = PyPDFLoader(str(pdf))
        docs = loader.load()
        documents.extend(docs)

    return documents