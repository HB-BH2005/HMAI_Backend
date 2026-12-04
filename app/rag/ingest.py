from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.vectorstore import vectorstore
from app.memory.documents import (
    save_document,
    get_conversation_documents,
    update_document_chunks,
)


def ingest_pdf(
    file_path,
    conversation_id,
    document_id,
    filename,
):
    """
    Fast upload: verify PDF readability, count pages, and save metadata in SQLite.
    Chunks and vector embeddings are NOT computed at upload time (Smart Lazy Indexing).
    This makes document upload instantaneous (<100ms)!
    """
    loader = PyPDFLoader(str(file_path))
    documents = loader.load()

    print(f"[FAST UPLOAD] PDF: {file_path}")
    print(f"[FAST UPLOAD] Pages loaded: {len(documents)}")

    # 1. Split documents into chunks for RAG
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["conversation_id"] = conversation_id
        chunk.metadata["document_id"] = document_id
        chunk.metadata["filename"] = filename
        chunk.metadata["source"] = filename
        chunk.metadata["chunk_id"] = f"{document_id}:{index}"

    if chunks:
        vectorstore.add_documents(chunks)
        print(f"[IMMEDIATE INDEXING] Successfully indexed {len(chunks)} chunks for {filename} into ChromaDB!")

    # 2. Save document metadata with chunk count
    document = save_document(
        document_id=document_id,
        conversation_id=conversation_id,
        filename=filename,
        file_path=str(file_path),
        pages=len(documents),
        chunks=len(chunks),
    )

    return document


def ensure_document_chunks_indexed(conversation_id: str):
    """
    Lazy RAG Indexer:
    If any uploaded document in this conversation has not been chunked into ChromaDB yet,
    perform the chunking and embedding generation on-demand before running RAG retrieval.
    """
    docs = get_conversation_documents(conversation_id)
    if not docs:
        return

    for doc in docs:
        if doc.get("chunks", 0) == 0:
            doc_id = doc["document_id"]
            file_path = doc["file_path"]
            filename = doc["filename"]

            print(f"[LAZY RAG INDEXER] Generating chunks on-demand for: {filename}...")
            loader = PyPDFLoader(str(file_path))
            pages = loader.load()
            if not pages:
                continue

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=150,
            )
            chunks = splitter.split_documents(pages)

            for index, chunk in enumerate(chunks):
                chunk.metadata["conversation_id"] = conversation_id
                chunk.metadata["document_id"] = doc_id
                chunk.metadata["filename"] = filename
                chunk.metadata["source"] = filename
                chunk.metadata["chunk_id"] = f"{doc_id}:{index}"

            vectorstore.add_documents(chunks)
            update_document_chunks(doc_id, len(chunks))
            print(f"[LAZY RAG INDEXER] Successfully indexed {len(chunks)} chunks for {filename} into ChromaDB!")
