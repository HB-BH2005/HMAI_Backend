import json
import urllib.request
from typing import Annotated

from langchain_core.callbacks import dispatch_custom_event
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from app.rag.loader import load_documents
from app.models.llm import llm
from app.config import GEMINI_API_KEY


def _summarize_with_gemini(prompt: str, api_key: str) -> str:
    """
    Call Gemini Flash via direct Google API to handle massive PDF contexts
    with up to 1,000,000 tokens quota, bypassing Groq 8000 TPM limit.
    """
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash:generateContent?key={api_key}"
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}]
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        return res["candidates"][0]["content"]["parts"][0]["text"]


@tool
def summarize_document(
    query: str,
    conversation_id: Annotated[str, InjectedState("conversation_id")],
    config: RunnableConfig = None,
) -> str:
    """
    Summarize the uploaded document for the current conversation.

    Use this tool ONLY when the user explicitly asks for a broad summary, overview, or main topics of the PDF.

    CRITICAL ROUTING RULES:
    - Do NOT use this tool for conversational memory (e.g., "What is my name?").
    - Do NOT use this tool for general knowledge.
    - Do NOT use this tool for specific factual lookups (use retrieve_document instead).
    """

    try:
        documents = load_documents(
            conversation_id=conversation_id
        )

        if not documents:
            return "No documents were found in this conversation."

        text = "\n\n".join(
            f"Page {doc.metadata.get('page', 'Unknown')}:\n"
            f"{doc.page_content}"
            for doc in documents
        )

        raw_contexts = [
            {
                "document_id": doc.metadata.get("document_id"),
                "filename": doc.metadata.get("filename") or doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page"),
                "chunk_id": f"{doc.metadata.get('document_id')}:{idx}",
                "content": doc.page_content,
            }
            for idx, doc in enumerate(documents)
        ]
        dispatch_custom_event(
            "rag_contexts",
            {
                "query": query,
                "contexts": raw_contexts,
            },
            config=config,
        )

        prompt = f"""Summarize the following PDF.

User request:
{query}

PDF content:
{text}

Provide:
1. A concise overview
2. The main topics
3. The most important points

Do not invent information that is not present in the PDF.
"""

        # If Gemini key is available, use Gemini Flash (huge 1M token context, no 413 error)
        if GEMINI_API_KEY:
            print("[GEMINI 3.6 FLASH] Ingesting full document for summarization...")
            result = _summarize_with_gemini(prompt, GEMINI_API_KEY)
            print("[GEMINI 3.6 FLASH] Summary completed successfully!")
            return result

        # Fallback to Groq with safety truncation
        safe_text = text[:15000]
        fallback_prompt = f"""Summarize the following PDF.

User request:
{query}

PDF content:
{safe_text}

Provide:
1. A concise overview
2. The main topics
3. The most important points
"""
        response = llm.invoke(fallback_prompt)
        return response.content

    except Exception as e:
        return f"Document summarization error: {str(e)}"