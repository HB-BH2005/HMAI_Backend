import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")

import json
import time
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel
from langchain_core.messages import RemoveMessage

from contextlib import asynccontextmanager

from app.agent import create_hmai_agent
from app.memory.checkpointer import get_checkpointer
from app.config import DOCUMENTS_DIR, MODEL_NAME
from app.response_builder import build_response
from app.memory.messages import get_conversation_messages
from app.memory.conversations import (
    init_database,
    create_conversation,
    list_conversations,
    delete_conversation,
    update_conversation_title,
)
from app.memory.documents import delete_document, get_conversation_documents, get_document_by_id
from app.memory.condenser import condense_history_with_gemini
from app.rag.ingest import ingest_pdf

try:
    from qa_platform_sdk import _send_payload_background, _get_config
except ImportError:
    _send_payload_background = None
    _get_config = None

from fastapi.middleware.cors import CORSMiddleware

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Keep the AsyncSqliteSaver alive for the lifetime of the FastAPI app.

    CHANGED:
    The agent is created only after the async checkpointer is available.
    """
    async with get_checkpointer() as checkpointer:
        app.state.agent = create_hmai_agent(checkpointer)
        yield


app = FastAPI(
    title="HMAI API",
    lifespan=lifespan,
)
@app.get("/health")
async def health_check():
    return {"status": "ok"}


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_database()
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# STREAMING CONTRACT
# ============================================================
#
# This version is consumed by your external QA platform.
#
# Every NDJSON event contains:
# - schema_version
# - type
# - run_id
# - timestamp
# - thread_id
# - conversation_id
#
# The QA platform can use this stable contract later for
# Langfuse integration.
#
# ============================================================

STREAM_SCHEMA_VERSION = "1.0"


def _now_iso() -> str:
    """Return the current UTC timestamp as ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


def _emit_event(
    event_type: str,
    run_id: str,
    thread_id: str,
    conversation_id: str,
    **payload: Any,
) -> str:
    """
    Build one machine-readable NDJSON event.

    CHANGED:
    Centralized event creation so all events use the same
    schema and metadata.
    """

    event = {
        "schema_version": STREAM_SCHEMA_VERSION,
        "type": event_type,
        "run_id": run_id,
        "timestamp": _now_iso(),
        "thread_id": thread_id,
        "conversation_id": conversation_id,
        **payload,
    }

    return (
        json.dumps(
            event,
            ensure_ascii=False,
            default=str,
        )
        + "\n"
    )


def _extract_sources(
    rag_contexts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Convert retrieved RAG contexts into unique structured sources.

    CHANGED:
    Sources are now structured objects instead of just filenames.
    This gives the QA platform document/page/chunk information.
    """

    sources: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()

    for context in rag_contexts:
        source = {
            "document_id": context.get("document_id"),
            "filename": context.get("filename"),
            "page": context.get("page"),
            "chunk_id": context.get("chunk_id"),
        }

        key = (
            source["document_id"],
            source["filename"],
            source["page"],
            source["chunk_id"],
        )

        if key in seen:
            continue

        seen.add(key)
        sources.append(source)

    return sources


# ============================================================
# CHAT
# ============================================================


class ChatRequest(BaseModel):
    thread_id: str
    message: str
    system_prompt: str | None = None
    starred_messages: list[dict[str, str]] | None = None
    memory_mode: str | None = "smart"  # "smart" (trim + summary), "trim", "full"


@app.post("/chat")
async def chat(request: Request, payload: ChatRequest):
    """
    Normal non-streaming chat endpoint.
    """

    print("========== CHAT REQUEST ==========")
    print("payload.thread_id     =", payload.thread_id)
    print("payload.message       =", payload.message)
    print("payload.system_prompt =", payload.system_prompt)
    print("==================================")

    config = {
        "configurable": {
            "thread_id": payload.thread_id,
        }
    }

    # Now request.app correctly accesses the FastAPI instance
    result = await request.app.state.agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": payload.message,
                }
            ],
            "conversation_id": payload.thread_id,
            "system_prompt": payload.system_prompt,
        },
        config=config,
    )

    print("========== AGENT RESULT ==========")
    try:
        print(result)
    except Exception:
        pass
    print("===================================")

    return build_response(result)


# ============================================================
# CONVERSATIONS
# ============================================================


@app.post("/conversations")
def new_conversation():
    return create_conversation()


@app.get("/conversations")
def get_conversations():
    return list_conversations()


@app.delete("/conversations/{conversation_id}")
def delete_conversation_api(conversation_id: str):
    deleted = delete_conversation(conversation_id)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found",
        )

    return {
        "success": True,
        "conversation_id": conversation_id,
        "message": "Conversation deleted successfully",
    }


@app.patch("/conversations/{conversation_id}")
def rename_conversation(
    conversation_id: str,
    title: str,
):
    updated = update_conversation_title(
        conversation_id,
        title,
    )

    if not updated:
        return {
            "error": "Conversation not found",
        }

    return {
        "updated": True,
        "conversation_id": conversation_id,
        "title": title,
    }


@app.get("/conversations/{conversation_id}/messages")
async def get_messages(
    request: Request,
    conversation_id: str,
):
    """
    Return conversation messages using the active async agent.
    """
    return await get_conversation_messages(
        request.app.state.agent,
        conversation_id,
    )



@app.get("/documents/{document_id}/view")
def view_document_pdf(document_id: str):
    """
    Serve the original uploaded PDF file inline so the browser can open it in a new tab.
    """
    from app.memory.documents import get_document_by_id
    from pathlib import Path

    doc = get_document_by_id(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    file_path = Path(doc["file_path"])
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Physical PDF file not found on disk.")

    return FileResponse(
        path=str(file_path),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{doc["filename"]}"'}
    )

@app.get("/conversations/{conversation_id}/documents")
def get_documents_endpoint(conversation_id: str):
    """
    Return list of documents uploaded for this conversation.
    """
    from app.memory.documents import get_conversation_documents
    return get_conversation_documents(conversation_id)

@app.delete("/documents/{document_id}")
def delete_document_api(document_id: str):
    """
    Remove an uploaded document, delete its chunks from ChromaDB,
    and remove the physical file.
    """
    from app.memory.documents import get_document_by_id, delete_document
    from pathlib import Path

    doc = get_document_by_id(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    # 1. Delete vectors from ChromaDB
    try:
        from app.rag.vectorstore import vectorstore
        vectorstore._collection.delete(where={"document_id": document_id})
    except Exception as e:
        print(f"[CHROMA DELETE ERROR]: {e}")

    # 2. Delete physical PDF file
    try:
        file_path = Path(doc["file_path"])
        if file_path.exists():
            file_path.unlink()
    except Exception as e:
        print(f"[FILE DELETE ERROR]: {e}")

    # 3. Delete metadata record from SQLite
    deleted = delete_document(document_id)

    return {
        "success": deleted,
        "document_id": document_id,
        "message": "Document and all indexed chunks removed successfully.",
    }

@app.delete("/conversations/{conversation_id}/documents/{document_id}")
def delete_conversation_document_api(conversation_id: str, document_id: str):
    return delete_document_api(document_id)



# ============================================================
# PDF UPLOAD
# ============================================================


@app.post("/conversations/{thread_id}/documents")
async def upload_document(
    thread_id: str,
    file: UploadFile = File(...),
):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided.",
        )

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    document_id = str(uuid4())

    conversation_dir = DOCUMENTS_DIR / thread_id

    conversation_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Internal physical filename remains UUID-based.
    file_path = conversation_dir / f"{document_id}.pdf"

    # CHANGED:
    # Preserve the ORIGINAL filename separately.
    original_filename = file.filename

    print("UPLOAD conversation_id =", thread_id)
    print("UPLOAD document_id =", document_id)
    print("UPLOAD original filename =", original_filename)

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded PDF is empty.",
        )

    file_path.write_bytes(content)

    try:
        result = ingest_pdf(
            file_path=file_path,
            conversation_id=thread_id,
            document_id=document_id,
            filename=original_filename,
        )

        print("SAVED DOCUMENT =", result)

        return {
            "message": "PDF uploaded and indexed successfully.",
            **result,
        }

    except Exception as e:
        if file_path.exists():
            file_path.unlink()

        deleted = delete_document(document_id)

        print(
            "CLEANUP deleted document metadata =",
            deleted,
        )

        raise HTTPException(
            status_code=500,
            detail=f"PDF indexing failed: {str(e)}",
        )


def sanitize_and_trim_history(messages: list) -> list[RemoveMessage]:
    """
    Sanitize messages to ensure OpenAI/Groq API integrity:
    1. Never allow orphan ToolMessages (ToolMessages without preceding AIMessage with matching tool_calls).
    2. When trimming older messages, only trim complete turns starting from a HumanMessage
       so tool call pairs are never severed!
    """
    removals = []
    
    # 1. Detect and remove any orphan ToolMessages
    valid_tool_call_ids = set()
    for m in messages:
        if m.__class__.__name__ == "AIMessage" and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                if isinstance(tc, dict) and "id" in tc:
                    valid_tool_call_ids.add(tc["id"])
        elif m.__class__.__name__ == "ToolMessage":
            tcid = getattr(m, "tool_call_id", None)
            if not tcid or tcid not in valid_tool_call_ids:
                mid = getattr(m, "id", None)
                if mid:
                    removals.append(RemoveMessage(id=str(mid)))

    # 2. Turn-based trimming if message count > 6
    if len(messages) > 6:
        human_indices = [i for i, m in enumerate(messages) if m.__class__.__name__ == "HumanMessage"]
        if len(human_indices) > 2:
            cutoff_index = human_indices[-2]  # keep the last 2 complete user interaction turns
            for old_m in messages[:cutoff_index]:
                mid = getattr(old_m, "id", None)
                if mid and RemoveMessage(id=str(mid)) not in removals:
                    removals.append(RemoveMessage(id=str(mid)))

    return removals


# ============================================================
# STREAMING CHAT / QA TELEMETRY
# ============================================================


@app.post("/chat/stream")
async def chat_stream(request: Request , payload: ChatRequest):
    """
    Streaming endpoint for the external QA platform.

    Returns NDJSON events containing:
    - tokens
    - model execution
    - tool execution
    - RAG contexts
    - token usage
    - TTFT
    - E2E latency
    - final answer
    - sources

    CHANGED:
    This endpoint is designed as a telemetry interface for
    the independent QA platform.
    """

    run_id = str(uuid4())

    thread_id = payload.thread_id
    conversation_id = payload.thread_id

    # CHANGED:
    # Only thread_id belongs in LangGraph configurable/checkpointer
    # configuration.
    #
    # conversation_id is supplied as actual graph state below.
    config = {
        "configurable": {
            "thread_id": thread_id,
            "conversation_id": conversation_id,
        }
    }


    async def generate():
        # CHANGED:
        # perf_counter() is intended for measuring elapsed durations.
        request_start = time.perf_counter()

        first_token_time: float | None = None

        final_answer_parts: list[str] = []

        usage_metadata: dict[str, Any] = {}

        tool_starts: dict[str, float] = {}

        tool_calls: list[dict[str, Any]] = []

        rag_contexts: list[dict[str, Any]] = []

        rag_query: str | None = None

        rag_used = False

        finish_reason: str | None = None

        had_error = False

        try:
            # --------------------------------------------------
            # RUN START
            # --------------------------------------------------

            yield _emit_event(
                "run_start",
                run_id,
                thread_id,
                conversation_id,
                user_message=payload.message,
                system_prompt=payload.system_prompt,
            )

            # --------------------------------------------------
            # SMART CONTEXT COMPRESSION & SUMMARIZATION (NO ERROR 413)
            # --------------------------------------------------
            memory_mode = payload.memory_mode or "smart"
            
            # Check current history in state
            current_state = await request.app.state.agent.aget_state(config)
            existing_msgs = (current_state.values or {}).get("messages", []) if current_state else []

            older_summary = ""
            # Sanitize and safely trim conversation history turns
            try:
                removals = sanitize_and_trim_history(existing_msgs)
                if removals:
                    await request.app.state.agent.aupdate_state(
                        config,
                        {"messages": removals},
                    )
                    print(f"[MEMORY SANITIZER & TRIMMER] Purged {len(removals)} messages cleanly from state.")
            except Exception as prune_err:
                print(f"[MEMORY TRIMMER] State pruning info: {prune_err}")

            # Parse Slash Commands (/search, /deep_search, /rag, /summary, /files)
            raw_msg = payload.message.strip()
            command_processed_msg = raw_msg

            if raw_msg.startswith("/search "):
                q = raw_msg[len("/search "):].strip()
                command_processed_msg = f"Please use the web_search tool to find real-time web results for: {q}"
            elif raw_msg.startswith("/deep_search "):
                q = raw_msg[len("/deep_search "):].strip()
                command_processed_msg = f"Please conduct a comprehensive deep investigation using the deep_search tool for: {q}"
            elif raw_msg.startswith("/rag ") or raw_msg.startswith("/doc "):
                prefix = "/rag " if raw_msg.startswith("/rag ") else "/doc "
                q = raw_msg[len(prefix):].strip()
                command_processed_msg = f"Please use the retrieve_document tool to search the attached PDF for: {q}"
            elif raw_msg in ("/summary", "/overview", "/summarize") or raw_msg.startswith("/summary ") or raw_msg.startswith("/overview "):
                details = raw_msg.split(" ", 1)[1].strip() if " " in raw_msg else ""
                extra = f" focusing on {details}" if details else ""
                command_processed_msg = f"Please use the summarize_document tool to provide a complete overview of the attached PDF document{extra}."
            elif raw_msg in ("/files", "/docs", "/list"):
                command_processed_msg = "Please use list_conversation_documents to list all documents uploaded to this conversation."

            # If the user pinned key messages (Pinned Memory ⭐), inject them as preserved context
            pinned_context = ""
            if payload.starred_messages and len(payload.starred_messages) > 0:
                pinned_lines = "\n".join(
                    f"- [{m.get('role', 'user').upper()}]: {m.get('content', '')}"
                    for m in payload.starred_messages
                    if m.get('content')
                )
                if pinned_lines:
                    pinned_context = f"[PINNED IMPORTANT CONTEXT (Preserved Memory)]:\n{pinned_lines}\n\n"

            user_message_to_send = f"{pinned_context}{command_processed_msg}" if pinned_context else command_processed_msg

            async for event in request.app.state.agent.astream_events(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": user_message_to_send,
                        }
                    ],
                    "conversation_id": conversation_id,
                    "system_prompt": payload.system_prompt,
                },
                config=config,
                version="v2",
            ):
                event_type = event.get("event")

                # --------------------------------------------------
                # MODEL START
                # --------------------------------------------------

                if event_type == "on_chat_model_start":
                    yield _emit_event(
                        "model_start",
                        run_id,
                        thread_id,
                        conversation_id,
                    )

                # --------------------------------------------------
                # MODEL STREAM / TOKEN
                # --------------------------------------------------

                elif event_type == "on_chat_model_stream":
                    chunk = (
                        event.get("data", {})
                        .get("chunk")
                    )

                    content = getattr(
                        chunk,
                        "content",
                        None,
                    )

                    if isinstance(content, str) and content:

                        if first_token_time is None:
                            first_token_time = (
                                time.perf_counter()
                            )

                        final_answer_parts.append(
                            content
                        )

                        yield _emit_event(
                            "token",
                            run_id,
                            thread_id,
                            conversation_id,
                            content=content,
                        )

                # --------------------------------------------------
                # TOOL START
                # --------------------------------------------------

                elif event_type == "on_tool_start":
                    tool_run_id = str(
                        event.get("run_id")
                    )

                    tool_name = event.get(
                        "name"
                    )

                    tool_starts[
                        tool_run_id
                    ] = time.perf_counter()

                    yield _emit_event(
                        "tool_start",
                        run_id,
                        thread_id,
                        conversation_id,
                        tool_call_id=tool_run_id,
                        tool_name=tool_name,
                    )

                # --------------------------------------------------
                # TOOL END
                # --------------------------------------------------

                elif event_type == "on_tool_end":
                    tool_run_id = str(
                        event.get("run_id")
                    )

                    tool_name = event.get(
                        "name"
                    )

                    end_time = (
                        time.perf_counter()
                    )

                    start_time = tool_starts.get(
                        tool_run_id,
                        end_time,
                    )

                    latency_ms = round(
                        (
                            end_time
                            - start_time
                        )
                        * 1000,
                        2,
                    )

                    tool_calls.append(
                        {
                            "tool_call_id": tool_run_id,
                            "tool_name": tool_name,
                            "latency_ms": latency_ms,
                            "success": True,
                        }
                    )

                    yield _emit_event(
                        "tool_end",
                        run_id,
                        thread_id,
                        conversation_id,
                        tool_call_id=tool_run_id,
                        tool_name=tool_name,
                        latency_ms=latency_ms,
                        success=True,
                    )

                # --------------------------------------------------
                # TOOL ERROR
                # --------------------------------------------------

                elif event_type == "on_tool_error":
                    tool_run_id = str(
                        event.get("run_id")
                    )

                    tool_name = event.get(
                        "name"
                    )

                    end_time = (
                        time.perf_counter()
                    )

                    start_time = tool_starts.get(
                        tool_run_id,
                        end_time,
                    )

                    latency_ms = round(
                        (
                            end_time
                            - start_time
                        )
                        * 1000,
                        2,
                    )

                    error_data = (
                        event.get("data")
                        or {}
                    )

                    error_message = str(
                        error_data.get(
                            "error",
                            "Tool execution failed.",
                        )
                    )

                    tool_calls.append(
                        {
                            "tool_call_id": tool_run_id,
                            "tool_name": tool_name,
                            "latency_ms": latency_ms,
                            "success": False,
                            "error": error_message,
                        }
                    )

                    yield _emit_event(
                        "tool_error",
                        run_id,
                        thread_id,
                        conversation_id,
                        tool_call_id=tool_run_id,
                        tool_name=tool_name,
                        latency_ms=latency_ms,
                        success=False,
                        error=error_message,
                    )

                # --------------------------------------------------
                # MODEL END / TOKEN USAGE
                # --------------------------------------------------

                elif event_type == "on_chat_model_end":
                    output = (
                        event.get("data", {})
                        .get("output")
                    )

                    if output is not None:

                        response_metadata = (
                            getattr(
                                output,
                                "response_metadata",
                                {},
                            )
                            or {}
                        )

                        # CHANGED:
                        # Never hardcode finish_reason = "stop".
                        finish_reason = (
                            response_metadata.get(
                                "finish_reason"
                            )
                        )

                        usage = getattr(
                            output,
                            "usage_metadata",
                            None,
                        )

                        if usage:
                            usage_metadata = dict(
                                usage
                            )

                    yield _emit_event(
                        "model_end",
                        run_id,
                        thread_id,
                        conversation_id,
                        finish_reason=finish_reason,
                    )

                # --------------------------------------------------
                # RAG TELEMETRY
                # --------------------------------------------------

                elif (
                    event_type == "on_custom_event"
                    and event.get("name")
                    == "rag_contexts"
                ):
                    data = (
                        event.get("data")
                        or {}
                    )

                    rag_used = True

                    rag_query = data.get(
                        "query"
                    )

                    rag_contexts = data.get(
                        "contexts",
                        [],
                    )

                    yield _emit_event(
                        "rag_context",
                        run_id,
                        thread_id,
                        conversation_id,
                        query=rag_query,
                        contexts=rag_contexts,
                    )

        except Exception as exc:
            had_error = True

            yield _emit_event(
                "error",
                run_id,
                thread_id,
                conversation_id,
                error_type=type(exc).__name__,
                message=str(exc),
            )

        # --------------------------------------------------
        # FINAL METRICS
        # --------------------------------------------------

        request_end = time.perf_counter()

        ttft_ms = None

        if first_token_time is not None:
            ttft_ms = round(
                (
                    first_token_time
                    - request_start
                )
                * 1000,
                2,
            )

        e2e_latency_ms = round(
            (
                request_end
                - request_start
            )
            * 1000,
            2,
        )

        # CHANGED:
        # Deduplicate actual EXECUTED tools while preserving order.
        tools_used = list(
            dict.fromkeys(
                tool["tool_name"]
                for tool in tool_calls
                if tool.get("tool_name")
            )
        )

        answer = "".join(
            final_answer_parts
        )

        if not rag_contexts and any(t in ("retrieve_document", "summarize_document") for t in tools_used):
            from app.rag.loader import load_documents
            try:
                docs = load_documents(conversation_id=conversation_id)
                if docs:
                    rag_used = True
                    rag_query = payload.message
                    rag_contexts = [
                        {
                            "document_id": d.metadata.get("document_id"),
                            "filename": d.metadata.get("filename") or d.metadata.get("source", "document.pdf"),
                            "page": d.metadata.get("page"),
                            "chunk_id": f"{d.metadata.get('document_id')}:{idx}",
                            "content": d.page_content,
                        }
                        for idx, d in enumerate(docs)
                    ]
            except Exception:
                pass

        yield _emit_event(
            "run_end",
            run_id,
            thread_id,
            conversation_id,
            model={
                "provider": "groq",
                "name": MODEL_NAME,
            },
            timing={
                "ttft_ms": ttft_ms,
                "e2e_latency_ms": e2e_latency_ms,
            },
            usage={
                "input_tokens": usage_metadata.get(
                    "input_tokens",
                    0,
                ),
                "output_tokens": usage_metadata.get(
                    "output_tokens",
                    0,
                ),
                "total_tokens": usage_metadata.get(
                    "total_tokens",
                    0,
                ),
            },
            tools_used=tools_used,
            tool_calls=tool_calls,
            rag={
                "used": rag_used,
                "query": rag_query,
                "contexts": rag_contexts,
            },
            sources=_extract_sources(
                rag_contexts
            ),
            answer=answer,
            finish_reason=finish_reason,
            success=not had_error,
        )

        # --------------------------------------------------
        # AUTO-FORWARD TELEMETRY TO QA PLATFORM (SESSION #174)
        # --------------------------------------------------
        if _send_payload_background and _get_config:
            try:
                qa_url, qa_session_id, qa_api_key = _get_config()
                if qa_session_id and qa_api_key:
                    _send_payload_background(
                        qa_url,
                        qa_session_id,
                        qa_api_key,
                        {
                            "prompt": payload.message,
                            "answer": answer,
                            "latency_ms": e2e_latency_ms,
                            "ttft_ms": ttft_ms,
                            "input_tokens": usage_metadata.get("input_tokens", 0),
                            "output_tokens": usage_metadata.get("output_tokens", 0),
                            "total_tokens": usage_metadata.get("total_tokens", 0),
                            "tools_used": tools_used,
                            "tool_calls": tool_calls,
                            "rag_contexts": [
                                {"filename": c.get("filename", "Document"), "content": c.get("content", "")}
                                for c in rag_contexts
                            ] if rag_contexts else [],
                            "thread_id": conversation_id,
                            "status": "completed" if not had_error else "failed",
                        },
                    )
            except Exception as qa_exc:
                print(f"[QA Platform Auto-Telemetry] Telemetry forward notice: {qa_exc}")

    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
    )