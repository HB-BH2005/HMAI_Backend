"""
QA Platform Python SDK
======================
Universal telemetry and evaluation SDK for AI Agents (LangGraph, CrewAI, AutoGen, LlamaIndex, Custom Python).

Setup:
------
Add the following to your .env file:
    QA_PLATFORM_URL=http://localhost:8000
    QA_SESSION_ID=174
    QA_SESSION_KEY=qask_K3blnirfVKHfuKS5erH7K83b1WI2CpvBsCIA4wLMRe4

Usage:
------
1. LangGraph / LangChain:
    from qa_platform_sdk import QaPlatformCallback

    app.invoke(input, config={"callbacks": [QaPlatformCallback()]})

2. Any Custom Agent / Function (Decorator):
    from qa_platform_sdk import observe_qa

    @observe_qa
    def my_agent(prompt: str):
        return "response from agent"

3. Context Manager:
    from qa_platform_sdk import qa_trace

    with qa_trace(prompt="What is X?") as t:
        answer = agent_run()
        t.set_output(answer)
"""

import functools
import inspect
import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence
import urllib.request
import urllib.error

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _get_config(
    base_url: Optional[str] = None,
    session_id: Optional[int] = None,
    api_key: Optional[str] = None,
) -> tuple[str, Optional[int], Optional[str]]:
    url = (base_url or os.getenv("QA_PLATFORM_URL") or "http://localhost:8000").rstrip("/")
    s_id = session_id
    if s_id is None and os.getenv("QA_SESSION_ID"):
        try:
            s_id = int(os.getenv("QA_SESSION_ID"))
        except ValueError:
            pass
    key = api_key or os.getenv("QA_SESSION_KEY") or os.getenv("QA_INGEST_KEY")
    return url, s_id, key


def _send_payload_background(url: str, session_id: int, api_key: str, payload: dict):
    def _worker():
        try:
            endpoint = f"{url}/api/qa/sessions/{session_id}/ingest"
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                endpoint,
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "X-QA-Session-Key": api_key,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                pass
        except Exception as exc:
            print(f"[QA Platform SDK] Warning: Failed to send telemetry: {exc}")

    t = threading.Thread(target=_worker, daemon=True)
    t.start()


class QaTrace:
    """Manual context manager for logging agent runs."""

    def __init__(
        self,
        prompt: str = "",
        session_id: Optional[int] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        thread_id: Optional[str] = None,
    ):
        self.url, self.session_id, self.api_key = _get_config(base_url, session_id, api_key)
        self.prompt = prompt
        self.output = ""
        self.start_time = 0.0
        self.ttft_ms = None
        self.latency_ms = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.tools_used: List[str] = []
        self.tool_calls: List[dict] = []
        self.rag_contexts: List[dict] = []
        self.trace_url = None
        self.thread_id = thread_id
        self.status = "completed"
        self.error_message = None

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.latency_ms = round((time.perf_counter() - self.start_time) * 1000, 2)
        if exc_val is not None:
            self.status = "failed"
            self.error_message = str(exc_val)
        self.flush()

    async def __aenter__(self):
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return self.__exit__(exc_type, exc_val, exc_tb)

    def set_output(self, output: Any):
        if isinstance(output, str):
            self.output = output
        elif isinstance(output, dict):
            self.output = output.get("output") or output.get("answer") or str(output)
        else:
            self.output = str(output)

    def log_tool(self, name: str, latency_ms: float = 0.0, success: bool = True):
        if name not in self.tools_used:
            self.tools_used.append(name)
        self.tool_calls.append({
            "tool_name": name,
            "latency_ms": latency_ms,
            "success": success,
        })

    def log_rag(self, content: str, filename: Optional[str] = None):
        self.rag_contexts.append({
            "filename": filename or "Document",
            "content": content,
        })

    def set_tokens(self, input_tokens: int = 0, output_tokens: int = 0):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens

    def flush(self):
        if not self.session_id or not self.api_key:
            print("[QA Platform SDK] Warning: QA_SESSION_ID or QA_SESSION_KEY not configured. Telemetry skipped.")
            return

        payload = {
            "prompt": self.prompt or "(No prompt supplied)",
            "answer": self.output or "",
            "latency_ms": self.latency_ms,
            "ttft_ms": self.ttft_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "tools_used": self.tools_used,
            "tool_calls": self.tool_calls,
            "rag_contexts": self.rag_contexts,
            "trace_url": self.trace_url,
            "thread_id": self.thread_id or f"qa-session-{self.session_id}",
            "status": self.status,
            "error_message": self.error_message,
        }
        _send_payload_background(self.url, self.session_id, self.api_key, payload)


def qa_trace(prompt: str = "", **kwargs) -> QaTrace:
    """Helper creating a QaTrace context manager."""
    return QaTrace(prompt=prompt, **kwargs)


def observe_qa(func: Optional[Callable] = None, *, session_id: Optional[int] = None, api_key: Optional[str] = None):
    """Universal decorator for tracing any function or agent execution."""
    def decorator(fn: Callable):
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args, **kwargs):
                prompt = str(kwargs.get("prompt") or kwargs.get("message") or (args[0] if args else ""))
                with QaTrace(prompt=prompt, session_id=session_id, api_key=api_key) as trace:
                    res = await fn(*args, **kwargs)
                    trace.set_output(res)
                    return res
            return async_wrapper
        else:
            @functools.wraps(fn)
            def sync_wrapper(*args, **kwargs):
                prompt = str(kwargs.get("prompt") or kwargs.get("message") or (args[0] if args else ""))
                with QaTrace(prompt=prompt, session_id=session_id, api_key=api_key) as trace:
                    res = fn(*args, **kwargs)
                    trace.set_output(res)
                    return res
            return sync_wrapper

    if func is not None:
        return decorator(func)
    return decorator


# -------------------------------------------------------------
# LangChain & LangGraph BaseCallbackHandler Integration
# -------------------------------------------------------------
try:
    from langchain_core.callbacks.base import BaseCallbackHandler
    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import LLMResult

    class QaPlatformCallbackHandler(BaseCallbackHandler):
        """Native LangChain / LangGraph Callback Handler."""

        def __init__(
            self,
            session_id: Optional[int] = None,
            api_key: Optional[str] = None,
            base_url: Optional[str] = None,
            thread_id: Optional[str] = None,
        ):
            super().__init__()
            self.url, self.session_id, self.api_key = _get_config(base_url, session_id, api_key)
            self.thread_id = thread_id
            self._start_time = 0.0
            self._first_token_time = None
            self._prompt = ""
            self._answer = ""
            self._tools_used: List[str] = []
            self._tool_calls: List[dict] = []
            self._rag_contexts: List[dict] = []
            self._tool_starts: Dict[str, float] = {}
            self._input_tokens = 0
            self._output_tokens = 0

        def on_chain_start(self, serialized: Dict[str, Any], inputs: Dict[str, Any], **kwargs: Any) -> None:
            if not self._start_time:
                self._start_time = time.perf_counter()
            if not self._prompt:
                messages = inputs.get("messages")
                if messages and isinstance(messages, list):
                    last_msg = messages[-1]
                    self._prompt = getattr(last_msg, "content", str(last_msg))
                elif "input" in inputs:
                    self._prompt = str(inputs["input"])
                elif "prompt" in inputs:
                    self._prompt = str(inputs["prompt"])

        def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
            if self._first_token_time is None and self._start_time:
                self._first_token_time = time.perf_counter()

        def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
            llm_output = response.llm_output or {}
            usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
            if usage:
                self._input_tokens += usage.get("prompt_tokens") or usage.get("input_tokens") or 0
                self._output_tokens += usage.get("completion_tokens") or usage.get("output_tokens") or 0

            # Extract generated text if available
            if response.generations:
                for gen_list in response.generations:
                    for gen in gen_list:
                        if gen.text and not self._answer:
                            self._answer = gen.text.strip()
                        msg = getattr(gen, "message", None)
                        if msg and getattr(msg, "content", None):
                            self._answer = str(msg.content).strip()

        def on_tool_start(self, serialized: Dict[str, Any], input_str: str, **kwargs: Any) -> None:
            name = serialized.get("name") or "tool"
            run_id = str(kwargs.get("run_id", name))
            self._tool_starts[run_id] = time.perf_counter()
            if name not in self._tools_used:
                self._tools_used.append(name)

        def on_tool_end(self, output: Any, **kwargs: Any) -> None:
            name = kwargs.get("name") or "tool"
            run_id = str(kwargs.get("run_id", name))
            start = self._tool_starts.pop(run_id, None)
            latency = round((time.perf_counter() - start) * 1000, 2) if start else 0.0
            self.on_tool_finish(name, latency, True, output)

        def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
            name = kwargs.get("name") or "tool"
            run_id = str(kwargs.get("run_id", name))
            start = self._tool_starts.pop(run_id, None)
            latency = round((time.perf_counter() - start) * 1000, 2) if start else 0.0
            self.on_tool_finish(name, latency, False, str(error))

        def on_tool_finish(self, name: str, latency_ms: float, success: bool, output: Any):
            self._tool_calls.append({
                "tool_name": name,
                "latency_ms": latency_ms,
                "success": success,
            })
            # If retriever tool, capture contexts
            if "retriev" in name.lower() or "search" in name.lower() or "kb" in name.lower():
                self._rag_contexts.append({
                    "filename": f"{name}_output",
                    "content": str(output)[:1000],
                })

        def on_retriever_end(self, documents: Sequence[Any], **kwargs: Any) -> None:
            for doc in documents:
                content = getattr(doc, "page_content", str(doc))
                meta = getattr(doc, "metadata", {}) or {}
                self._rag_contexts.append({
                    "filename": meta.get("source") or meta.get("filename") or "Retrieved Document",
                    "content": content[:1000],
                })

        def on_chain_end(self, outputs: Dict[str, Any], **kwargs: Any) -> None:
            latency_ms = round((time.perf_counter() - self._start_time) * 1000, 2) if self._start_time else 0.0
            ttft_ms = None
            if self._first_token_time and self._start_time:
                ttft_ms = round((self._first_token_time - self._start_time) * 1000, 2)

            # Extract answer if not already extracted
            if not self._answer:
                if isinstance(outputs, dict):
                    messages = outputs.get("messages")
                    if messages and isinstance(messages, list):
                        last = messages[-1]
                        self._answer = getattr(last, "content", str(last))
                    else:
                        self._answer = outputs.get("output") or outputs.get("answer") or str(outputs)
                else:
                    self._answer = str(outputs)

            if not self.session_id or not self.api_key:
                return

            payload = {
                "prompt": self._prompt or "(No prompt)",
                "answer": self._answer or "",
                "latency_ms": latency_ms,
                "ttft_ms": ttft_ms,
                "input_tokens": self._input_tokens,
                "output_tokens": self._output_tokens,
                "total_tokens": self._input_tokens + self._output_tokens,
                "tools_used": self._tools_used,
                "tool_calls": self._tool_calls,
                "rag_contexts": self._rag_contexts,
                "thread_id": self.thread_id or f"qa-session-{self.session_id}",
                "status": "completed",
            }
            _send_payload_background(self.url, self.session_id, self.api_key, payload)

    QaPlatformCallback = QaPlatformCallbackHandler

except ImportError:
    # If langchain is not installed, provide stub class
    class QaPlatformCallbackHandler:
        def __init__(self, *args, **kwargs):
            raise ImportError("Please install langchain-core: `pip install langchain-core` to use QaPlatformCallbackHandler")

    QaPlatformCallback = QaPlatformCallbackHandler
