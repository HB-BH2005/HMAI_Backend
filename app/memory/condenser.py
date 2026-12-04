import json
import urllib.request
from typing import Any
from app.config import GEMINI_API_KEY


def condense_history_with_gemini(messages_to_condense: list[dict[str, str]]) -> str:
    """
    Condense a list of conversation messages into a short 2-3 sentence summary
    using Google Gemini Flash. If Gemini is unavailable, returns a clean compact list.
    """
    if not messages_to_condense:
        return ""

    transcript_lines = []
    for msg in messages_to_condense:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = msg.get("content", "").strip()
        if content:
            # truncate very long individual messages to save processing
            if len(content) > 500:
                content = content[:500] + "..."
            transcript_lines.append(f"{role}: {content}")

    transcript = "\n".join(transcript_lines)
    if not transcript:
        return ""

    if not GEMINI_API_KEY:
        return f"Prior conversation discussed:\n{transcript[:300]}..."

    prompt = f"""Summarize the key facts, user preferences, and topics discussed in this prior conversation snippet in 2 to 3 concise bullet points. Be extremely factual and brief.

Transcript:
{transcript}

Summary:"""

    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash:generateContent?key={GEMINI_API_KEY}"
        payload = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}]
        }).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            return res["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as e:
        print(f"[CONDENSER] Gemini warning: {e}")
        return f"Prior topics: {transcript[:200]}..."
