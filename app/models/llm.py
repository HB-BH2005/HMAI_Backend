from app.config import MODEL_NAME, GROQ_API_KEY, GROQ_API_KEYS
from langchain_groq import ChatGroq

# 1. Primary LLM instance with Key 1
primary_key = GROQ_API_KEYS[0] if GROQ_API_KEYS else GROQ_API_KEY
primary_llm = ChatGroq(
    model=MODEL_NAME,
    api_key=primary_key,
    temperature=0,
    max_retries=2,
)

# 2. Build automatic failover list for 429 RateLimit and 5xx errors
fallbacks = []

# Failover 1: Same model with secondary/backup Groq API keys
for key in (GROQ_API_KEYS[1:] if len(GROQ_API_KEYS) > 1 else []):
    fallbacks.append(
        ChatGroq(
            model=MODEL_NAME,
            api_key=key,
            temperature=0,
            max_retries=2,
        )
    )

# Failover 2: Valid alternative high-performance models (qwen3.8-27b, gpt-oss-20b, qwen3.6-27b) across all keys
all_keys = GROQ_API_KEYS if GROQ_API_KEYS else ([GROQ_API_KEY] if GROQ_API_KEY else [])
for alt_model in ["qwen/qwen3.8-27b", "openai/gpt-oss-20b", "qwen/qwen3.6-27b"]:
    if alt_model != MODEL_NAME:
        for key in all_keys:
            fallbacks.append(
                ChatGroq(
                    model=alt_model,
                    api_key=key,
                    temperature=0,
                    max_retries=2,
                )
            )

# Wrap primary with seamless fallbacks
llm = primary_llm.with_fallbacks(fallbacks) if fallbacks else primary_llm