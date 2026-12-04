import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# API keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

# Collect all configured Groq API keys for automatic failover/rotation
raw_groq_keys = [
    GROQ_API_KEY,
    os.getenv("GROQ_API_KEY_1", "").strip(),
    os.getenv("GROQ_API_KEY_2", "").strip(),
    os.getenv("GROQ_API_KEY_3", "").strip(),
    os.getenv("GROQ_API_KEY_SECONDARY", "").strip(),
    os.getenv("GROQ_API_KEY_BACKUP", "").strip(),
]
for k in os.getenv("GROQ_API_KEYS", "").split(","):
    if k.strip():
        raw_groq_keys.append(k.strip())

# Deduplicate while preserving order
GROQ_API_KEYS = list(dict.fromkeys(k for k in raw_groq_keys if k))

# Default model name
MODEL_NAME = os.getenv("MODEL_NAME", "openai/gpt-oss-120b").strip()


#RAG
APP_DIR = Path(__file__).resolve().parent

DOCUMENTS_DIR = APP_DIR / "documents"

CHROMA_DB_DIR = APP_DIR / "chroma_db"

COLLECTION_NAME = "HMAI_RAG"

# TAVILY
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# GEMINI
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
