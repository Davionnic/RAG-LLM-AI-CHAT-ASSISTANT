"""Application settings loaded from environment / .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

def _env_or_default(name: str, default: str) -> str:
    return os.getenv(name, "").strip() or default


GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
CHAT_MODEL = _env_or_default("CHAT_MODEL", "openai/gpt-oss-20b")
EMBED_MODEL = _env_or_default("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHROMA_DIR = PROJECT_ROOT / Path(_env_or_default("CHROMA_DIR", "chroma_db")).expanduser()
DATA_DIR = PROJECT_ROOT / Path(_env_or_default("DATA_DIR", "data")).expanduser()

COLLECTION_NAME = "documents"
