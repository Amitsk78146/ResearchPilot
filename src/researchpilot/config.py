import os

from dotenv import load_dotenv

load_dotenv(override=True)

PROJECT_NAME = "ResearchPilot"
APP_ENV = os.getenv("APP_ENV", "development").strip()
DB_PATH = os.getenv("RESEARCHPILOT_DB_PATH", "data/researchpilot.db").strip()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "90.0"))

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip()
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").strip()
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free").strip()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_BASE_URL = os.getenv(
    "GEMINI_BASE_URL",
    "https://generativelanguage.googleapis.com/v1beta/openai",
).strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()

EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "ollama").strip().lower()
_DEFAULT_EMBEDDING_MODEL = (
    "gemini-embedding-001" if EMBEDDING_PROVIDER == "gemini" else "nomic-embed-text"
)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", _DEFAULT_EMBEDDING_MODEL).strip()
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))

RERANKER_PROVIDER = os.getenv("RERANKER_PROVIDER", "bge").strip().lower()
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base").strip()
RRF_K = int(os.getenv("RRF_K", "60"))
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "12"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "3"))