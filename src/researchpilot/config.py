import os

from dotenv import load_dotenv

load_dotenv()

# Project configuration
PROJECT_NAME = "ResearchPilot"
APP_ENV = os.getenv("APP_ENV", "development")
DB_PATH = os.getenv("RESEARCHPILOT_DB_PATH", "data/researchpilot.db")

# LLM Provider configuration ("ollama" | "groq" | "openrouter")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))

# Local Ollama configuration
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Cloud OpenAI-compatible configuration (Groq / OpenRouter)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "120"))

# Retrieval & Reranking configuration
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
RRF_K = int(os.getenv("RRF_K", "60"))
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "20"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))