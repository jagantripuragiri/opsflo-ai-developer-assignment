"""Central configuration for the RAG assistant (env vars / .env override the defaults)."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")

# --- LLM (answer generation)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

# --- Embeddings (local ONNX model via fastembed: free, offline after first download)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_CACHE_DIR = Path(os.getenv("EMBEDDING_CACHE_DIR", BASE_DIR.parent / ".model_cache"))

# --- Paths
DOCUMENTS_DIR = BASE_DIR / "documents"
VECTOR_DB_DIR = BASE_DIR / "vector_db"
LOG_FILE = BASE_DIR / "logs" / "retrieval_logs.jsonl"
COLLECTION_NAME = "maintenance_documents"

# --- Chunking (characters). See README "Chunking" for the reasoning.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# --- Retrieval
TOP_K = int(os.getenv("TOP_K", "4"))
# Cosine-similarity floor. Chunks below it are discarded; if *no* chunk passes, the
# question is treated as out-of-scope and the LLM is not called at all.
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", "0.6"))
