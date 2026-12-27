"""Central configuration, read from environment variables / .env files.

Lookup order: task-level .env, then the repository-root .env. Real environment
variables always win (python-dotenv never overrides an already-set variable).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

DB_PATH = Path(os.getenv("MAINTENANCE_DB_PATH", BASE_DIR / "database" / "maintenance.db"))
