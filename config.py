import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv("touch.env")
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
TELEMETRY_DIR = DATA_DIR / "telemetry"

for directory in (DATA_DIR, UPLOAD_DIR, TELEMETRY_DIR):
    directory.mkdir(parents=True, exist_ok=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
WEB_SEARCH_MODEL = os.getenv("WEB_SEARCH_MODEL", "gpt-4o")

# Optional branding (set in .env per deployment; no code changes required)
APP_TITLE = os.getenv("APP_TITLE", "Enterprise Knowledge Assistant")
ORGANIZATION_LABEL = os.getenv("ORGANIZATION_LABEL", "").strip()

client = OpenAI(api_key=OPENAI_API_KEY)


def organization_context() -> str:
    """Optional one-line context for prompts when ORGANIZATION_LABEL is set."""
    if ORGANIZATION_LABEL:
        return f" The deployment is configured for: {ORGANIZATION_LABEL}."
    return ""
