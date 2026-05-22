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
# Responses API model with web_search tool support (e.g. gpt-4o, gpt-5.5)
WEB_SEARCH_MODEL = os.getenv("WEB_SEARCH_MODEL", "gpt-4o")

client = OpenAI(api_key=OPENAI_API_KEY)
