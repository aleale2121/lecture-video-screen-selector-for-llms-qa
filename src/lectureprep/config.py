import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
CACHE = DATA / "cache"
TESTSET = DATA / "testset"
RUNS = ROOT / "runs"

load_dotenv(ROOT / ".env")

KEY_NAMES = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
}

# Mid tier, price-matched, chosen 2026-09-28. Prices are in ARCHITECTURE.md.
MODEL_IDS = {
    "openai": "gpt-6-sol",
    "anthropic": "claude-sonnet-5-5",
    "google": "gemini-3.8-flash",
}


def api_key(provider: str) -> str:
    name = KEY_NAMES[provider]
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"{name} is empty; put it in {ROOT / '.env'}")
    return value
