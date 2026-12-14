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
    "deepseek": "DEEPSEEK_API_KEY",
}

# The three models under test are pinned so that every run names the same ones.
MODEL_IDS = {
    "openai": "gpt-6-sol",
    "anthropic": "claude-sonnet-5-5",
    "google": "gemini-3.8-flash",
    # Outside the three families under test: used to prepare and grade, never scored.
    "deepseek": "deepseek-flash",
    # A free reader run on this machine; it only reads screens.
    "glm": "zai-org/GLM-OCR",
}


# USD per 1M tokens, input and output.
PRICES = {
    "gpt-6-sol": (2.0, 10.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "gemini-3.8-flash": (0.75, 3.75),
    "deepseek-flash": (0.30, 1.20),
}


def api_key(provider: str) -> str:
    name = KEY_NAMES[provider]
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"{name} is empty; put it in {ROOT / '.env'}")
    return value


# Wrapper parameters.
WRAPPER = {
    "fps": 1,  # frames compared per second by the screen-change detector
    "slide_threshold": 8.0,  # mean grey difference (0-255) that counts as a slide change
    "spike_ratio": 3.0,  # or this many times the video's usual frame-to-frame difference
    "whiteboard_drop": 0.12,  # fall in the ink share that means the board was erased
    "still_sec": 3,  # seconds of stillness that close a screen-recording edit
    "min_screen_sec": 2.0,  # shorter screens are transitions, not screens
    "build_share": 0.0,  # share of settled changed pixels that reopens a screen; 0 turns it off
    "build_gap_sec": 5,  # seconds between two looks at the same screen
    "reader_conf_threshold": 0.6,  # below this Rule 1 sends the screen to the image model
    "speech_margin_sec": 30.0,  # speech this close to a screen counts as "around" it
    "window_min": 5.0,  # minutes each side of a question's moment that the answerer reads
    "rule1_reasons": ("missing_from_speech", "figure", "diagram", "handwriting", "low_conf"),
}
PREPARED = CACHE / "prepared"
SCREENS = CACHE / "screens"
SELECTOR_WEIGHTS = ROOT / "weights" / "screen_selector.pt"
TRANSCRIPTS = CACHE / "transcripts"
