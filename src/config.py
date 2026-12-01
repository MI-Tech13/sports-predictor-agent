import json
import os
import time
from pathlib import Path
from typing import Any, List, Optional
from dotenv import load_dotenv
import gspread
from google.oauth2.service_account import Credentials
from google import genai
from google.genai.errors import APIError

# Load local .env if present (ignored in GitHub Actions where env vars are injected)
load_dotenv()

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

# Ordered fallback chain to survive temporary 503 high-demand spikes
GEMINI_FALLBACK_MODELS: List[str] = [
    GEMINI_MODEL,
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
]
# Deduplicate while preserving order
GEMINI_FALLBACK_MODELS = list(dict.fromkeys(GEMINI_FALLBACK_MODELS))

GOOGLE_SHEET_NAME = os.getenv("GOOGLE_SHEET_NAME", "Sports_AI_Predictor_DB").strip()
SERVICE_ACCOUNT_FILE = os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "service_account.json").strip()
SERVICE_ACCOUNT_JSON_STR = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()


def get_gspread_client() -> gspread.Client:
    """Authenticate and return an authorized gspread client."""
    if SERVICE_ACCOUNT_JSON_STR:
        info = json.loads(SERVICE_ACCOUNT_JSON_STR)
        creds = Credentials.from_service_account_info(info, scopes=SCOPES)
    elif Path(SERVICE_ACCOUNT_FILE).exists():
        creds = Credentials.from_service_account_file(SERVICE_ACCOUNT_FILE, scopes=SCOPES)
    else:
        raise FileNotFoundError(
            f"Credentials not found. Ensure '{SERVICE_ACCOUNT_FILE}' exists locally "
            "or 'GOOGLE_SERVICE_ACCOUNT_JSON' is set in environment variables."
        )
    return gspread.authorize(creds)


def get_spreadsheet() -> gspread.Spreadsheet:
    """Open and return the target Google Spreadsheet."""
    client = get_gspread_client()
    return client.open(GOOGLE_SHEET_NAME)


def get_gemini_client() -> genai.Client:
    """Return an initialized Google GenAI client."""
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing. Check your .env file.")
    return genai.Client(api_key=GEMINI_API_KEY)


def generate_with_fallback(
    contents: Any,
    config: Optional[Any] = None,
    models: Optional[List[str]] = None,
):
    """
    Call Gemini generate_content with automatic model failover and brief backoff
    when 503 UNAVAILABLE or 429 rate-limit spikes occur.
    """
    client = get_gemini_client()
    candidates = models or GEMINI_FALLBACK_MODELS
    last_error: Optional[Exception] = None

    for model_name in candidates:
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except APIError as e:
                last_error = e
                code = getattr(e, "code", None)
                if code in (503, 429):
                    print(f"   [Gemini Notice] {model_name} returned {code}; retrying/failing over...")
                    time.sleep(2 * (attempt + 1))
                    continue
                raise

    raise RuntimeError(f"All Gemini models failed after retries. Last error: {last_error}")