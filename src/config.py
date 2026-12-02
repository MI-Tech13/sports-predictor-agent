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

load_dotenv()

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]


def _get_secret(key: str, default: str = "") -> str:
    """Read from OS environment first, then fall back to Streamlit st.secrets."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st
        if key in st.secrets:
            raw = st.secrets[key]
            return json.dumps(dict(raw)) if not isinstance(raw, str) else raw.strip()
    except Exception:
        pass
    return default


GEMINI_API_KEY = _get_secret("GEMINI_API_KEY")
GEMINI_MODEL = _get_secret("GEMINI_MODEL", "gemini-3.5-flash-lite")

GEMINI_FALLBACK_MODELS: List[str] = list(
    dict.fromkeys([
        GEMINI_MODEL,
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.8-flash",
    ])
)

GOOGLE_SHEET_NAME = _get_secret("GOOGLE_SHEET_NAME", "Sports_AI_Predictor_DB")
SERVICE_ACCOUNT_FILE = _get_secret("GOOGLE_SERVICE_ACCOUNT_FILE", "service_account.json")


def get_gspread_client() -> gspread.Client:
    """Authenticate and return an authorized gspread client."""
    sa_json_str = _get_secret("GOOGLE_SERVICE_ACCOUNT_JSON")
    if sa_json_str:
        info = json.loads(sa_json_str)
        creds = Credentials.from_service_account_info(info, scopes=SCOPES)
    elif Path(SERVICE_ACCOUNT_FILE).exists():
        creds = Credentials.from_service_account_file(SERVICE_ACCOUNT_FILE, scopes=SCOPES)
    else:
        raise FileNotFoundError(
            f"Credentials not found. Ensure '{SERVICE_ACCOUNT_FILE}' exists locally "
            "or 'GOOGLE_SERVICE_ACCOUNT_JSON' is set in environment variables / Streamlit Secrets."
        )
    return gspread.authorize(creds)


def get_spreadsheet() -> gspread.Spreadsheet:
    """Open and return the target Google Spreadsheet."""
    client = get_gspread_client()
    return client.open(GOOGLE_SHEET_NAME)


def get_gemini_client() -> genai.Client:
    """Return an initialized Google GenAI client."""
    api_key = _get_secret("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing. Check your .env file or Streamlit Secrets.")
    return genai.Client(api_key=api_key)


def generate_with_fallback(
    contents: Any,
    config: Optional[Any] = None,
    models: Optional[List[str]] = None,
):
    """Call Gemini generate_content with automatic model failover and brief backoff."""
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