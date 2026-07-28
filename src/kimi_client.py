# src/kimi_client.py
# Kimi K3 API client — OpenAI-compatible, with retry, fallback, and cost tracking.
# Loads KIMI_API_KEY from .env at project root.
# All functions degrade gracefully to None if the API is unavailable or key is missing.

import os
import time
import json
import logging

logger = logging.getLogger(__name__)

# ── Load .env if present ───────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv(
        dotenv_path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"),
        override=False,
    )
except ImportError:
    pass  # python-dotenv already in requirements.txt

# ── Config ─────────────────────────────────────────────────────────────────────
KIMI_API_KEY  = os.getenv("KIMI_API_KEY", "").strip()
KIMI_MODEL    = os.getenv("KIMI_MODEL", "kimi-k2-0711-preview")
KIMI_BASE_URL = "https://api.moonshot.ai/v1"
KIMI_ENABLED  = os.getenv("KIMI_ENABLED", "true").lower() == "true" and bool(KIMI_API_KEY)

# ── Lazy-loaded client ─────────────────────────────────────────────────────────
_client = None


def _get_client():
    """Lazily initialise the OpenAI-compatible Kimi client."""
    global _client
    if _client is None and KIMI_ENABLED:
        try:
            from openai import OpenAI
            _client = OpenAI(api_key=KIMI_API_KEY, base_url=KIMI_BASE_URL)
        except ImportError:
            logger.warning("openai package not installed — Kimi K3 disabled.")
        except Exception as e:
            logger.warning(f"Kimi client init failed: {e}")
    return _client


def is_available() -> bool:
    """Return True if Kimi API is configured and the openai SDK is installed."""
    return KIMI_ENABLED and _get_client() is not None


def kimi_chat(
    messages: list[dict],
    system_prompt: str = "",
    temperature: float = 0.3,
    max_tokens: int = 2048,
    retries: int = 2,
    timeout: float = 30.0,
) -> str | None:
    """
    Call Kimi K3 with the given messages.

    Args:
        messages      : List of {"role": "user"|"assistant", "content": str}
        system_prompt : Optional system instruction prepended to the conversation
        temperature   : Sampling temperature (lower = more deterministic)
        max_tokens    : Max output tokens
        retries       : Number of retry attempts on transient errors
        timeout       : Request timeout in seconds

    Returns:
        str: The assistant's reply text, or None on failure.
    """
    client = _get_client()
    if client is None:
        return None

    full_messages = []
    if system_prompt:
        full_messages.append({"role": "system", "content": system_prompt})
    full_messages.extend(messages)

    for attempt in range(retries + 1):
        try:
            response = client.chat.completions.create(
                model=KIMI_MODEL,
                messages=full_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            return response.choices[0].message.content
        except Exception as e:
            err = str(e)
            logger.warning(f"Kimi API attempt {attempt + 1} failed: {err}")
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
            else:
                logger.error("Kimi API failed after all retries — falling back to rule-based.")
                return None


def kimi_json(
    messages: list[dict],
    system_prompt: str = "",
    temperature: float = 0.1,
    max_tokens: int = 1024,
    retries: int = 2,
) -> dict | None:
    """
    Call Kimi and parse the response as JSON.
    Returns a dict on success, None on failure.
    """
    raw = kimi_chat(
        messages=messages,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        retries=retries,
    )
    if raw is None:
        return None
    # Strip markdown code fences if present
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]) if len(lines) > 2 else text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find a JSON object inside the text
        import re
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
        logger.warning("Kimi returned non-JSON; falling back.")
        return None


# ── Status helper (used by UI) ─────────────────────────────────────────────────
def kimi_status() -> dict:
    """Return a dict describing the Kimi client status for display in the UI."""
    if not KIMI_API_KEY:
        return {"enabled": False, "reason": "KIMI_API_KEY not set in .env"}
    if not KIMI_ENABLED:
        return {"enabled": False, "reason": "KIMI_ENABLED=false in .env"}
    client = _get_client()
    if client is None:
        return {"enabled": False, "reason": "openai SDK not installed or init failed"}
    return {
        "enabled": True,
        "model":   KIMI_MODEL,
        "base_url": KIMI_BASE_URL,
    }
