# src/kimi_client.py
# Compatibility shim — the actual implementation lives in Open_Router.py.
# All imports that reference `kimi_client` will find the symbols here.

from Open_Router import (
    kimi_status,
    kimi_chat,
    kimi_json,
    is_available,
    KIMI_API_KEY,
    KIMI_MODEL,
    KIMI_BASE_URL,
    KIMI_ENABLED,
    OPENROUTER_API_KEY,
    OPENROUTER_MODEL,
    OPENROUTER_BASE_URL,
)

__all__ = [
    "kimi_status",
    "kimi_chat",
    "kimi_json",
    "is_available",
    "KIMI_API_KEY",
    "KIMI_MODEL",
    "KIMI_BASE_URL",
    "KIMI_ENABLED",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL",
    "OPENROUTER_BASE_URL",
]
