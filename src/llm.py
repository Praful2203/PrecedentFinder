"""Shared Groq helpers for the agentic retrieval and comparison features.

Every caller must work without an API key: these helpers return None when Groq is
unavailable or errors, and the caller falls back to deterministic logic.
"""

import json
import logging
import os
import re
import threading
import time
from typing import Any

from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger("precedent_finder.llm")

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
# Groq's free tier caps each model separately (e.g. 100 requests/day for gpt-oss-20b).
# When the primary model is rate-limited, the next model in this list is tried.
GROQ_FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv("GROQ_FALLBACK_MODELS", "openai/gpt-oss-120b,qwen/qwen3.8-27b").split(",")
    if m.strip()
]

_cooldown_until: dict[str, float] = {}
_cooldown_lock = threading.Lock()
last_error: str | None = None


def groq_available() -> bool:
    return bool(os.getenv("GROQ_API_KEY", "").strip())


def _models() -> list[str]:
    seen: list[str] = []
    for m in [GROQ_MODEL, *GROQ_FALLBACK_MODELS]:
        if m not in seen:
            seen.append(m)
    return seen


def _retry_after_seconds(message: str) -> float:
    """Parse Groq's 'Please try again in 14m24.5s' hint; default to 60 s."""
    m = re.search(r"try again in\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:([\d.]+)s)?", message)
    if not m or not any(m.groups()):
        return 60.0
    h, mi, s = (float(x) if x else 0.0 for x in m.groups())
    return h * 3600 + mi * 60 + s + 1


def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def complete(messages: list[dict[str, str]], max_tokens: int = 800, temperature: float = 0.1) -> str | None:
    """Groq chat completion with model fallback. Returns None if every model fails (never raises)."""
    global last_error
    if not groq_available():
        last_error = "GROQ_API_KEY not set"
        return None
    try:
        from groq import Groq, RateLimitError
    except Exception as exc:  # groq package missing
        last_error = f"groq import failed: {exc}"
        return None

    client = Groq(api_key=os.getenv("GROQ_API_KEY", "").strip())
    errors: list[str] = []
    for model in _models():
        with _cooldown_lock:
            until = _cooldown_until.get(model, 0.0)
        if until > time.time():
            errors.append(f"{model}: rate-limited")
            continue
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=temperature, max_tokens=max_tokens
            )
            text = _strip_thinking(resp.choices[0].message.content or "")
            if text:
                last_error = None
                return text
            errors.append(f"{model}: empty response")
        except RateLimitError as exc:
            wait = _retry_after_seconds(str(exc))
            with _cooldown_lock:
                _cooldown_until[model] = time.time() + wait
            errors.append(f"{model}: rate-limited for {int(wait)}s")
            log.warning("Groq model %s rate-limited; cooling down %ds and trying next model", model, wait)
        except Exception as exc:
            errors.append(f"{model}: {type(exc).__name__}")
            log.warning("Groq model %s failed: %s", model, type(exc).__name__)
    last_error = "; ".join(errors) or "no models configured"
    return None


def chat(system: str, user: str, max_tokens: int = 800, temperature: float = 0.1) -> str | None:
    """Single Groq chat completion (with model fallback). Returns None on any failure (never raises)."""
    return complete(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=max_tokens,
        temperature=temperature,
    )


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return None
    body = raw[start : end + 1]
    # Small models sometimes drop one or two closing braces/brackets at the very end.
    for suffix in ("", "}", "}}", "]}", "]}}", "}}}"):
        try:
            data = json.loads(body + suffix)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            continue
    return None


def chat_json(system: str, user: str, max_tokens: int = 1200, retries: int = 1) -> dict[str, Any] | None:
    """Ask Groq for a JSON object and parse it leniently (one retry). Returns None on failure."""
    for _ in range(retries + 1):
        raw = chat(system, user + "\n\nRespond with a single valid JSON object only. No markdown.", max_tokens=max_tokens)
        if not raw:
            continue
        data = _parse_json_object(raw)
        if data is not None:
            return data
    return None
