"""Inspect OpenRouter rejection metadata without dumping complete request or response bodies."""

import json
import re

import httpx


def _error_details(response: httpx.Response) -> tuple[dict | None, dict, dict]:
    try:
        error = response.json().get("error", {})
    except (ValueError, AttributeError):
        return None, {}, {}
    if not isinstance(error, dict):
        return {}, {}, {}
    metadata = error.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}
    raw = metadata.get("raw")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = None
    upstream = raw.get("error", raw) if isinstance(raw, dict) else {}
    return error, metadata, upstream if isinstance(upstream, dict) else {}


def is_content_filter(response: httpx.Response) -> bool:
    """Identify the exact structured content-filter marker used by the pilot."""
    error, _, upstream = _error_details(response)
    return response.status_code == 400 and any(
        str(detail.get("code")).lower() == "content_filter" for detail in (error or {}, upstream)
    )


def is_provider_content_block(response: httpx.Response) -> bool:
    """Accept the legacy Azure marker and OpenRouter's explicit policy error type."""
    if response.status_code not in (400, 403):
        return False
    _, metadata, _ = _error_details(response)
    return (
        is_content_filter(response)
        or str(metadata.get("provider_code")).lower() == "content_filter"
        or metadata.get("error_type") in ("content_policy_violation", "refusal")
    )


def safe_error(response: httpx.Response, headers: dict) -> str:
    error, metadata, upstream = _error_details(response)
    if error is None:
        return f"HTTP {response.status_code} (non-JSON response)"
    values = [
        error.get("code"),
        error.get("message"),
        metadata.get("error_type"),
        metadata.get("provider_code"),
        upstream.get("code"),
        upstream.get("param"),
        upstream.get("message"),
    ]
    parts = dict.fromkeys(str(value) for value in values if isinstance(value, (str, int)))
    message = " | ".join(parts) or f"HTTP {response.status_code}"
    auth = headers.get("Authorization", "")
    if auth.startswith("Bearer ") and auth[7:]:
        message = message.replace(auth[7:], "[REDACTED]")
    message = re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", message)
    message = re.sub(r"(?i)Bearer\s+\S+", "Bearer [REDACTED]", message)
    return " ".join(message.split())[:400]
