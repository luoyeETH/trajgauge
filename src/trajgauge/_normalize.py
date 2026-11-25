"""Deterministic noise-stripping & canonical fingerprinting helpers."""

from __future__ import annotations

import json
import re
from typing import Any

_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_HEX_HASH_RE = re.compile(r"\b(?:0x)?[0-9a-fA-F]{16,64}\b")
_REQ_ID_RE = re.compile(
    r"\b(?:req|call|toolu|msg|span|trace|run|sess|chatcmpl)[_-][A-Za-z0-9]{4,}\b"
)
_TMP_PATH_RE = re.compile(r"/(?:tmp|var/folders)/[^\s\"']+")
_WHITESPACE_RE = re.compile(r"\s+")

VOLATILE_ARG_KEYS: frozenset[str] = frozenset(
    {
        "request_id",
        "req_id",
        "trace_id",
        "span_id",
        "call_id",
        "correlation_id",
        "session_id",
        "timestamp",
        "timestamp_ms",
        "created_at",
        "updated_at",
        "nonce",
        "idempotency_key",
        "run_id",
    }
)


def normalize_text(text: str, *, collapse_ws: bool = True) -> str:
    """Strip volatile IDs, timestamps, hex hashes, and temp paths from text."""
    out = _UUID_RE.sub("<UUID>", text)
    out = _ISO_TS_RE.sub("<TIMESTAMP>", out)
    out = _REQ_ID_RE.sub("<ID>", out)
    out = _HEX_HASH_RE.sub("<HEX>", out)
    out = _TMP_PATH_RE.sub("<TMP_PATH>", out)
    if collapse_ws:
        out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


def normalize_value(
    value: Any,
    *,
    strip_volatile_keys: bool = True,
    ignore_keys: frozenset[str] = VOLATILE_ARG_KEYS,
) -> Any:
    """Recursively normalize nested dicts/lists/strings for structural comparison."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k in sorted(value.keys(), key=str):
            k_str = str(k)
            if strip_volatile_keys and k_str.lower() in ignore_keys:
                continue
            cleaned[k_str] = normalize_value(
                value[k],
                strip_volatile_keys=strip_volatile_keys,
                ignore_keys=ignore_keys,
            )
        return cleaned
    if isinstance(value, list):
        return [
            normalize_value(
                item,
                strip_volatile_keys=strip_volatile_keys,
                ignore_keys=ignore_keys,
            )
            for item in value
        ]
    if isinstance(value, str):
        return normalize_text(value)
    return value


def canonical_json(value: Any) -> str:
    """Serialize a normalized value into deterministic compact JSON."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
