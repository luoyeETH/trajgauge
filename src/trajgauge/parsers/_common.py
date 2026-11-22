"""Shared parsing helpers for trace format adapters."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TraceParseError(ValueError):
    """Raised when a trace file cannot be parsed or recognized."""


def parse_timestamp_ms(value: Any) -> float:
    """Convert ISO-8601 strings or Unix epoch s/ms/us/ns numbers into epoch milliseconds."""
    if value is None or value == "":
        return 0.0
    if isinstance(value, (int, float)):
        num = float(value)
        if num <= 0:
            return 0.0
        if num >= 1e16:  # nanoseconds
            return round(num / 1_000_000.0, 3)
        if num >= 1e13:  # microseconds
            return round(num / 1_000.0, 3)
        if num >= 1e11:  # milliseconds
            return round(num, 3)
        if num >= 1e8:  # seconds
            return round(num * 1_000.0, 3)
        return round(num, 3)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return 0.0
        if text.isdigit():
            return parse_timestamp_ms(int(text))
        try:
            float_val = float(text)
            return parse_timestamp_ms(float_val)
        except ValueError:
            pass
        iso = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return round(dt.timestamp() * 1_000.0, 3)
        except ValueError:
            return 0.0
    return 0.0


def load_json_or_jsonl(path: str | Path) -> tuple[Any, bool]:
    """Load JSON or JSONL file, returning (parsed_data, is_jsonl)."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        raise TraceParseError(f"Trace file is empty: {file_path}")
    try:
        return json.loads(text), False
    except json.JSONDecodeError:
        records: list[Any] = []
        for idx, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise TraceParseError(
                    f"Invalid JSON on line {idx} of {file_path}: {exc}"
                ) from exc
        if not records:
            raise TraceParseError(f"No JSON records found in {file_path}")
        return records, True


def coerce_arguments(raw: Any) -> dict[str, Any]:
    """Normalize tool call arguments (JSON string, dict, or scalar) to a dict."""
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except json.JSONDecodeError:
            return {"raw": text}
    return {"value": raw}


def extract_text_content(content: Any) -> str:
    """Flatten string or content-block arrays into readable text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type", "")
                if btype in ("text", "output_text", "input_text") and "text" in block:
                    parts.append(str(block["text"]))
                elif "content" in block and isinstance(block["content"], str):
                    parts.append(block["content"])
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        if "text" in content:
            return str(content["text"])
        return json.dumps(content, ensure_ascii=False)
    return str(content)
