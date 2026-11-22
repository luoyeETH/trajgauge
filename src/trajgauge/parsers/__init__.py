"""Trace format adapters and deterministic auto-detection for 5 trace formats."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trajgauge.model import Trajectory
from trajgauge.parsers._common import TraceParseError, load_json_or_jsonl
from trajgauge.parsers.anthropic import is_anthropic_payload, parse_anthropic
from trajgauge.parsers.coding_cli import is_coding_cli_payload, parse_coding_cli
from trajgauge.parsers.mcp import is_mcp_payload, parse_mcp
from trajgauge.parsers.openai import is_openai_payload, parse_openai
from trajgauge.parsers.otlp import is_otlp_payload, parse_otlp

SUPPORTED_FORMATS: tuple[str, ...] = (
    "canonical",
    "otlp",
    "openai",
    "anthropic",
    "mcp",
    "coding_cli",
)


def is_canonical_payload(data: Any) -> bool:
    """Return True if data is already in trajgauge canonical JSON format."""
    if not isinstance(data, dict):
        return False
    if data.get("schema_version") == "trajgauge.v1":
        return True
    if "trace_id" in data and isinstance(data.get("steps"), list):
        if not data["steps"]:
            return True
        first = data["steps"][0]
        return isinstance(first, dict) and "kind" in first and "step_id" in first
    return False


def detect_format(data: Any, path: str | Path | None = None) -> str:
    """Deterministically detect the trace format of a parsed JSON/JSONL payload."""
    if is_canonical_payload(data):
        return "canonical"
    if is_otlp_payload(data):
        return "otlp"
    if is_mcp_payload(data):
        return "mcp"
    # Check coding_cli before anthropic/openai because Claude Code wraps Anthropic blocks
    if is_coding_cli_payload(data):
        return "coding_cli"
    if is_anthropic_payload(data):
        return "anthropic"
    if is_openai_payload(data):
        return "openai"

    hint = f" ({path})" if path else ""
    raise TraceParseError(
        f"Unable to auto-detect trace format{hint}. "
        f"Specify --format explicitly ({', '.join(SUPPORTED_FORMATS)})."
    )


def parse_payload(
    data: Any,
    fmt: str = "auto",
    *,
    trace_id_hint: str | None = None,
) -> Trajectory:
    """Normalize an already-loaded JSON/JSONL payload into a canonical Trajectory."""
    resolved = detect_format(data) if fmt == "auto" else fmt.lower().strip()
    if resolved == "canonical":
        return Trajectory.from_dict(data)
    if resolved == "otlp":
        return parse_otlp(data, trace_id_hint=trace_id_hint)
    if resolved == "openai":
        return parse_openai(data, trace_id_hint=trace_id_hint)
    if resolved == "anthropic":
        return parse_anthropic(data, trace_id_hint=trace_id_hint)
    if resolved == "mcp":
        return parse_mcp(data, trace_id_hint=trace_id_hint)
    if resolved in ("coding_cli", "claude_code", "codex"):
        return parse_coding_cli(data, trace_id_hint=trace_id_hint)
    raise TraceParseError(
        f"Unsupported trace format {fmt!r}. Expected one of: {', '.join(SUPPORTED_FORMATS)}"
    )


def parse_trajectory(path: str | Path, fmt: str = "auto") -> Trajectory:
    """Read a trace file from disk and parse it using explicit or auto-detected format."""
    file_path = Path(path)
    data, _ = load_json_or_jsonl(file_path)
    resolved = detect_format(data, path=file_path) if fmt == "auto" else fmt
    return parse_payload(data, fmt=resolved, trace_id_hint=file_path.stem)


def detect_and_parse(path: str | Path) -> Trajectory:
    """Auto-detect trace format and normalize the file into a canonical Trajectory."""
    return parse_trajectory(path, fmt="auto")


__all__ = [
    "SUPPORTED_FORMATS",
    "TraceParseError",
    "detect_and_parse",
    "detect_format",
    "is_anthropic_payload",
    "is_canonical_payload",
    "is_coding_cli_payload",
    "is_mcp_payload",
    "is_openai_payload",
    "is_otlp_payload",
    "load_json_or_jsonl",
    "parse_anthropic",
    "parse_coding_cli",
    "parse_mcp",
    "parse_openai",
    "parse_otlp",
    "parse_payload",
    "parse_trajectory",
]
