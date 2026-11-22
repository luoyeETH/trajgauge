"""Trace format adapters normalizing heterogeneous agent logs into Trajectory."""

from __future__ import annotations

from trajgauge.parsers._common import TraceParseError, load_json_or_jsonl
from trajgauge.parsers.anthropic import is_anthropic_payload, parse_anthropic
from trajgauge.parsers.openai import is_openai_payload, parse_openai
from trajgauge.parsers.otlp import is_otlp_payload, parse_otlp

__all__ = [
    "TraceParseError",
    "load_json_or_jsonl",
    "is_otlp_payload",
    "parse_otlp",
    "is_openai_payload",
    "parse_openai",
    "is_anthropic_payload",
    "parse_anthropic",
]
