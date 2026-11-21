"""Canonical execution graph data model for agent trajectories."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class StepKind(str, Enum):
    """Canonical step categories in an agent execution graph."""

    SYSTEM = "system"
    USER = "user"
    LLM_TURN = "llm_turn"
    REASONING = "reasoning"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    ERROR = "error"


# Approximate USD pricing per 1M tokens: (input_usd, cached_input_usd, output_usd)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    "claude-opus-4": (15.0, 1.50, 75.0),
    "claude-sonnet-4": (3.0, 0.30, 15.0),
    "claude-3-7-sonnet": (3.0, 0.30, 15.0),
    "claude-3-5-sonnet": (3.0, 0.30, 15.0),
    "claude-3-5-haiku": (0.80, 0.08, 4.0),
    "gpt-5": (5.0, 0.50, 20.0),
    "gpt-4.1": (2.0, 0.50, 8.0),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4o": (2.50, 1.25, 10.0),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "o3": (2.0, 0.50, 8.0),
    "o4-mini": (1.10, 0.275, 4.40),
    "gemini-2.5-pro": (1.25, 0.31, 10.0),
    "gemini-2.5-flash": (0.15, 0.0375, 0.60),
}
DEFAULT_PRICING_PER_1M: tuple[float, float, float] = (3.0, 0.30, 15.0)


def lookup_model_pricing(model: str | None) -> tuple[float, float, float]:
    """Return (input, cached_input, output) USD per 1M tokens for a model name."""
    if not model:
        return DEFAULT_PRICING_PER_1M
    norm = model.lower().strip()
    if norm in MODEL_PRICING_PER_1M:
        return MODEL_PRICING_PER_1M[norm]
    # Longest prefix/substring match so e.g. claude-sonnet-4-20250514 matches claude-sonnet-4
    for key in sorted(MODEL_PRICING_PER_1M.keys(), key=len, reverse=True):
        if key in norm:
            return MODEL_PRICING_PER_1M[key]
    return DEFAULT_PRICING_PER_1M


def estimate_cost_usd(
    model: str | None,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    reasoning_tokens: int = 0,
) -> float:
    """Estimate USD cost from token counts and model pricing table.

    `input_tokens` represents total prompt tokens (including `cached_input_tokens`).
    `reasoning_tokens` is billed at output rate if not already counted in `output_tokens`;
    when `output_tokens >= reasoning_tokens`, output tokens are assumed inclusive.
    """
    in_rate, cache_rate, out_rate = lookup_model_pricing(model)
    cached = min(max(cached_input_tokens, 0), max(input_tokens, 0))
    uncached = max(input_tokens - cached, 0)
    billed_output = max(output_tokens, reasoning_tokens, 0)
    cost = (
        (uncached * in_rate)
        + (cached * cache_rate)
        + (billed_output * out_rate)
    ) / 1_000_000.0
    return round(cost, 8)


@dataclass
class TokenUsage:
    """Normalized token and cost accounting for a step or full trajectory.

    Convention:
    - `input_tokens`: total prompt input tokens (inclusive of `cached_input_tokens`).
    - `cached_input_tokens`: subset of `input_tokens` served from prompt cache.
    - `output_tokens`: generated output tokens (inclusive of `reasoning_tokens` where applicable).
    - `reasoning_tokens`: thinking/reasoning token breakdown.
    - `estimated_usd`: recorded or estimated USD cost.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_usd: float = 0.0

    def __post_init__(self) -> None:
        self.input_tokens = max(int(self.input_tokens or 0), 0)
        self.output_tokens = max(int(self.output_tokens or 0), 0)
        self.cached_input_tokens = max(int(self.cached_input_tokens or 0), 0)
        if self.cached_input_tokens > self.input_tokens:
            self.input_tokens = self.cached_input_tokens
        self.reasoning_tokens = max(int(self.reasoning_tokens or 0), 0)
        self.estimated_usd = round(max(float(self.estimated_usd or 0.0), 0.0), 8)

    @property
    def uncached_input_tokens(self) -> int:
        return max(self.input_tokens - self.cached_input_tokens, 0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cache_hit_ratio(self) -> float:
        if self.input_tokens <= 0:
            return 0.0
        return self.cached_input_tokens / self.input_tokens

    @property
    def is_empty(self) -> bool:
        return (
            self.input_tokens == 0
            and self.output_tokens == 0
            and self.cached_input_tokens == 0
            and self.reasoning_tokens == 0
            and self.estimated_usd == 0.0
        )

    def with_estimated_cost(self, model: str | None) -> TokenUsage:
        if self.estimated_usd > 0.0 or (self.input_tokens == 0 and self.output_tokens == 0):
            return self
        return TokenUsage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cached_input_tokens=self.cached_input_tokens,
            reasoning_tokens=self.reasoning_tokens,
            estimated_usd=estimate_cost_usd(
                model,
                self.input_tokens,
                self.output_tokens,
                self.cached_input_tokens,
                self.reasoning_tokens,
            ),
        )

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            estimated_usd=round(self.estimated_usd + other.estimated_usd, 8),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "estimated_usd": self.estimated_usd,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TokenUsage:
        if not data:
            return cls()
        return cls(
            input_tokens=int(data.get("input_tokens", 0) or 0),
            output_tokens=int(data.get("output_tokens", 0) or 0),
            cached_input_tokens=int(data.get("cached_input_tokens", 0) or 0),
            reasoning_tokens=int(data.get("reasoning_tokens", 0) or 0),
            estimated_usd=float(data.get("estimated_usd", 0.0) or 0.0),
        )


@dataclass
class Step:
    """A single node in the canonical execution graph."""

    index: int
    step_id: str
    kind: StepKind
    name: str = ""
    model: str | None = None
    timestamp_ms: float = 0.0
    duration_ms: float = 0.0
    parent_id: str | None = None
    call_id: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    content: str = ""
    error: str | None = None
    is_error: bool = False
    usage: TokenUsage = field(default_factory=TokenUsage)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.kind, str):
            self.kind = StepKind(self.kind)
        if self.error and not self.is_error:
            self.is_error = True
        if self.kind == StepKind.ERROR:
            self.is_error = True
        self.timestamp_ms = float(self.timestamp_ms or 0.0)
        self.duration_ms = max(float(self.duration_ms or 0.0), 0.0)

    @property
    def end_timestamp_ms(self) -> float:
        return self.timestamp_ms + self.duration_ms

    @property
    def is_tool_call(self) -> bool:
        return self.kind == StepKind.TOOL_CALL

    @property
    def is_tool_result(self) -> bool:
        return self.kind == StepKind.TOOL_RESULT

    @property
    def is_llm_turn(self) -> bool:
        return self.kind == StepKind.LLM_TURN

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "index": self.index,
            "step_id": self.step_id,
            "kind": self.kind.value,
            "name": self.name,
            "model": self.model,
            "timestamp_ms": self.timestamp_ms,
            "duration_ms": self.duration_ms,
            "parent_id": self.parent_id,
            "call_id": self.call_id,
            "arguments": self.arguments,
            "result": self.result,
            "content": self.content,
            "error": self.error,
            "is_error": self.is_error,
            "usage": self.usage.to_dict(),
            "metadata": self.metadata,
        }
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Step:
        return cls(
            index=int(data.get("index", 0)),
            step_id=str(data.get("step_id", f"step-{data.get('index', 0)}")),
            kind=StepKind(data["kind"]),
            name=str(data.get("name", "")),
            model=data.get("model"),
            timestamp_ms=float(data.get("timestamp_ms", 0.0) or 0.0),
            duration_ms=float(data.get("duration_ms", 0.0) or 0.0),
            parent_id=data.get("parent_id"),
            call_id=data.get("call_id"),
            arguments=dict(data.get("arguments") or {}),
            result=data.get("result"),
            content=str(data.get("content", "") or ""),
            error=data.get("error"),
            is_error=bool(data.get("is_error", False)),
            usage=TokenUsage.from_dict(data.get("usage")),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class Trajectory:
    """Canonical agent execution trajectory with causal DAG metadata."""

    trace_id: str
    source_format: str = "canonical"
    model: str | None = None
    agent_name: str | None = None
    started_at_ms: float = 0.0
    ended_at_ms: float = 0.0
    steps: list[Step] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.reindex()

    def reindex(self) -> None:
        """Ensure step indices are contiguous 0..N-1 and derive bounds/model if absent."""
        for idx, step in enumerate(self.steps):
            step.index = idx
            if not step.step_id:
                step.step_id = f"step-{idx}"
            if step.model and not self.model:
                self.model = step.model
            if not step.usage.is_empty and step.usage.estimated_usd == 0.0:
                step.usage = step.usage.with_estimated_cost(step.model or self.model)

        if self.steps:
            timestamps = [s.timestamp_ms for s in self.steps if s.timestamp_ms > 0]
            ends = [s.end_timestamp_ms for s in self.steps if s.end_timestamp_ms > 0]
            if self.started_at_ms <= 0 and timestamps:
                self.started_at_ms = min(timestamps)
            if self.ended_at_ms <= 0 and ends:
                self.ended_at_ms = max(ends)
            elif self.ended_at_ms <= 0 and self.started_at_ms > 0:
                self.ended_at_ms = self.started_at_ms + sum(s.duration_ms for s in self.steps)

    @property
    def total_usage(self) -> TokenUsage:
        total = TokenUsage()
        for step in self.steps:
            total = total + step.usage
        return total

    @property
    def total_duration_ms(self) -> float:
        if self.ended_at_ms > self.started_at_ms:
            return round(self.ended_at_ms - self.started_at_ms, 3)
        return round(sum(s.duration_ms for s in self.steps), 3)

    @property
    def tool_calls(self) -> list[Step]:
        return [s for s in self.steps if s.kind == StepKind.TOOL_CALL]

    @property
    def tool_results(self) -> list[Step]:
        return [s for s in self.steps if s.kind == StepKind.TOOL_RESULT]

    @property
    def llm_turns(self) -> list[Step]:
        return [s for s in self.steps if s.kind == StepKind.LLM_TURN]

    @property
    def error_steps(self) -> list[Step]:
        return [s for s in self.steps if s.is_error or s.kind == StepKind.ERROR]

    @property
    def tool_sequence(self) -> list[str]:
        return [s.name for s in self.tool_calls]

    @property
    def final_output(self) -> str:
        for step in reversed(self.steps):
            if step.kind == StepKind.LLM_TURN and step.content.strip():
                return step.content
        for step in reversed(self.steps):
            if step.kind not in (StepKind.USER, StepKind.SYSTEM) and step.content.strip():
                return step.content
        return ""

    def step_by_id(self, step_id: str) -> Step | None:
        for step in self.steps:
            if step.step_id == step_id:
                return step
        return None

    def find_tool_result(self, call_id: str) -> Step | None:
        if not call_id:
            return None
        for step in self.steps:
            if step.kind == StepKind.TOOL_RESULT and step.call_id == call_id:
                return step
        return None

    def causal_children(self, step_id: str) -> list[Step]:
        return [s for s in self.steps if s.parent_id == step_id]

    def causal_dag(self) -> dict[str, list[str]]:
        """Build adjacency list of causal parent -> child step_ids."""
        known_ids = {s.step_id for s in self.steps}
        dag: dict[str, list[str]] = {"__root__": []}
        for s in self.steps:
            dag.setdefault(s.step_id, [])
        for s in self.steps:
            if s.parent_id and s.parent_id in known_ids and s.parent_id != s.step_id:
                dag[s.parent_id].append(s.step_id)
            else:
                dag["__root__"].append(s.step_id)
        return dag

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "trajgauge.v1",
            "trace_id": self.trace_id,
            "source_format": self.source_format,
            "model": self.model,
            "agent_name": self.agent_name,
            "started_at_ms": self.started_at_ms,
            "ended_at_ms": self.ended_at_ms,
            "total_duration_ms": self.total_duration_ms,
            "total_usage": self.total_usage.to_dict(),
            "steps": [s.to_dict() for s in self.steps],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Trajectory:
        steps = [Step.from_dict(item) for item in data.get("steps", [])]
        return cls(
            trace_id=str(data.get("trace_id", "trace-unknown")),
            source_format=str(data.get("source_format", "canonical")),
            model=data.get("model"),
            agent_name=data.get("agent_name"),
            started_at_ms=float(data.get("started_at_ms", 0.0) or 0.0),
            ended_at_ms=float(data.get("ended_at_ms", 0.0) or 0.0),
            steps=steps,
            metadata=dict(data.get("metadata") or {}),
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> Trajectory:
        return cls.from_dict(json.loads(raw))
