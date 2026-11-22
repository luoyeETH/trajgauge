"""Anthropic Messages API (`tool_use` / `tool_result` / `thinking`) trace adapter."""

from __future__ import annotations

import json
from typing import Any

from trajgauge.model import Step, StepKind, TokenUsage, Trajectory
from trajgauge.parsers._common import (
    TraceParseError,
    coerce_arguments,
    extract_text_content,
    parse_timestamp_ms,
)


def _extract_anthropic_usage(raw_usage: dict[str, Any] | None, model: str | None) -> TokenUsage:
    """Normalize Anthropic usage into canonical TokenUsage.

    Anthropic reports `input_tokens` as non-cached input tokens, separately from
    `cache_read_input_tokens` and `cache_creation_input_tokens`. Canonical
    `input_tokens` is the total prompt size processed (`raw + cache_read + cache_creation`)
    so `cache_hit_ratio = cached_input_tokens / input_tokens` is apples-to-apples.
    """
    if not isinstance(raw_usage, dict):
        return TokenUsage()
    raw_input = int(raw_usage.get("input_tokens") or 0)
    cache_read = int(raw_usage.get("cache_read_input_tokens") or 0)
    cache_create = int(raw_usage.get("cache_creation_input_tokens") or 0)
    total_input = raw_input + cache_read + cache_create
    output_tokens = int(raw_usage.get("output_tokens") or 0)
    reasoning_tokens = int(raw_usage.get("thinking_tokens") or raw_usage.get("reasoning_tokens") or 0)
    cost_usd = float(raw_usage.get("cost_usd") or raw_usage.get("estimated_usd") or 0.0)
    return TokenUsage(
        input_tokens=total_input,
        output_tokens=output_tokens,
        cached_input_tokens=cache_read,
        reasoning_tokens=reasoning_tokens,
        estimated_usd=cost_usd,
    ).with_estimated_cost(model)


def _has_anthropic_blocks(content: Any) -> bool:
    if not isinstance(content, list):
        return False
    return any(
        isinstance(b, dict) and b.get("type") in ("tool_use", "tool_result", "thinking")
        for b in content
    )


def is_anthropic_payload(data: Any) -> bool:
    """Return True if payload looks like Anthropic Messages API logs."""
    if isinstance(data, dict):
        if data.get("type") == "message" and isinstance(data.get("content"), list):
            return True
        if str(data.get("provider", "")).lower() == "anthropic":
            return True
        if isinstance(data.get("turns"), list):
            for turn in data["turns"][:5]:
                if isinstance(turn, dict):
                    if turn.get("type") == "message" or _has_anthropic_blocks(turn.get("content")):
                        return True
                    resp = turn.get("response")
                    if isinstance(resp, dict) and (
                        resp.get("type") == "message" or _has_anthropic_blocks(resp.get("content"))
                    ):
                        return True
        if isinstance(data.get("messages"), list):
            for msg in data["messages"][:10]:
                if isinstance(msg, dict) and _has_anthropic_blocks(msg.get("content")):
                    return True
    if isinstance(data, list) and data:
        for item in data[:10]:
            if isinstance(item, dict):
                if item.get("type") == "message" and isinstance(item.get("content"), list):
                    return True
                if _has_anthropic_blocks(item.get("content")):
                    return True
                if isinstance(item.get("usage"), dict) and (
                    "cache_read_input_tokens" in item["usage"]
                    or "cache_creation_input_tokens" in item["usage"]
                ):
                    return True
    return False


def parse_anthropic(data: Any, *, trace_id_hint: str | None = None) -> Trajectory:
    """Parse Anthropic Messages API JSON/JSONL logs into a canonical Trajectory."""
    trace_id = trace_id_hint or "anthropic-trace"
    default_model: str | None = None
    agent_name: str | None = None
    steps: list[Step] = []
    tool_use_map: dict[str, tuple[str, str]] = {}  # tool_use_id -> (name, step_id)
    last_llm_step_id: str | None = None
    synthetic_ts = 1_700_000_000_000.0

    def next_ts(raw_ts: Any, duration: float = 0.0) -> float:
        nonlocal synthetic_ts
        parsed = parse_timestamp_ms(raw_ts)
        if parsed > 0:
            synthetic_ts = max(synthetic_ts, parsed + duration)
            return parsed
        ts = synthetic_ts
        synthetic_ts += max(duration, 10.0)
        return ts

    def process_message(
        msg: dict[str, Any],
        *,
        model: str | None = None,
        usage_raw: dict[str, Any] | None = None,
        ts_raw: Any = None,
        duration_ms: float = 0.0,
        prefix: str = "ant",
    ) -> None:
        nonlocal last_llm_step_id, default_model
        role = str(msg.get("role", "assistant")).lower()
        effective_model = str(msg.get("model") or model or default_model or "") or None
        if effective_model and not default_model:
            default_model = effective_model

        content = msg.get("content")
        ts = next_ts(ts_raw or msg.get("timestamp_ms") or msg.get("timestamp"), duration_ms)
        dur = float(msg.get("duration_ms") or duration_ms or 0.0)

        if role == "system":
            steps.append(
                Step(
                    index=len(steps),
                    step_id=f"{prefix}-{len(steps)}",
                    kind=StepKind.SYSTEM,
                    name="system",
                    timestamp_ms=ts,
                    content=extract_text_content(content),
                )
            )
            return

        if role == "user":
            if isinstance(content, list):
                text_parts: list[str] = []
                for b_idx, block in enumerate(content):
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        cid = str(block.get("tool_use_id") or "")
                        tname, parent_sid = tool_use_map.get(cid, ("tool", last_llm_step_id or ""))
                        raw_res = block.get("content")
                        parsed_res: Any = raw_res
                        if isinstance(raw_res, str):
                            try:
                                parsed_res = json.loads(raw_res)
                            except json.JSONDecodeError:
                                parsed_res = raw_res
                        is_err = bool(block.get("is_error", False))
                        err_msg = extract_text_content(raw_res) if is_err else None
                        steps.append(
                            Step(
                                index=len(steps),
                                step_id=f"{prefix}-tr-{len(steps)}-{b_idx}",
                                kind=StepKind.TOOL_RESULT,
                                name=tname,
                                timestamp_ms=ts,
                                duration_ms=float(block.get("duration_ms") or 0.0),
                                parent_id=parent_sid or None,
                                call_id=cid or None,
                                result=parsed_res,
                                content=extract_text_content(raw_res),
                                is_error=is_err,
                                error=err_msg,
                            )
                        )
                    elif isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(str(block.get("text", "")))
                    elif isinstance(block, str):
                        text_parts.append(block)
                if text_parts:
                    steps.append(
                        Step(
                            index=len(steps),
                            step_id=f"{prefix}-u-{len(steps)}",
                            kind=StepKind.USER,
                            name="user",
                            timestamp_ms=ts,
                            content="\n".join(text_parts),
                        )
                    )
            else:
                steps.append(
                    Step(
                        index=len(steps),
                        step_id=f"{prefix}-u-{len(steps)}",
                        kind=StepKind.USER,
                        name="user",
                        timestamp_ms=ts,
                        content=extract_text_content(content),
                    )
                )
            return

        # Assistant / Message response
        blocks = content if isinstance(content, list) else [{"type": "text", "text": str(content or "")}]
        text_parts = []
        thinking_parts: list[str] = []
        tool_uses: list[dict[str, Any]] = []
        for block in blocks:
            if not isinstance(block, dict):
                text_parts.append(str(block))
                continue
            btype = block.get("type")
            if btype == "thinking":
                thinking_parts.append(str(block.get("thinking") or block.get("text") or ""))
            elif btype == "text":
                text_parts.append(str(block.get("text") or ""))
            elif btype == "tool_use":
                tool_uses.append(block)

        turn_id = str(msg.get("id") or f"{prefix}-llm-{len(steps)}")
        if steps and any(s.step_id == turn_id for s in steps):
            turn_id = f"{turn_id}-{len(steps)}"

        for th_idx, thought in enumerate(thinking_parts):
            if thought.strip():
                steps.append(
                    Step(
                        index=len(steps),
                        step_id=f"{turn_id}:thinking-{th_idx}",
                        kind=StepKind.REASONING,
                        name="thinking",
                        model=effective_model,
                        timestamp_ms=ts,
                        parent_id=last_llm_step_id,
                        content=thought,
                    )
                )

        usage = _extract_anthropic_usage(usage_raw or msg.get("usage"), effective_model)
        steps.append(
            Step(
                index=len(steps),
                step_id=turn_id,
                kind=StepKind.LLM_TURN,
                name="messages.create",
                model=effective_model,
                timestamp_ms=ts,
                duration_ms=dur,
                parent_id=last_llm_step_id,
                content="\n".join(p for p in text_parts if p),
                usage=usage,
                metadata={"stop_reason": msg.get("stop_reason")} if msg.get("stop_reason") else {},
            )
        )
        last_llm_step_id = turn_id

        for tu_idx, tu in enumerate(tool_uses):
            cid = str(tu.get("id") or f"toolu-{len(steps)}-{tu_idx}")
            tname = str(tu.get("name") or "tool")
            tc_step_id = f"{turn_id}:tu-{tu_idx}"
            tool_use_map[cid] = (tname, tc_step_id)
            steps.append(
                Step(
                    index=len(steps),
                    step_id=tc_step_id,
                    kind=StepKind.TOOL_CALL,
                    name=tname,
                    model=effective_model,
                    timestamp_ms=ts + dur,
                    duration_ms=float(tu.get("duration_ms") or 0.0),
                    parent_id=turn_id,
                    call_id=cid,
                    arguments=coerce_arguments(tu.get("input")),
                )
            )

    def handle_entry(entry: dict[str, Any], idx: int) -> None:
        nonlocal trace_id, default_model, agent_name
        if entry.get("trace_id"):
            trace_id = str(entry["trace_id"])
        elif entry.get("id") and trace_id in ("anthropic-trace", trace_id_hint):
            trace_id = str(entry["id"])
        if entry.get("agent_name"):
            agent_name = str(entry["agent_name"])
        if entry.get("model") and not default_model:
            default_model = str(entry["model"])

        if isinstance(entry.get("response"), dict) and "content" in entry["response"]:
            req = entry.get("request") or {}
            if isinstance(req, dict) and idx == 0 and isinstance(req.get("messages"), list):
                for m in req["messages"]:
                    if isinstance(m, dict) and m.get("role") in ("system", "user"):
                        process_message(m, prefix=f"req{idx}")
            resp = entry["response"]
            process_message(
                resp,
                model=entry.get("model"),
                usage_raw=resp.get("usage") or entry.get("usage"),
                ts_raw=entry.get("timestamp_ms") or entry.get("timestamp"),
                duration_ms=float(entry.get("duration_ms") or entry.get("latency_ms") or 0.0),
                prefix=f"t{idx}",
            )
            return

        if isinstance(entry.get("turns"), list):
            for t_idx, turn in enumerate(entry["turns"]):
                if isinstance(turn, dict):
                    handle_entry(turn, t_idx)
            return

        if isinstance(entry.get("messages"), list):
            for m_idx, msg in enumerate(entry["messages"]):
                if isinstance(msg, dict):
                    process_message(msg, model=entry.get("model"), prefix=f"m{m_idx}")
            return

        if "content" in entry or "role" in entry:
            process_message(
                entry,
                model=entry.get("model"),
                usage_raw=entry.get("usage"),
                ts_raw=entry.get("timestamp_ms") or entry.get("timestamp"),
                duration_ms=float(entry.get("duration_ms") or 0.0),
                prefix=f"e{idx}",
            )

    if isinstance(data, dict):
        handle_entry(data, 0)
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            if isinstance(item, dict):
                handle_entry(item, idx)
    else:
        raise TraceParseError("Unsupported Anthropic trace structure")

    if not steps:
        raise TraceParseError("No Anthropic steps could be extracted from trace")

    return Trajectory(
        trace_id=trace_id,
        source_format="anthropic",
        model=default_model,
        agent_name=agent_name,
        steps=steps,
    )
