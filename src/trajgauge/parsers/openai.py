"""OpenAI Chat Completions & tool-call loop JSON/JSONL trace adapter."""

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


def _extract_openai_usage(raw_usage: dict[str, Any] | None, model: str | None) -> TokenUsage:
    if not isinstance(raw_usage, dict):
        return TokenUsage()
    prompt_tokens = int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0)
    completion_tokens = int(
        raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0
    )
    prompt_details = raw_usage.get("prompt_tokens_details") or raw_usage.get("input_tokens_details") or {}
    comp_details = raw_usage.get("completion_tokens_details") or raw_usage.get("output_tokens_details") or {}
    cached_tokens = int(
        (prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else 0)
        or raw_usage.get("cached_tokens")
        or 0
    )
    reasoning_tokens = int(
        (comp_details.get("reasoning_tokens") if isinstance(comp_details, dict) else 0)
        or raw_usage.get("reasoning_tokens")
        or 0
    )
    cost_usd = float(raw_usage.get("cost_usd") or raw_usage.get("estimated_usd") or 0.0)
    return TokenUsage(
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
        cached_input_tokens=cached_tokens,
        reasoning_tokens=reasoning_tokens,
        estimated_usd=cost_usd,
    ).with_estimated_cost(model)


def is_openai_payload(data: Any) -> bool:
    """Return True if payload matches OpenAI Chat Completions or tool-loop logs."""
    if isinstance(data, dict):
        obj = str(data.get("object", ""))
        if obj.startswith("chat.completion") or obj == "response":
            return True
        if "choices" in data and isinstance(data["choices"], list):
            return True
        if isinstance(data.get("turns"), list) and data["turns"]:
            first = data["turns"][0]
            if isinstance(first, dict) and (
                "choices" in first
                or str(first.get("object", "")).startswith("chat.completion")
                or (isinstance(first.get("response"), dict) and "choices" in first["response"])
            ):
                return True
        if isinstance(data.get("messages"), list) and data["messages"]:
            for msg in data["messages"]:
                if isinstance(msg, dict):
                    if "tool_calls" in msg or msg.get("role") == "tool" or "tool_call_id" in msg:
                        return True
                    # Distinguish from Anthropic content blocks (`tool_use`/`tool_result`)
                    content = msg.get("content")
                    if isinstance(content, list) and any(
                        isinstance(b, dict) and b.get("type") in ("tool_use", "tool_result", "thinking")
                        for b in content
                    ):
                        return False
            if str(data.get("provider", "")).lower() == "openai" or str(data.get("model", "")).startswith(("gpt-", "o1", "o3", "o4")):
                return True
    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict):
            if str(first.get("object", "")).startswith("chat.completion") or "choices" in first:
                return True
            if isinstance(first.get("response"), dict) and "choices" in first["response"]:
                return True
            if any(
                isinstance(item, dict) and ("tool_calls" in item or item.get("role") == "tool")
                for item in data[:10]
            ):
                return True
    return False


def parse_openai(data: Any, *, trace_id_hint: str | None = None) -> Trajectory:
    """Parse OpenAI Chat Completions or tool-call loop logs into a canonical Trajectory."""
    trace_id = trace_id_hint or "openai-trace"
    default_model: str | None = None
    agent_name: str | None = None
    steps: list[Step] = []
    call_id_to_info: dict[str, tuple[str, str]] = {}  # call_id -> (tool_name, step_id)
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

    def append_message(
        msg: dict[str, Any],
        *,
        model: str | None = None,
        usage: TokenUsage | None = None,
        ts_raw: Any = None,
        duration_ms: float = 0.0,
        step_prefix: str = "msg",
        finish_reason: str | None = None,
    ) -> None:
        nonlocal last_llm_step_id, default_model
        role = str(msg.get("role", "")).lower()
        effective_model = model or default_model
        if effective_model and not default_model:
            default_model = effective_model

        ts = next_ts(ts_raw or msg.get("timestamp") or msg.get("created"), duration_ms)
        if role == "system":
            steps.append(
                Step(
                    index=len(steps),
                    step_id=f"{step_prefix}-{len(steps)}",
                    kind=StepKind.SYSTEM,
                    name="system",
                    timestamp_ms=ts,
                    duration_ms=0.0,
                    content=extract_text_content(msg.get("content")),
                )
            )
            return

        if role == "user":
            steps.append(
                Step(
                    index=len(steps),
                    step_id=f"{step_prefix}-{len(steps)}",
                    kind=StepKind.USER,
                    name="user",
                    timestamp_ms=ts,
                    duration_ms=0.0,
                    content=extract_text_content(msg.get("content")),
                )
            )
            return

        if role == "tool":
            call_id = str(msg.get("tool_call_id") or msg.get("call_id") or "")
            tool_name = str(msg.get("name") or "")
            parent_id: str | None = last_llm_step_id
            if call_id and call_id in call_id_to_info:
                known_name, known_step_id = call_id_to_info[call_id]
                if not tool_name:
                    tool_name = known_name
                parent_id = known_step_id
            raw_content = msg.get("content")
            parsed_res: Any = raw_content
            is_error = bool(msg.get("is_error", False))
            err_text: str | None = None
            if isinstance(raw_content, str):
                try:
                    parsed_res = json.loads(raw_content)
                except json.JSONDecodeError:
                    parsed_res = raw_content
            if isinstance(parsed_res, dict) and parsed_res.get("error"):
                is_error = True
                err_text = str(parsed_res["error"])
            steps.append(
                Step(
                    index=len(steps),
                    step_id=f"{step_prefix}-{len(steps)}",
                    kind=StepKind.TOOL_RESULT,
                    name=tool_name or "tool",
                    timestamp_ms=ts,
                    duration_ms=float(msg.get("duration_ms") or duration_ms or 0.0),
                    parent_id=parent_id,
                    call_id=call_id or None,
                    result=parsed_res,
                    content=extract_text_content(raw_content),
                    is_error=is_error,
                    error=err_text,
                )
            )
            return

        if role == "assistant":
            turn_id = f"{step_prefix}-{len(steps)}"
            reasoning_text = msg.get("reasoning_content") or msg.get("reasoning")
            if reasoning_text:
                steps.append(
                    Step(
                        index=len(steps),
                        step_id=f"{turn_id}:reasoning",
                        kind=StepKind.REASONING,
                        name="reasoning",
                        model=effective_model,
                        timestamp_ms=ts,
                        duration_ms=0.0,
                        parent_id=last_llm_step_id,
                        content=str(reasoning_text),
                    )
                )

            turn_usage = usage or _extract_openai_usage(msg.get("usage"), effective_model)
            turn_step = Step(
                index=len(steps),
                step_id=turn_id,
                kind=StepKind.LLM_TURN,
                name="chat.completion",
                model=effective_model,
                timestamp_ms=ts,
                duration_ms=float(msg.get("duration_ms") or duration_ms or 0.0),
                parent_id=last_llm_step_id,
                content=extract_text_content(msg.get("content")),
                usage=turn_usage,
                metadata={"finish_reason": finish_reason} if finish_reason else {},
            )
            steps.append(turn_step)
            last_llm_step_id = turn_id

            tool_calls = msg.get("tool_calls") or []
            if isinstance(msg.get("function_call"), dict):
                tool_calls = [
                    {
                        "id": f"fc-{len(steps)}",
                        "type": "function",
                        "function": msg["function_call"],
                    }
                ]
            for tc_idx, tc in enumerate(tool_calls):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                tname = str(fn.get("name") or tc.get("name") or "tool")
                targs = coerce_arguments(fn.get("arguments") if "arguments" in fn else tc.get("arguments"))
                cid = str(tc.get("id") or f"call-{len(steps)}-{tc_idx}")
                tc_step_id = f"{turn_id}:tc-{tc_idx}"
                call_id_to_info[cid] = (tname, tc_step_id)
                steps.append(
                    Step(
                        index=len(steps),
                        step_id=tc_step_id,
                        kind=StepKind.TOOL_CALL,
                        name=tname,
                        model=effective_model,
                        timestamp_ms=ts + float(msg.get("duration_ms") or duration_ms or 0.0),
                        duration_ms=float(tc.get("duration_ms") or 0.0),
                        parent_id=turn_id,
                        call_id=cid,
                        arguments=targs,
                    )
                )

    def handle_record(rec: dict[str, Any], rec_idx: int) -> None:
        nonlocal trace_id, default_model, agent_name
        if rec.get("trace_id"):
            trace_id = str(rec["trace_id"])
        elif rec.get("id") and trace_id in ("openai-trace", trace_id_hint):
            trace_id = str(rec["id"])
        if rec.get("agent_name"):
            agent_name = str(rec["agent_name"])
        rec_model = rec.get("model")
        if rec_model:
            rec_model = str(rec_model)
            if not default_model:
                default_model = rec_model

        # Request/Response envelope
        if isinstance(rec.get("response"), dict) and "choices" in rec["response"]:
            req = rec.get("request") or {}
            if isinstance(req, dict) and rec_idx == 0:
                for m in req.get("messages", []) or []:
                    if isinstance(m, dict) and m.get("role") in ("system", "user"):
                        append_message(m, model=rec_model, step_prefix=f"req{rec_idx}")
            resp = rec["response"]
            resp_model = str(resp.get("model") or rec_model or default_model or "") or None
            usage = _extract_openai_usage(resp.get("usage"), resp_model)
            dur = float(rec.get("duration_ms") or rec.get("latency_ms") or 0.0)
            ts = rec.get("timestamp_ms") or rec.get("timestamp") or resp.get("created")
            for c_idx, choice in enumerate(resp.get("choices", []) or []):
                if isinstance(choice, dict) and isinstance(choice.get("message"), dict):
                    append_message(
                        choice["message"],
                        model=resp_model,
                        usage=usage if c_idx == 0 else TokenUsage(),
                        ts_raw=ts,
                        duration_ms=dur,
                        step_prefix=f"turn{rec_idx}",
                        finish_reason=choice.get("finish_reason"),
                    )
            for tool_out in rec.get("tool_results", []) or []:
                if isinstance(tool_out, dict):
                    msg = dict(tool_out)
                    msg.setdefault("role", "tool")
                    append_message(msg, model=resp_model, step_prefix=f"tool{rec_idx}")
            return

        # Direct Chat Completion object
        if isinstance(rec.get("choices"), list):
            usage = _extract_openai_usage(rec.get("usage"), rec_model)
            dur = float(rec.get("duration_ms") or rec.get("latency_ms") or 0.0)
            ts = rec.get("timestamp_ms") or rec.get("timestamp") or rec.get("created")
            for c_idx, choice in enumerate(rec["choices"]):
                if isinstance(choice, dict) and isinstance(choice.get("message"), dict):
                    append_message(
                        choice["message"],
                        model=rec_model,
                        usage=usage if c_idx == 0 else TokenUsage(),
                        ts_raw=ts,
                        duration_ms=dur,
                        step_prefix=f"cc{rec_idx}",
                        finish_reason=choice.get("finish_reason"),
                    )
            return

        # Raw message record
        if "role" in rec:
            append_message(
                rec,
                model=rec_model,
                ts_raw=rec.get("timestamp_ms") or rec.get("timestamp"),
                duration_ms=float(rec.get("duration_ms") or 0.0),
                step_prefix=f"m{rec_idx}",
            )
            return

        # Nested turns / messages container
        if isinstance(rec.get("turns"), list):
            for t_idx, turn in enumerate(rec["turns"]):
                if isinstance(turn, dict):
                    handle_record(turn, t_idx)
        elif isinstance(rec.get("messages"), list):
            for m_idx, msg in enumerate(rec["messages"]):
                if isinstance(msg, dict):
                    append_message(msg, model=rec_model, step_prefix=f"m{m_idx}")

    if isinstance(data, dict):
        handle_record(data, 0)
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            if isinstance(item, dict):
                handle_record(item, idx)
    else:
        raise TraceParseError("Unsupported OpenAI trace structure")

    if not steps:
        raise TraceParseError("No OpenAI steps could be extracted from trace")

    return Trajectory(
        trace_id=trace_id,
        source_format="openai",
        model=default_model,
        agent_name=agent_name,
        steps=steps,
    )
