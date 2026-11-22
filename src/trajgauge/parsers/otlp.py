"""OpenTelemetry (OTLP) GenAI `gen_ai.*` JSON trace adapter."""

from __future__ import annotations

import json
from typing import Any

from trajgauge.model import Step, StepKind, TokenUsage, Trajectory
from trajgauge.parsers._common import (
    TraceParseError,
    coerce_arguments,
    parse_timestamp_ms,
)


def _decode_otlp_value(val: Any) -> Any:
    """Decode OTLP AnyValue wrappers (`stringValue`, `intValue`, etc.)."""
    if not isinstance(val, dict):
        return val
    if "stringValue" in val:
        return val["stringValue"]
    if "intValue" in val:
        try:
            return int(val["intValue"])
        except (TypeError, ValueError):
            return val["intValue"]
    if "doubleValue" in val:
        return float(val["doubleValue"])
    if "boolValue" in val:
        return bool(val["boolValue"])
    if "arrayValue" in val:
        arr = val["arrayValue"]
        values = arr.get("values", []) if isinstance(arr, dict) else []
        return [_decode_otlp_value(v) for v in values]
    if "kvlistValue" in val:
        kv = val["kvlistValue"]
        items = kv.get("values", []) if isinstance(kv, dict) else []
        return {
            str(entry.get("key", "")): _decode_otlp_value(entry.get("value"))
            for entry in items
            if isinstance(entry, dict)
        }
    return val


def _extract_attributes(raw_attrs: Any) -> dict[str, Any]:
    """Convert OTLP `[{key, value}]` attribute list or plain dict to flat dict."""
    if isinstance(raw_attrs, dict):
        return {k: _decode_otlp_value(v) for k, v in raw_attrs.items()}
    if isinstance(raw_attrs, list):
        out: dict[str, Any] = {}
        for item in raw_attrs:
            if isinstance(item, dict) and "key" in item:
                out[str(item["key"])] = _decode_otlp_value(item.get("value"))
        return out
    return {}


def _collect_spans(data: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract flat list of span dicts and resource attributes from OTLP JSON."""
    spans: list[dict[str, Any]] = []
    resource_attrs: dict[str, Any] = {}

    if isinstance(data, dict) and "resourceSpans" in data:
        for res_span in data.get("resourceSpans", []) or []:
            if not isinstance(res_span, dict):
                continue
            res = res_span.get("resource", {})
            if isinstance(res, dict):
                resource_attrs.update(_extract_attributes(res.get("attributes")))
            for scope_span in res_span.get("scopeSpans", []) or []:
                if not isinstance(scope_span, dict):
                    continue
                for span in scope_span.get("spans", []) or []:
                    if isinstance(span, dict):
                        spans.append(span)
    elif isinstance(data, dict) and "spans" in data and isinstance(data["spans"], list):
        spans = [s for s in data["spans"] if isinstance(s, dict)]
        if isinstance(data.get("resource"), dict):
            resource_attrs.update(_extract_attributes(data["resource"].get("attributes")))
    elif isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict) and "resourceSpans" in entry:
                sub_spans, sub_res = _collect_spans(entry)
                spans.extend(sub_spans)
                resource_attrs.update(sub_res)
            elif isinstance(entry, dict) and ("spanId" in entry or "span_id" in entry):
                spans.append(entry)

    return spans, resource_attrs


def is_otlp_payload(data: Any) -> bool:
    """Return True if parsed JSON/JSONL looks like an OTLP GenAI trace."""
    if isinstance(data, dict):
        if "resourceSpans" in data:
            return True
        if isinstance(data.get("spans"), list) and data["spans"]:
            first = data["spans"][0]
            if isinstance(first, dict) and ("spanId" in first or "span_id" in first):
                return True
    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict) and (
            "resourceSpans" in first
            or ("spanId" in first and ("traceId" in first or "startTimeUnixNano" in first))
        ):
            return True
    return False


def parse_otlp(data: Any, *, trace_id_hint: str | None = None) -> Trajectory:
    """Parse OpenTelemetry GenAI JSON spans into a canonical Trajectory."""
    spans, resource_attrs = _collect_spans(data)
    if not spans:
        raise TraceParseError("No OTLP spans found in trace payload")

    # Sort chronologically by start timestamp, preserving original order as tie-breaker
    indexed_spans = list(enumerate(spans))
    indexed_spans.sort(
        key=lambda pair: (
            parse_timestamp_ms(
                pair[1].get("startTimeUnixNano")
                or pair[1].get("start_time_unix_nano")
                or pair[1].get("startTime")
                or pair[1].get("timestamp_ms")
            ),
            pair[0],
        )
    )

    trace_id = trace_id_hint or "otlp-trace"
    agent_name = str(
        resource_attrs.get("service.name")
        or resource_attrs.get("gen_ai.agent.name")
        or ""
    ) or None
    default_model: str | None = None
    steps: list[Step] = []

    for orig_idx, span in indexed_spans:
        span_trace = span.get("traceId") or span.get("trace_id")
        if span_trace and (trace_id == "otlp-trace" or trace_id == trace_id_hint):
            trace_id = str(span_trace)

        span_id = str(span.get("spanId") or span.get("span_id") or f"span-{orig_idx}")
        parent_id = span.get("parentSpanId") or span.get("parent_span_id") or None
        if parent_id == "":
            parent_id = None

        attrs = _extract_attributes(span.get("attributes"))
        span_name = str(span.get("name", ""))
        op_name = str(attrs.get("gen_ai.operation.name", "")).lower()
        model = (
            attrs.get("gen_ai.response.model")
            or attrs.get("gen_ai.request.model")
            or attrs.get("llm.model_name")
        )
        if model:
            model = str(model)
            if not default_model:
                default_model = model

        start_ms = parse_timestamp_ms(
            span.get("startTimeUnixNano")
            or span.get("start_time_unix_nano")
            or span.get("startTime")
            or span.get("timestamp_ms")
        )
        end_ms = parse_timestamp_ms(
            span.get("endTimeUnixNano")
            or span.get("end_time_unix_nano")
            or span.get("endTime")
        )
        duration_ms = max(end_ms - start_ms, 0.0) if end_ms >= start_ms else 0.0

        status = span.get("status") or {}
        status_code = status.get("code") if isinstance(status, dict) else None
        status_msg = status.get("message") if isinstance(status, dict) else None
        is_error = status_code in (2, "ERROR", "STATUS_CODE_ERROR") or bool(
            attrs.get("error.type")
        )
        error_msg = (
            str(status_msg or attrs.get("error.message") or attrs.get("error.type"))
            if is_error
            else None
        )

        # Token usage extraction
        in_tok = int(
            attrs.get("gen_ai.usage.input_tokens")
            or attrs.get("gen_ai.usage.prompt_tokens")
            or 0
        )
        out_tok = int(
            attrs.get("gen_ai.usage.output_tokens")
            or attrs.get("gen_ai.usage.completion_tokens")
            or 0
        )
        cached_tok = int(
            attrs.get("gen_ai.usage.cache_read.input_tokens")
            or attrs.get("gen_ai.usage.cached_input_tokens")
            or attrs.get("gen_ai.usage.prompt_tokens_cached")
            or 0
        )
        # If cache_read was reported separately from uncached input_tokens (Anthropic OTLP style)
        if (
            cached_tok > 0
            and attrs.get("gen_ai.usage.cache_read.input_tokens") is not None
            and str(attrs.get("gen_ai.system", "")).lower() == "anthropic"
            and cached_tok > in_tok
        ):
            in_tok = in_tok + cached_tok
        reasoning_tok = int(
            attrs.get("gen_ai.usage.reasoning_tokens")
            or attrs.get("gen_ai.usage.output_tokens.reasoning")
            or 0
        )
        cost_usd = float(attrs.get("gen_ai.usage.cost_usd") or attrs.get("gen_ai.cost.usd") or 0.0)
        usage = TokenUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_input_tokens=cached_tok,
            reasoning_tokens=reasoning_tok,
            estimated_usd=cost_usd,
        ).with_estimated_cost(model or default_model)

        # Extract span events for content/tool hints
        event_text = ""
        event_reasoning = ""
        for ev in span.get("events", []) or []:
            if not isinstance(ev, dict):
                continue
            ev_name = str(ev.get("name", ""))
            ev_attrs = _extract_attributes(ev.get("attributes"))
            if ev_name in ("gen_ai.choice", "gen_ai.content.completion", "gen_ai.assistant.message"):
                msg = ev_attrs.get("gen_ai.completion") or ev_attrs.get("message") or ev_attrs.get("content")
                if msg:
                    event_text = str(msg)
            elif ev_name in ("gen_ai.reasoning", "gen_ai.thinking"):
                thought = ev_attrs.get("content") or ev_attrs.get("text")
                if thought:
                    event_reasoning = str(thought)
            elif ev_name == "exception":
                is_error = True
                error_msg = str(ev_attrs.get("exception.message") or ev_attrs.get("exception.type") or error_msg or "Exception")

        # Classify span kind
        tool_name = attrs.get("gen_ai.tool.name") or attrs.get("tool.name")
        if op_name in ("execute_tool", "tool", "tool_call") or tool_name is not None:
            tname = str(tool_name or span_name.replace("execute_tool", "").strip() or "tool")
            call_id = str(attrs.get("gen_ai.tool.call.id") or span_id)
            raw_args = attrs.get("gen_ai.tool.call.arguments") or attrs.get("tool.arguments") or {}
            args = coerce_arguments(raw_args)
            call_step = Step(
                index=len(steps),
                step_id=span_id,
                kind=StepKind.TOOL_CALL,
                name=tname,
                model=model,
                timestamp_ms=start_ms,
                duration_ms=duration_ms,
                parent_id=str(parent_id) if parent_id else None,
                call_id=call_id,
                arguments=args,
                is_error=is_error,
                error=error_msg,
                metadata={"span_name": span_name, "operation": op_name or "execute_tool"},
            )
            steps.append(call_step)

            raw_result = attrs.get("gen_ai.tool.call.result")
            if raw_result is None:
                raw_result = attrs.get("tool.result")
            if raw_result is not None or is_error:
                parsed_res = raw_result
                if isinstance(raw_result, str):
                    try:
                        parsed_res = json.loads(raw_result)
                    except json.JSONDecodeError:
                        parsed_res = raw_result
                steps.append(
                    Step(
                        index=len(steps),
                        step_id=f"{span_id}:result",
                        kind=StepKind.TOOL_RESULT,
                        name=tname,
                        model=model,
                        timestamp_ms=end_ms or (start_ms + duration_ms),
                        duration_ms=0.0,
                        parent_id=span_id,
                        call_id=call_id,
                        result=parsed_res,
                        content=str(raw_result) if raw_result is not None else "",
                        is_error=is_error,
                        error=error_msg,
                    )
                )
        elif op_name in ("invoke_agent", "agent.run", "workflow") and usage.is_empty and not event_text:
            # Root wrapper span without direct LLM completion: capture metadata only if it has prompt
            user_prompt = attrs.get("gen_ai.prompt") or attrs.get("gen_ai.user.prompt")
            if user_prompt:
                steps.append(
                    Step(
                        index=len(steps),
                        step_id=span_id,
                        kind=StepKind.USER,
                        name=span_name or "user",
                        timestamp_ms=start_ms,
                        duration_ms=0.0,
                        parent_id=str(parent_id) if parent_id else None,
                        content=str(user_prompt),
                    )
                )
            elif attrs.get("gen_ai.agent.name") and not agent_name:
                agent_name = str(attrs["gen_ai.agent.name"])
        elif op_name in ("reasoning", "thinking"):
            steps.append(
                Step(
                    index=len(steps),
                    step_id=span_id,
                    kind=StepKind.REASONING,
                    name=span_name or "reasoning",
                    model=model,
                    timestamp_ms=start_ms,
                    duration_ms=duration_ms,
                    parent_id=str(parent_id) if parent_id else None,
                    content=str(attrs.get("gen_ai.reasoning.content") or event_reasoning or ""),
                    usage=usage,
                )
            )
        elif is_error and usage.is_empty and not op_name:
            steps.append(
                Step(
                    index=len(steps),
                    step_id=span_id,
                    kind=StepKind.ERROR,
                    name=span_name or "error",
                    model=model,
                    timestamp_ms=start_ms,
                    duration_ms=duration_ms,
                    parent_id=str(parent_id) if parent_id else None,
                    error=error_msg or "Span error",
                    is_error=True,
                )
            )
        else:
            content = str(
                attrs.get("gen_ai.completion")
                or attrs.get("gen_ai.output.text")
                or event_text
                or ""
            )
            if event_reasoning:
                steps.append(
                    Step(
                        index=len(steps),
                        step_id=f"{span_id}:thinking",
                        kind=StepKind.REASONING,
                        name="thinking",
                        model=model,
                        timestamp_ms=start_ms,
                        duration_ms=0.0,
                        parent_id=span_id,
                        content=event_reasoning,
                    )
                )
            steps.append(
                Step(
                    index=len(steps),
                    step_id=span_id,
                    kind=StepKind.LLM_TURN,
                    name=span_name or op_name or "chat",
                    model=model,
                    timestamp_ms=start_ms,
                    duration_ms=duration_ms,
                    parent_id=str(parent_id) if parent_id else None,
                    content=content,
                    error=error_msg,
                    is_error=is_error,
                    usage=usage,
                    metadata={
                        "system": attrs.get("gen_ai.system"),
                        "operation": op_name or "chat",
                        "finish_reasons": attrs.get("gen_ai.response.finish_reasons"),
                    },
                )
            )

    return Trajectory(
        trace_id=trace_id,
        source_format="otlp",
        model=default_model,
        agent_name=agent_name,
        steps=steps,
        metadata={"resource": resource_attrs} if resource_attrs else {},
    )
