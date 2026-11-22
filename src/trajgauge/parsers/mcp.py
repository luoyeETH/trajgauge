"""Model Context Protocol (MCP) JSON-RPC 2.0 cassette and JSONL trace adapter."""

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


def _is_jsonrpc_obj(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    if obj.get("jsonrpc") == "2.0":
        return True
    method = str(obj.get("method", ""))
    if method.startswith(("tools/", "resources/", "prompts/", "sampling/", "notifications/", "initialize")):
        return True
    return False


def is_mcp_payload(data: Any) -> bool:
    """Return True if parsed JSON/JSONL represents an MCP JSON-RPC 2.0 trace or cassette."""
    if isinstance(data, dict):
        if _is_jsonrpc_obj(data):
            return True
        for key in ("entries", "interactions", "records", "messages", "cassette"):
            items = data.get(key)
            if isinstance(items, list) and items:
                for item in items[:5]:
                    if not isinstance(item, dict):
                        continue
                    if _is_jsonrpc_obj(item) or _is_jsonrpc_obj(item.get("request")) or _is_jsonrpc_obj(item.get("response")):
                        return True
        if str(data.get("protocol", "")).lower() == "mcp" or "mcp_version" in data:
            return True
    if isinstance(data, list) and data:
        for item in data[:10]:
            if isinstance(item, dict) and (
                _is_jsonrpc_obj(item)
                or _is_jsonrpc_obj(item.get("request"))
                or _is_jsonrpc_obj(item.get("response"))
            ):
                return True
    return False


def _extract_mcp_result(result: Any) -> tuple[Any, str, bool, str | None]:
    """Extract (structured_result, text, is_error, error_msg) from an MCP response result."""
    if not isinstance(result, dict):
        return result, str(result) if result is not None else "", False, None
    is_error = bool(result.get("isError") or result.get("is_error"))
    content = result.get("content")
    text = extract_text_content(content) if content is not None else ""
    if not text and "structuredContent" in result:
        text = json.dumps(result["structuredContent"], ensure_ascii=False)
    if not text and "contents" in result:
        text = extract_text_content(result["contents"])
    parsed_res: Any = result.get("structuredContent", result)
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict) and content[0].get("type") == "text":
        raw_txt = str(content[0].get("text", ""))
        try:
            parsed_res = json.loads(raw_txt)
        except json.JSONDecodeError:
            parsed_res = raw_txt
        text = raw_txt
    err_msg = text or "MCP tool returned isError=true" if is_error else None
    return parsed_res, text, is_error, err_msg


def parse_mcp(data: Any, *, trace_id_hint: str | None = None) -> Trajectory:
    """Parse MCP JSON-RPC 2.0 cassettes or JSONL logs into a canonical Trajectory."""
    trace_id = trace_id_hint or "mcp-trace"
    agent_name: str | None = None
    default_model: str | None = None
    metadata: dict[str, Any] = {}

    raw_items: list[dict[str, Any]] = []
    if isinstance(data, dict):
        if data.get("trace_id"):
            trace_id = str(data["trace_id"])
        if data.get("server_name") or data.get("agent_name"):
            agent_name = str(data.get("agent_name") or data.get("server_name"))
        if data.get("protocol"):
            metadata["protocol"] = data["protocol"]
        for key in ("entries", "interactions", "records", "messages", "cassette"):
            if isinstance(data.get(key), list):
                raw_items = [x for x in data[key] if isinstance(x, dict)]
                break
        if not raw_items and _is_jsonrpc_obj(data):
            raw_items = [data]
    elif isinstance(data, list):
        raw_items = [x for x in data if isinstance(x, dict)]
    else:
        raise TraceParseError("Unsupported MCP trace structure")

    if not raw_items:
        raise TraceParseError("No MCP JSON-RPC records found in trace")

    steps: list[Step] = []
    # Map JSON-RPC id -> (call_step_index, step_id, tool_name, request_ts_ms, method)
    pending_calls: dict[str, tuple[int, str, str, float, str]] = {}
    synthetic_ts = 1_700_000_000_000.0
    last_step_id: str | None = None

    def next_ts(raw_ts: Any, duration: float = 0.0) -> float:
        nonlocal synthetic_ts
        parsed = parse_timestamp_ms(raw_ts)
        if parsed > 0:
            synthetic_ts = max(synthetic_ts, parsed + duration)
            return parsed
        ts = synthetic_ts
        synthetic_ts += max(duration, 10.0)
        return ts

    def handle_request(req: dict[str, Any], ts_raw: Any, duration_ms: float) -> str | None:
        nonlocal last_step_id, default_model
        method = str(req.get("method", ""))
        params = req.get("params") if isinstance(req.get("params"), dict) else {}
        rpc_id = req.get("id")
        call_id = str(rpc_id) if rpc_id is not None else f"rpc-{len(steps)}"
        ts = next_ts(ts_raw or req.get("timestamp_ms") or req.get("timestamp"), duration_ms)

        if method == "sampling/createMessage":
            model = str(params.get("modelPreferences", {}).get("hints", [{}])[0].get("name", "")) or None
            if model and not default_model:
                default_model = model
            step_id = f"mcp-llm-{len(steps)}"
            steps.append(
                Step(
                    index=len(steps),
                    step_id=step_id,
                    kind=StepKind.LLM_TURN,
                    name="sampling/createMessage",
                    model=model,
                    timestamp_ms=ts,
                    duration_ms=duration_ms,
                    parent_id=last_step_id,
                    call_id=call_id,
                    content=extract_text_content(params.get("messages")),
                    metadata={"rpc_method": method},
                )
            )
            pending_calls[call_id] = (len(steps) - 1, step_id, method, ts, method)
            last_step_id = step_id
            return step_id

        if method == "tools/call":
            tool_name = str(params.get("name") or "unknown_tool")
            tool_args = coerce_arguments(params.get("arguments"))
        elif method.startswith("notifications/"):
            # Record lightweight metadata step only for error notifications
            return None
        else:
            tool_name = f"mcp:{method}" if method else "mcp:request"
            tool_args = dict(params)

        step_id = f"mcp-call-{len(steps)}"
        steps.append(
            Step(
                index=len(steps),
                step_id=step_id,
                kind=StepKind.TOOL_CALL,
                name=tool_name,
                timestamp_ms=ts,
                duration_ms=duration_ms,
                parent_id=last_step_id,
                call_id=call_id,
                arguments=tool_args,
                metadata={"rpc_method": method, "rpc_id": rpc_id},
            )
        )
        pending_calls[call_id] = (len(steps) - 1, step_id, tool_name, ts, method)
        last_step_id = step_id
        return step_id

    def handle_response(resp: dict[str, Any], ts_raw: Any, duration_ms: float) -> None:
        nonlocal last_step_id, default_model
        rpc_id = resp.get("id")
        call_id = str(rpc_id) if rpc_id is not None else ""
        matched = pending_calls.pop(call_id, None)
        ts = next_ts(ts_raw or resp.get("timestamp_ms") or resp.get("timestamp"), 0.0)

        err_obj = resp.get("error")
        is_rpc_err = isinstance(err_obj, dict)
        rpc_err_msg = None
        if is_rpc_err:
            code = err_obj.get("code", "")
            msg = err_obj.get("message", "JSON-RPC error")
            rpc_err_msg = f"[{code}] {msg}" if code != "" else str(msg)

        if matched is not None:
            call_idx, parent_sid, tool_name, req_ts, method = matched
            computed_dur = duration_ms if duration_ms > 0 else max(ts - req_ts, 0.0)
            if computed_dur > 0 and steps[call_idx].duration_ms == 0.0:
                steps[call_idx].duration_ms = round(computed_dur, 3)

            if method == "sampling/createMessage":
                res = resp.get("result") or {}
                if isinstance(res, dict):
                    model = res.get("model")
                    if model:
                        steps[call_idx].model = str(model)
                        if not default_model:
                            default_model = str(model)
                    steps[call_idx].content = extract_text_content(res.get("content"))
                    raw_usage = res.get("usage")
                    if isinstance(raw_usage, dict):
                        steps[call_idx].usage = TokenUsage(
                            input_tokens=int(raw_usage.get("input_tokens") or raw_usage.get("prompt_tokens") or 0),
                            output_tokens=int(raw_usage.get("output_tokens") or raw_usage.get("completion_tokens") or 0),
                            cached_input_tokens=int(raw_usage.get("cached_input_tokens") or 0),
                        ).with_estimated_cost(steps[call_idx].model or default_model)
                if is_rpc_err:
                    steps[call_idx].is_error = True
                    steps[call_idx].error = rpc_err_msg
                return
        else:
            parent_sid = last_step_id
            tool_name = "mcp:response"
            method = ""

        if is_rpc_err:
            res_step_id = f"mcp-err-{len(steps)}"
            steps.append(
                Step(
                    index=len(steps),
                    step_id=res_step_id,
                    kind=StepKind.TOOL_RESULT,
                    name=tool_name,
                    timestamp_ms=ts,
                    duration_ms=0.0,
                    parent_id=parent_sid,
                    call_id=call_id or None,
                    result=err_obj,
                    content=rpc_err_msg or "",
                    error=rpc_err_msg,
                    is_error=True,
                )
            )
            last_step_id = res_step_id
            return

        parsed_res, text, is_tool_err, tool_err_msg = _extract_mcp_result(resp.get("result"))
        res_step_id = f"mcp-res-{len(steps)}"
        steps.append(
            Step(
                index=len(steps),
                step_id=res_step_id,
                kind=StepKind.TOOL_RESULT,
                name=tool_name,
                timestamp_ms=ts,
                duration_ms=0.0,
                parent_id=parent_sid,
                call_id=call_id or None,
                result=parsed_res,
                content=text,
                error=tool_err_msg,
                is_error=is_tool_err,
            )
        )
        last_step_id = res_step_id

    for item in raw_items:
        dur = float(item.get("duration_ms") or item.get("latency_ms") or 0.0)
        ts = item.get("timestamp_ms") or item.get("timestamp")
        # Paired cassette entry {request: {...}, response: {...}}
        if isinstance(item.get("request"), dict):
            handle_request(item["request"], ts, dur)
            if isinstance(item.get("response"), dict):
                resp_ts = item.get("response_timestamp_ms") or (
                    (parse_timestamp_ms(ts) + dur) if parse_timestamp_ms(ts) > 0 and dur > 0 else None
                )
                handle_response(item["response"], resp_ts, dur)
            continue

        # Streamed JSON-RPC envelope {direction: "client->server", message: {...}}
        msg = item.get("message") if isinstance(item.get("message"), dict) else item
        if "method" in msg:
            handle_request(msg, ts, dur)
        elif "result" in msg or "error" in msg:
            handle_response(msg, ts, dur)

    if not steps:
        raise TraceParseError("No MCP steps could be extracted from trace")

    return Trajectory(
        trace_id=trace_id,
        source_format="mcp",
        model=default_model,
        agent_name=agent_name,
        steps=steps,
        metadata=metadata,
    )
