"""Coding CLI session JSONL adapter (Claude Code & Codex CLI session logs)."""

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


def _is_claude_code_record(rec: dict[str, Any]) -> bool:
    if any(k in rec for k in ("sessionId", "parentUuid", "costUSD", "cwd", "gitBranch")):
        if rec.get("type") in ("user", "assistant", "system", "summary", "progress") or "message" in rec:
            return True
    if rec.get("type") in ("user", "assistant") and isinstance(rec.get("message"), dict) and "uuid" in rec:
        return True
    return False


def _is_codex_record(rec: dict[str, Any]) -> bool:
    rtype = str(rec.get("type", ""))
    if rtype in ("session_meta", "response_item", "event_msg", "turn_context", "item.completed", "turn.completed"):
        return True
    if rtype in ("function_call", "function_call_output", "custom_tool_call", "custom_tool_call_output"):
        return True
    return False


def is_coding_cli_payload(data: Any) -> bool:
    """Return True if parsed JSON/JSONL matches Claude Code or Codex CLI session logs."""
    records: list[dict[str, Any]] = []
    if isinstance(data, list):
        records = [r for r in data[:15] if isinstance(r, dict)]
    elif isinstance(data, dict):
        if isinstance(data.get("events"), list):
            records = [r for r in data["events"][:15] if isinstance(r, dict)]
        else:
            records = [data]
    return any(_is_claude_code_record(r) or _is_codex_record(r) for r in records)


def _parse_claude_code(records: list[dict[str, Any]], trace_id_hint: str | None) -> Trajectory:
    trace_id = trace_id_hint or "claude-code-session"
    default_model: str | None = None
    steps: list[Step] = []
    tool_use_map: dict[str, tuple[str, str]] = {}  # call_id -> (name, step_id)
    metadata: dict[str, Any] = {"cli": "claude_code"}
    synthetic_ts = 1_700_000_000_000.0

    def next_ts(raw_ts: Any, dur: float = 0.0) -> float:
        nonlocal synthetic_ts
        parsed = parse_timestamp_ms(raw_ts)
        if parsed > 0:
            synthetic_ts = max(synthetic_ts, parsed + dur)
            return parsed
        ts = synthetic_ts
        synthetic_ts += max(dur, 10.0)
        return ts

    for idx, rec in enumerate(records):
        if rec.get("sessionId") and trace_id in ("claude-code-session", trace_id_hint):
            trace_id = str(rec["sessionId"])
        if rec.get("cwd") and "cwd" not in metadata:
            metadata["cwd"] = rec["cwd"]
        if rec.get("gitBranch") and "git_branch" not in metadata:
            metadata["git_branch"] = rec["gitBranch"]

        rtype = str(rec.get("type", "")).lower()
        if rtype in ("summary", "progress", "file-history-snapshot"):
            continue

        msg = rec.get("message") if isinstance(rec.get("message"), dict) else rec
        role = str(msg.get("role") or rtype or "").lower()
        uuid = str(rec.get("uuid") or f"cc-{idx}")
        parent_uuid = rec.get("parentUuid") or None
        dur = float(rec.get("durationMs") or rec.get("duration_ms") or 0.0)
        ts = next_ts(rec.get("timestamp") or rec.get("timestamp_ms"), dur)
        model = str(msg.get("model") or rec.get("model") or default_model or "") or None
        if model and not default_model:
            default_model = model

        content = msg.get("content")
        if role == "system":
            steps.append(
                Step(
                    index=len(steps),
                    step_id=uuid,
                    kind=StepKind.SYSTEM,
                    name="system",
                    timestamp_ms=ts,
                    parent_id=str(parent_uuid) if parent_uuid else None,
                    content=extract_text_content(content),
                )
            )
            continue

        if role == "user":
            if isinstance(content, list):
                user_texts: list[str] = []
                for b_idx, block in enumerate(content):
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        cid = str(block.get("tool_use_id") or "")
                        tname, parent_sid = tool_use_map.get(
                            cid, ("tool", str(parent_uuid) if parent_uuid else "")
                        )
                        raw_res = block.get("content")
                        parsed_res: Any = raw_res
                        if isinstance(raw_res, str):
                            try:
                                parsed_res = json.loads(raw_res)
                            except json.JSONDecodeError:
                                parsed_res = raw_res
                        is_err = bool(block.get("is_error", False))
                        steps.append(
                            Step(
                                index=len(steps),
                                step_id=f"{uuid}:tr-{b_idx}",
                                kind=StepKind.TOOL_RESULT,
                                name=tname,
                                timestamp_ms=ts,
                                duration_ms=dur,
                                parent_id=parent_sid or None,
                                call_id=cid or None,
                                result=parsed_res,
                                content=extract_text_content(raw_res),
                                is_error=is_err,
                                error=extract_text_content(raw_res) if is_err else None,
                            )
                        )
                    elif isinstance(block, dict) and block.get("type") == "text":
                        user_texts.append(str(block.get("text", "")))
                    elif isinstance(block, str):
                        user_texts.append(block)
                if user_texts:
                    steps.append(
                        Step(
                            index=len(steps),
                            step_id=uuid,
                            kind=StepKind.USER,
                            name="user",
                            timestamp_ms=ts,
                            parent_id=str(parent_uuid) if parent_uuid else None,
                            content="\n".join(user_texts),
                        )
                    )
            else:
                steps.append(
                    Step(
                        index=len(steps),
                        step_id=uuid,
                        kind=StepKind.USER,
                        name="user",
                        timestamp_ms=ts,
                        parent_id=str(parent_uuid) if parent_uuid else None,
                        content=extract_text_content(content),
                    )
                )
            continue

        if role == "assistant":
            blocks = content if isinstance(content, list) else [{"type": "text", "text": str(content or "")}]
            text_parts: list[str] = []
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

            for th_idx, thought in enumerate(thinking_parts):
                if thought.strip():
                    steps.append(
                        Step(
                            index=len(steps),
                            step_id=f"{uuid}:thinking-{th_idx}",
                            kind=StepKind.REASONING,
                            name="thinking",
                            model=model,
                            timestamp_ms=ts,
                            parent_id=str(parent_uuid) if parent_uuid else None,
                            content=thought,
                        )
                    )

            raw_usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
            raw_in = int(raw_usage.get("input_tokens") or 0)
            cache_read = int(raw_usage.get("cache_read_input_tokens") or 0)
            cache_create = int(raw_usage.get("cache_creation_input_tokens") or 0)
            out_tok = int(raw_usage.get("output_tokens") or 0)
            cost_usd = float(rec.get("costUSD") or raw_usage.get("cost_usd") or 0.0)
            usage = TokenUsage(
                input_tokens=raw_in + cache_read + cache_create,
                output_tokens=out_tok,
                cached_input_tokens=cache_read,
                estimated_usd=cost_usd,
            ).with_estimated_cost(model)

            steps.append(
                Step(
                    index=len(steps),
                    step_id=uuid,
                    kind=StepKind.LLM_TURN,
                    name="assistant",
                    model=model,
                    timestamp_ms=ts,
                    duration_ms=dur,
                    parent_id=str(parent_uuid) if parent_uuid else None,
                    content="\n".join(p for p in text_parts if p),
                    usage=usage,
                )
            )

            for tu_idx, tu in enumerate(tool_uses):
                cid = str(tu.get("id") or f"{uuid}:tc-{tu_idx}")
                tname = str(tu.get("name") or "tool")
                tc_sid = f"{uuid}:tc-{tu_idx}"
                tool_use_map[cid] = (tname, tc_sid)
                steps.append(
                    Step(
                        index=len(steps),
                        step_id=tc_sid,
                        kind=StepKind.TOOL_CALL,
                        name=tname,
                        model=model,
                        timestamp_ms=ts + dur,
                        duration_ms=float(tu.get("duration_ms") or 0.0),
                        parent_id=uuid,
                        call_id=cid,
                        arguments=coerce_arguments(tu.get("input")),
                    )
                )

    return Trajectory(
        trace_id=trace_id,
        source_format="coding_cli",
        model=default_model,
        agent_name="claude-code",
        steps=steps,
        metadata=metadata,
    )


def _parse_codex_cli(records: list[dict[str, Any]], trace_id_hint: str | None) -> Trajectory:
    trace_id = trace_id_hint or "codex-session"
    default_model: str | None = None
    steps: list[Step] = []
    call_map: dict[str, tuple[str, str, float]] = {}  # call_id -> (name, step_id, ts_ms)
    last_llm_id: str | None = None
    metadata: dict[str, Any] = {"cli": "codex"}
    synthetic_ts = 1_700_000_000_000.0
    prev_cumulative_usage = (0, 0, 0, 0)  # input, cached, output, reasoning

    def next_ts(raw_ts: Any, dur: float = 0.0) -> float:
        nonlocal synthetic_ts
        parsed = parse_timestamp_ms(raw_ts)
        if parsed > 0:
            synthetic_ts = max(synthetic_ts, parsed + dur)
            return parsed
        ts = synthetic_ts
        synthetic_ts += max(dur, 10.0)
        return ts

    for idx, rec in enumerate(records):
        rtype = str(rec.get("type", ""))
        payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else rec
        ts = next_ts(rec.get("timestamp") or payload.get("timestamp"))

        if rtype == "session_meta":
            if payload.get("id"):
                trace_id = str(payload["id"])
            if payload.get("model"):
                default_model = str(payload["model"])
            if payload.get("cwd"):
                metadata["cwd"] = payload["cwd"]
            continue

        if rtype == "turn_context":
            if payload.get("model"):
                default_model = str(payload["model"])
            continue

        if rtype == "event_msg" and payload.get("type") == "token_count":
            info = payload.get("info") if isinstance(payload.get("info"), dict) else payload
            last_usage = info.get("last_token_usage") if isinstance(info.get("last_token_usage"), dict) else None
            total_usage = info.get("total_token_usage") if isinstance(info.get("total_token_usage"), dict) else None
            if last_usage:
                turn_usage = TokenUsage(
                    input_tokens=int(last_usage.get("input_tokens") or 0),
                    output_tokens=int(last_usage.get("output_tokens") or 0),
                    cached_input_tokens=int(last_usage.get("cached_input_tokens") or 0),
                    reasoning_tokens=int(last_usage.get("reasoning_output_tokens") or 0),
                ).with_estimated_cost(default_model)
            elif total_usage:
                cur = (
                    int(total_usage.get("input_tokens") or 0),
                    int(total_usage.get("cached_input_tokens") or 0),
                    int(total_usage.get("output_tokens") or 0),
                    int(total_usage.get("reasoning_output_tokens") or 0),
                )
                turn_usage = TokenUsage(
                    input_tokens=max(cur[0] - prev_cumulative_usage[0], 0),
                    cached_input_tokens=max(cur[1] - prev_cumulative_usage[1], 0),
                    output_tokens=max(cur[2] - prev_cumulative_usage[2], 0),
                    reasoning_tokens=max(cur[3] - prev_cumulative_usage[3], 0),
                ).with_estimated_cost(default_model)
                prev_cumulative_usage = cur
            else:
                turn_usage = TokenUsage()

            if not turn_usage.is_empty:
                # Attach usage to most recent LLM turn that has empty usage, or create an LLM turn
                attached = False
                for s in reversed(steps):
                    if s.kind == StepKind.LLM_TURN and s.usage.is_empty:
                        s.usage = turn_usage
                        attached = True
                        break
                if not attached:
                    sid = f"codex-turn-{len(steps)}"
                    steps.append(
                        Step(
                            index=len(steps),
                            step_id=sid,
                            kind=StepKind.LLM_TURN,
                            name="codex.turn",
                            model=default_model,
                            timestamp_ms=ts,
                            parent_id=last_llm_id,
                            usage=turn_usage,
                        )
                    )
                    last_llm_id = sid
            continue

        ptype = str(payload.get("type") or rtype)
        if ptype == "message":
            role = str(payload.get("role", "")).lower()
            text = extract_text_content(payload.get("content"))
            if role in ("system", "developer"):
                steps.append(
                    Step(
                        index=len(steps),
                        step_id=f"codex-sys-{idx}",
                        kind=StepKind.SYSTEM,
                        name=role,
                        timestamp_ms=ts,
                        content=text,
                    )
                )
            elif role == "user":
                steps.append(
                    Step(
                        index=len(steps),
                        step_id=f"codex-user-{idx}",
                        kind=StepKind.USER,
                        name="user",
                        timestamp_ms=ts,
                        content=text,
                    )
                )
            elif role == "assistant":
                sid = f"codex-llm-{idx}"
                steps.append(
                    Step(
                        index=len(steps),
                        step_id=sid,
                        kind=StepKind.LLM_TURN,
                        name="assistant",
                        model=default_model,
                        timestamp_ms=ts,
                        duration_ms=float(payload.get("duration_ms") or 0.0),
                        parent_id=last_llm_id,
                        content=text,
                    )
                )
                last_llm_id = sid
        elif ptype == "reasoning":
            summary = payload.get("summary") or payload.get("content") or payload.get("text")
            steps.append(
                Step(
                    index=len(steps),
                    step_id=f"codex-reason-{idx}",
                    kind=StepKind.REASONING,
                    name="reasoning",
                    model=default_model,
                    timestamp_ms=ts,
                    parent_id=last_llm_id,
                    content=extract_text_content(summary),
                )
            )
        elif ptype in ("function_call", "custom_tool_call"):
            # Ensure a parent LLM turn exists for this tool call if none yet
            tname = str(payload.get("name") or "tool")
            cid = str(payload.get("call_id") or payload.get("id") or f"call-{idx}")
            raw_args = payload.get("arguments") if "arguments" in payload else payload.get("input")
            sid = f"codex-tc-{idx}"
            call_map[cid] = (tname, sid, ts)
            steps.append(
                Step(
                    index=len(steps),
                    step_id=sid,
                    kind=StepKind.TOOL_CALL,
                    name=tname,
                    model=default_model,
                    timestamp_ms=ts,
                    duration_ms=float(payload.get("duration_ms") or 0.0),
                    parent_id=last_llm_id,
                    call_id=cid,
                    arguments=coerce_arguments(raw_args),
                )
            )
        elif ptype in ("function_call_output", "custom_tool_call_output"):
            cid = str(payload.get("call_id") or "")
            tname, parent_sid, call_ts = call_map.get(cid, ("tool", last_llm_id or "", ts))
            raw_out = payload.get("output")
            parsed_out: Any = raw_out
            is_err = False
            err_msg: str | None = None
            if isinstance(raw_out, str):
                try:
                    parsed_out = json.loads(raw_out)
                except json.JSONDecodeError:
                    parsed_out = raw_out
            if isinstance(parsed_out, dict):
                exit_code = parsed_out.get("metadata", {}).get("exit_code") if isinstance(parsed_out.get("metadata"), dict) else parsed_out.get("exit_code")
                if exit_code is not None and int(exit_code) != 0:
                    is_err = True
                    err_msg = str(parsed_out.get("output") or f"exit_code={exit_code}")
                elif parsed_out.get("error"):
                    is_err = True
                    err_msg = str(parsed_out["error"])
            # Backfill tool call duration from call->output delta
            if cid in call_map and ts > call_ts:
                for s in reversed(steps):
                    if s.step_id == parent_sid and s.duration_ms == 0.0:
                        s.duration_ms = round(ts - call_ts, 3)
                        break
            steps.append(
                Step(
                    index=len(steps),
                    step_id=f"codex-tr-{idx}",
                    kind=StepKind.TOOL_RESULT,
                    name=tname,
                    timestamp_ms=ts,
                    parent_id=parent_sid or None,
                    call_id=cid or None,
                    result=parsed_out,
                    content=extract_text_content(raw_out),
                    is_error=is_err,
                    error=err_msg,
                )
            )

    return Trajectory(
        trace_id=trace_id,
        source_format="coding_cli",
        model=default_model,
        agent_name="codex",
        steps=steps,
        metadata=metadata,
    )


def parse_coding_cli(data: Any, *, trace_id_hint: str | None = None) -> Trajectory:
    """Parse Claude Code or Codex CLI session JSONL logs into a canonical Trajectory."""
    records: list[dict[str, Any]]
    if isinstance(data, list):
        records = [r for r in data if isinstance(r, dict)]
    elif isinstance(data, dict) and isinstance(data.get("events"), list):
        records = [r for r in data["events"] if isinstance(r, dict)]
    elif isinstance(data, dict):
        records = [data]
    else:
        raise TraceParseError("Unsupported coding CLI trace structure")

    if not records:
        raise TraceParseError("No coding CLI session records found")

    if any(_is_codex_record(r) for r in records[:15]):
        traj = _parse_codex_cli(records, trace_id_hint)
    else:
        traj = _parse_claude_code(records, trace_id_hint)

    if not traj.steps:
        raise TraceParseError("No steps could be extracted from coding CLI session")
    return traj
