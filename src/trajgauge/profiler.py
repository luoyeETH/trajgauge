"""Cost, loop/thrashing, prompt-cache waste, and context-bloat profiler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from trajgauge._normalize import canonical_json, normalize_value
from trajgauge.model import Step, StepKind, TokenUsage, Trajectory, lookup_model_pricing


@dataclass
class LoopCycle:
    """Detected repeated or oscillating tool-call cycle."""

    kind: str  # "identical_repeat" | "oscillating_cycle"
    pattern: list[str]
    start_step: int
    end_step: int
    step_indices: list[int]
    repetitions: int
    extra_cycles: int
    wasted_tokens: int = 0
    wasted_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "pattern": self.pattern,
            "start_step": self.start_step,
            "end_step": self.end_step,
            "step_indices": self.step_indices,
            "repetitions": self.repetitions,
            "extra_cycles": self.extra_cycles,
            "wasted_tokens": self.wasted_tokens,
            "wasted_usd": self.wasted_usd,
        }


@dataclass
class RedundantRetry:
    """Identical (post-normalization) tool call invoked multiple times."""

    tool_name: str
    step_indices: list[int]
    normalized_args: dict[str, Any]
    count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "step_indices": self.step_indices,
            "normalized_args": self.normalized_args,
            "count": self.count,
        }


@dataclass
class CacheMetrics:
    """Prompt-cache efficiency and missed-cache waste diagnostics."""

    total_input_tokens: int
    cached_input_tokens: int
    uncached_input_tokens: int
    cache_hit_ratio: float
    wasted_uncached_tokens: int
    estimated_missed_savings_usd: float
    turn_hit_ratios: list[float] = field(default_factory=list)
    cache_drop_turns: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_input_tokens": self.total_input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "uncached_input_tokens": self.uncached_input_tokens,
            "cache_hit_ratio": round(self.cache_hit_ratio, 4),
            "wasted_uncached_tokens": self.wasted_uncached_tokens,
            "estimated_missed_savings_usd": round(self.estimated_missed_savings_usd, 6),
            "turn_hit_ratios": [round(r, 4) for r in self.turn_hit_ratios],
            "cache_drop_turns": self.cache_drop_turns,
        }


@dataclass
class ContextGrowthMetrics:
    """Per-turn prompt context growth curve (OLS linear regression)."""

    turn_step_indices: list[int]
    turn_input_tokens: list[int]
    slope_tokens_per_turn: float
    intercept: float
    r_squared: float
    peak_input_tokens: int
    growth_factor: float
    is_bloating: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_step_indices": self.turn_step_indices,
            "turn_input_tokens": self.turn_input_tokens,
            "slope_tokens_per_turn": round(self.slope_tokens_per_turn, 2),
            "intercept": round(self.intercept, 2),
            "r_squared": round(self.r_squared, 4),
            "peak_input_tokens": self.peak_input_tokens,
            "growth_factor": round(self.growth_factor, 3),
            "is_bloating": self.is_bloating,
        }


@dataclass
class ToolStat:
    """Aggregated call count, error count, latency, and redundancy for one tool."""

    name: str
    calls: int
    errors: int
    total_duration_ms: float
    avg_duration_ms: float
    redundant_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "calls": self.calls,
            "errors": self.errors,
            "total_duration_ms": round(self.total_duration_ms, 2),
            "avg_duration_ms": round(self.avg_duration_ms, 2),
            "redundant_calls": self.redundant_calls,
        }


@dataclass
class ProfileFinding:
    """Actionable profiler diagnostic finding."""

    code: str
    severity: str  # "info" | "warning" | "critical"
    message: str
    step_indices: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "step_indices": self.step_indices,
        }


@dataclass
class ProfileReport:
    """Full trajectory efficiency, loop, cache, and context-bloat profile."""

    trace_id: str
    model: str | None
    health_score: float
    grade: str
    total_steps: int
    total_tool_calls: int
    total_llm_turns: int
    error_count: int
    total_usage: TokenUsage
    total_duration_ms: float
    loops: list[LoopCycle]
    max_loop_cycles: int
    redundant_retries: list[RedundantRetry]
    cache: CacheMetrics
    context_growth: ContextGrowthMetrics
    tool_stats: list[ToolStat]
    findings: list[ProfileFinding]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "model": self.model,
            "health_score": round(self.health_score, 2),
            "grade": self.grade,
            "total_steps": self.total_steps,
            "total_tool_calls": self.total_tool_calls,
            "total_llm_turns": self.total_llm_turns,
            "error_count": self.error_count,
            "total_usage": self.total_usage.to_dict(),
            "total_duration_ms": round(self.total_duration_ms, 2),
            "loops": [loop.to_dict() for loop in self.loops],
            "max_loop_cycles": self.max_loop_cycles,
            "redundant_retries": [r.to_dict() for r in self.redundant_retries],
            "cache": self.cache.to_dict(),
            "context_growth": self.context_growth.to_dict(),
            "tool_stats": [t.to_dict() for t in self.tool_stats],
            "findings": [f.to_dict() for f in self.findings],
        }


def _estimate_span_waste(trajectory: Trajectory, start_step: int, end_step: int, extra_ratio: float) -> tuple[int, float]:
    """Estimate wasted tokens and USD across steps in `[start_step, end_step]`."""
    tokens = 0
    usd = 0.0
    # Include the LLM turns that directly produced the repeated tool calls
    seen_steps: set[int] = set()
    for step in trajectory.steps:
        if start_step <= step.index <= end_step:
            seen_steps.add(step.index)
            if step.parent_id:
                parent = trajectory.step_by_id(step.parent_id)
                if parent is not None and parent.index not in seen_steps and parent.index >= max(0, start_step - 2):
                    seen_steps.add(parent.index)
    for idx in seen_steps:
        usage = trajectory.steps[idx].usage
        tokens += usage.total_tokens
        usd += usage.estimated_usd
    return int(round(tokens * extra_ratio)), round(usd * extra_ratio, 6)


def detect_loops(trajectory: Trajectory, *, max_period: int = 4) -> list[LoopCycle]:
    """Detect consecutive identical repeats (period 1) and oscillating cycles (period 2..max_period).

    - Period 1 (`identical_repeat`): same tool + normalized arguments called >= 2 consecutive times,
      OR same tool name called >= 3 consecutive times (even with slightly varying retry args).
    - Period `p` in `2..max_period` (`oscillating_cycle`): repeating tool-name sequence of length `p`
      repeated >= 2 consecutive times (e.g. `read_file -> run_tests -> read_file -> run_tests`).
    """
    calls = trajectory.tool_calls
    n = len(calls)
    if n < 2:
        return []

    sig_exact = [
        (c.name, canonical_json(normalize_value(c.arguments)))
        for c in calls
    ]
    sig_name = [c.name for c in calls]

    loops: list[LoopCycle] = []
    consumed = [False] * n
    i = 0

    while i < n:
        if consumed[i]:
            i += 1
            continue

        # 1. Period-1 exact repeat (same tool & normalized args >= 2x in a row)
        j = i + 1
        while j < n and sig_exact[j] == sig_exact[i]:
            j += 1
        if j - i >= 2:
            reps = j - i
            slice_calls = calls[i:j]
            indices = [c.index for c in slice_calls]
            wasted_tok, wasted_usd = _estimate_span_waste(
                trajectory, indices[0], indices[-1], (reps - 1) / reps
            )
            loops.append(
                LoopCycle(
                    kind="identical_repeat",
                    pattern=[calls[i].name],
                    start_step=indices[0],
                    end_step=indices[-1],
                    step_indices=indices,
                    repetitions=reps,
                    extra_cycles=reps - 1,
                    wasted_tokens=wasted_tok,
                    wasted_usd=wasted_usd,
                )
            )
            for k in range(i, j):
                consumed[k] = True
            i = j
            continue

        # 2. Period 2..max_period oscillating cycle (tool-name pattern repeated >= 2x)
        found_cycle = False
        for period in range(2, max_period + 1):
            if i + 2 * period > n:
                continue
            unit = sig_name[i : i + period]
            # Avoid degenerate all-same-tool unit being classified as oscillating
            if len(set(unit)) == 1:
                continue
            reps = 1
            pos = i + period
            while pos + period <= n and sig_name[pos : pos + period] == unit:
                reps += 1
                pos += period
            if reps >= 2:
                slice_calls = calls[i:pos]
                indices = [c.index for c in slice_calls]
                wasted_tok, wasted_usd = _estimate_span_waste(
                    trajectory, indices[0], indices[-1], (reps - 1) / reps
                )
                loops.append(
                    LoopCycle(
                        kind="oscillating_cycle",
                        pattern=unit,
                        start_step=indices[0],
                        end_step=indices[-1],
                        step_indices=indices,
                        repetitions=reps,
                        extra_cycles=reps - 1,
                        wasted_tokens=wasted_tok,
                        wasted_usd=wasted_usd,
                    )
                )
                for k in range(i, pos):
                    consumed[k] = True
                i = pos
                found_cycle = True
                break
        if found_cycle:
            continue

        # 3. Same tool name called >= 3 consecutive times with varying arguments (thrashing)
        j = i + 1
        while j < n and sig_name[j] == sig_name[i]:
            j += 1
        if j - i >= 3:
            reps = j - i
            slice_calls = calls[i:j]
            indices = [c.index for c in slice_calls]
            wasted_tok, wasted_usd = _estimate_span_waste(
                trajectory, indices[0], indices[-1], (reps - 1) / reps
            )
            loops.append(
                LoopCycle(
                    kind="identical_repeat",
                    pattern=[calls[i].name],
                    start_step=indices[0],
                    end_step=indices[-1],
                    step_indices=indices,
                    repetitions=reps,
                    extra_cycles=reps - 1,
                    wasted_tokens=wasted_tok,
                    wasted_usd=wasted_usd,
                )
            )
            for k in range(i, j):
                consumed[k] = True
            i = j
            continue

        i += 1

    return loops


def detect_redundant_retries(trajectory: Trajectory) -> list[RedundantRetry]:
    """Find identical (normalized) tool+argument invocations repeated anywhere in a run."""
    grouped: dict[tuple[str, str], tuple[dict[str, Any], list[int]]] = {}
    for call in trajectory.tool_calls:
        norm_args = normalize_value(call.arguments)
        key = (call.name, canonical_json(norm_args))
        if key not in grouped:
            grouped[key] = (norm_args if isinstance(norm_args, dict) else {"value": norm_args}, [])
        grouped[key][1].append(call.index)

    retries: list[RedundantRetry] = []
    for (tool_name, _), (norm_args, indices) in grouped.items():
        if len(indices) >= 2:
            retries.append(
                RedundantRetry(
                    tool_name=tool_name,
                    step_indices=indices,
                    normalized_args=norm_args,
                    count=len(indices),
                )
            )
    retries.sort(key=lambda r: r.step_indices[0])
    return retries


def compute_cache_metrics(trajectory: Trajectory) -> CacheMetrics:
    """Compute prompt-cache hit ratio, missed cacheable tokens, and missed USD savings."""
    turns = [s for s in trajectory.llm_turns if s.usage.input_tokens > 0]
    total_in = sum(s.usage.input_tokens for s in turns)
    total_cached = sum(s.usage.cached_input_tokens for s in turns)
    total_uncached = max(total_in - total_cached, 0)
    overall_ratio = (total_cached / total_in) if total_in > 0 else 0.0

    turn_ratios: list[float] = []
    cache_drop_turns: list[int] = []
    wasted_uncached = 0
    missed_savings_usd = 0.0

    prev_input = 0
    prev_ratio = 0.0
    for idx, turn in enumerate(turns):
        cur_in = turn.usage.input_tokens
        cur_cached = turn.usage.cached_input_tokens
        ratio = cur_cached / cur_in if cur_in > 0 else 0.0
        turn_ratios.append(ratio)

        if idx > 0 and prev_input > 0:
            # At minimum, the shared prefix from the previous turn should be cacheable
            expected_cacheable = min(prev_input, cur_in)
            missed = max(expected_cacheable - cur_cached, 0)
            wasted_uncached += missed
            in_rate, cache_rate, _ = lookup_model_pricing(turn.model or trajectory.model)
            missed_savings_usd += missed * max(in_rate - cache_rate, 0.0) / 1_000_000.0

            if (prev_ratio >= 0.40 and ratio < prev_ratio - 0.25) or (
                idx >= 1 and expected_cacheable >= 1000 and ratio < 0.25
            ):
                cache_drop_turns.append(turn.index)

        prev_input = cur_in
        prev_ratio = ratio

    return CacheMetrics(
        total_input_tokens=total_in,
        cached_input_tokens=total_cached,
        uncached_input_tokens=total_uncached,
        cache_hit_ratio=overall_ratio,
        wasted_uncached_tokens=wasted_uncached,
        estimated_missed_savings_usd=missed_savings_usd,
        turn_hit_ratios=turn_ratios,
        cache_drop_turns=cache_drop_turns,
    )


def compute_context_growth(trajectory: Trajectory) -> ContextGrowthMetrics:
    """Fit ordinary least-squares (OLS) slope on per-turn input tokens."""
    turns = [s for s in trajectory.llm_turns if s.usage.input_tokens > 0]
    step_indices = [s.index for s in turns]
    ys = [s.usage.input_tokens for s in turns]
    n = len(ys)
    if n == 0:
        return ContextGrowthMetrics(
            turn_step_indices=[],
            turn_input_tokens=[],
            slope_tokens_per_turn=0.0,
            intercept=0.0,
            r_squared=0.0,
            peak_input_tokens=0,
            growth_factor=1.0,
            is_bloating=False,
        )

    peak = max(ys)
    growth_factor = (peak / ys[0]) if ys[0] > 0 else 1.0
    if n == 1:
        return ContextGrowthMetrics(
            turn_step_indices=step_indices,
            turn_input_tokens=ys,
            slope_tokens_per_turn=0.0,
            intercept=float(ys[0]),
            r_squared=1.0,
            peak_input_tokens=peak,
            growth_factor=growth_factor,
            is_bloating=False,
        )

    xs = list(range(n))
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    ss_xx = sum((x - mean_x) ** 2 for x in xs)
    ss_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    slope = (ss_xy / ss_xx) if ss_xx > 0 else 0.0
    intercept = mean_y - slope * mean_x

    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    r_squared = max(0.0, min(1.0, r_squared))

    is_bloating = n >= 3 and (slope >= 2500.0 or (growth_factor >= 3.0 and slope >= 1000.0))
    return ContextGrowthMetrics(
        turn_step_indices=step_indices,
        turn_input_tokens=ys,
        slope_tokens_per_turn=slope,
        intercept=intercept,
        r_squared=r_squared,
        peak_input_tokens=peak,
        growth_factor=growth_factor,
        is_bloating=is_bloating,
    )


def _compute_tool_stats(
    trajectory: Trajectory,
    redundant_retries: list[RedundantRetry],
) -> list[ToolStat]:
    redundant_counts: dict[str, int] = {}
    for retry in redundant_retries:
        redundant_counts[retry.tool_name] = (
            redundant_counts.get(retry.tool_name, 0) + (retry.count - 1)
        )

    agg: dict[str, list[Any]] = {}
    for step in trajectory.tool_calls:
        entry = agg.setdefault(step.name, [0, 0, 0.0])  # calls, errors, total_dur
        entry[0] += 1
        entry[2] += step.duration_ms
        res = trajectory.find_tool_result(step.call_id) if step.call_id else None
        if step.is_error or (res is not None and res.is_error):
            entry[1] += 1

    stats = [
        ToolStat(
            name=name,
            calls=vals[0],
            errors=vals[1],
            total_duration_ms=vals[2],
            avg_duration_ms=(vals[2] / vals[0]) if vals[0] else 0.0,
            redundant_calls=redundant_counts.get(name, 0),
        )
        for name, vals in agg.items()
    ]
    stats.sort(key=lambda s: (-s.calls, s.name))
    return stats


def _score_to_grade(score: float) -> str:
    if score >= 90.0:
        return "A"
    if score >= 80.0:
        return "B"
    if score >= 70.0:
        return "C"
    if score >= 55.0:
        return "D"
    return "F"


def profile_trajectory(trajectory: Trajectory) -> ProfileReport:
    """Profile a canonical Trajectory for loops, cache waste, context bloat, and health score."""
    loops = detect_loops(trajectory)
    max_loop_cycles = sum(loop.extra_cycles for loop in loops)
    redundant_retries = detect_redundant_retries(trajectory)
    cache = compute_cache_metrics(trajectory)
    context_growth = compute_context_growth(trajectory)
    tool_stats = _compute_tool_stats(trajectory, redundant_retries)

    findings: list[ProfileFinding] = []
    score = 100.0

    # Loop penalties
    for loop in loops:
        penalty = min(12.0 * loop.extra_cycles, 35.0)
        score -= penalty
        sev = "critical" if loop.extra_cycles >= 2 else "warning"
        pat_str = " -> ".join(loop.pattern)
        findings.append(
            ProfileFinding(
                code="loop_thrashing",
                severity=sev,
                message=(
                    f"Detected {loop.kind.replace('_', ' ')} [{pat_str}] x{loop.repetitions} "
                    f"(steps {loop.start_step}..{loop.end_step}, ~{loop.wasted_tokens:,} wasted tokens)."
                ),
                step_indices=list(loop.step_indices),
            )
        )

    # Non-consecutive redundant retry penalties (not already captured inside loops)
    loop_step_set = {idx for lp in loops for idx in lp.step_indices}
    for retry in redundant_retries:
        if all(idx in loop_step_set for idx in retry.step_indices):
            continue
        score -= min(6.0 * (retry.count - 1), 18.0)
        findings.append(
            ProfileFinding(
                code="redundant_retry",
                severity="warning",
                message=(
                    f"Tool '{retry.tool_name}' called {retry.count}x with identical normalized "
                    f"arguments at steps {retry.step_indices}."
                ),
                step_indices=list(retry.step_indices),
            )
        )

    # Prompt-cache waste penalties (only meaningful when multi-turn LLM usage exists)
    if len(cache.turn_hit_ratios) >= 2 and cache.total_input_tokens >= 1000:
        if cache.cache_hit_ratio < 0.30:
            score -= 20.0
            findings.append(
                ProfileFinding(
                    code="cache_waste",
                    severity="critical",
                    message=(
                        f"Low prompt-cache hit ratio ({cache.cache_hit_ratio:.1%}); "
                        f"~{cache.wasted_uncached_tokens:,} cacheable tokens missed "
                        f"(est. ${cache.estimated_missed_savings_usd:.4f} wasted)."
                    ),
                    step_indices=list(cache.cache_drop_turns),
                )
            )
        elif cache.cache_hit_ratio < 0.55 or cache.cache_drop_turns:
            score -= 10.0
            findings.append(
                ProfileFinding(
                    code="cache_waste",
                    severity="warning",
                    message=(
                        f"Suboptimal prompt-cache hit ratio ({cache.cache_hit_ratio:.1%}); "
                        f"cache drops at steps {cache.cache_drop_turns or ['n/a']} "
                        f"(~{cache.wasted_uncached_tokens:,} missed cacheable tokens)."
                    ),
                    step_indices=list(cache.cache_drop_turns),
                )
            )

    # Context growth bloat penalties
    if context_growth.is_bloating:
        penalty = 18.0 if context_growth.slope_tokens_per_turn >= 5000.0 else 10.0
        score -= penalty
        findings.append(
            ProfileFinding(
                code="context_bloat",
                severity="critical" if penalty >= 18.0 else "warning",
                message=(
                    f"Context bloat detected: +{context_growth.slope_tokens_per_turn:,.0f} "
                    f"tokens/turn (R²={context_growth.r_squared:.2f}, "
                    f"peak={context_growth.peak_input_tokens:,}, "
                    f"{context_growth.growth_factor:.1f}x initial)."
                ),
                step_indices=list(context_growth.turn_step_indices),
            )
        )

    # Error step penalties
    err_steps = trajectory.error_steps
    if err_steps:
        score -= min(8.0 * len(err_steps), 24.0)
        findings.append(
            ProfileFinding(
                code="tool_errors",
                severity="critical" if len(err_steps) >= 2 else "warning",
                message=f"{len(err_steps)} error step(s) occurred at indices {[s.index for s in err_steps]}.",
                step_indices=[s.index for s in err_steps],
            )
        )

    score = max(0.0, min(100.0, round(score, 2)))
    return ProfileReport(
        trace_id=trajectory.trace_id,
        model=trajectory.model,
        health_score=score,
        grade=_score_to_grade(score),
        total_steps=len(trajectory.steps),
        total_tool_calls=len(trajectory.tool_calls),
        total_llm_turns=len(trajectory.llm_turns),
        error_count=len(err_steps),
        total_usage=trajectory.total_usage,
        total_duration_ms=trajectory.total_duration_ms,
        loops=loops,
        max_loop_cycles=max_loop_cycles,
        redundant_retries=redundant_retries,
        cache=cache,
        context_growth=context_growth,
        tool_stats=tool_stats,
        findings=findings,
    )
