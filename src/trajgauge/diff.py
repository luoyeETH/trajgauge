"""Noise-aware structural trajectory alignment, divergence locator, and delta attribution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from trajgauge._normalize import canonical_json, normalize_text, normalize_value
from trajgauge.model import Step, StepKind, TokenUsage, Trajectory
from trajgauge.profiler import ProfileReport, profile_trajectory


@dataclass
class ArgDiff:
    """Structured key-level difference between two normalized tool-call argument dicts."""

    added: dict[str, Any] = field(default_factory=dict)
    removed: dict[str, Any] = field(default_factory=dict)
    changed: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.added and not self.removed and not self.changed

    def to_dict(self) -> dict[str, Any]:
        return {
            "added": self.added,
            "removed": self.removed,
            "changed": self.changed,
        }


@dataclass
class AlignedStep:
    """Single row of the Needleman-Wunsch structural alignment."""

    position: int
    status: str  # "match" | "arg_drift" | "tool_switch" | "inserted" | "deleted"
    baseline_step_index: int | None
    candidate_step_index: int | None
    baseline_name: str | None
    candidate_name: str | None
    baseline_kind: str | None
    candidate_kind: str | None
    baseline_tokens: int = 0
    candidate_tokens: int = 0
    token_delta: int = 0
    baseline_usd: float = 0.0
    candidate_usd: float = 0.0
    cost_delta_usd: float = 0.0
    arg_diff: ArgDiff | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "status": self.status,
            "baseline_step_index": self.baseline_step_index,
            "candidate_step_index": self.candidate_step_index,
            "baseline_name": self.baseline_name,
            "candidate_name": self.candidate_name,
            "baseline_kind": self.baseline_kind,
            "candidate_kind": self.candidate_kind,
            "baseline_tokens": self.baseline_tokens,
            "candidate_tokens": self.candidate_tokens,
            "token_delta": self.token_delta,
            "baseline_usd": round(self.baseline_usd, 6),
            "candidate_usd": round(self.candidate_usd, 6),
            "cost_delta_usd": round(self.cost_delta_usd, 6),
            "arg_diff": self.arg_diff.to_dict() if self.arg_diff else None,
            "note": self.note,
        }


@dataclass
class DivergencePoint:
    """Exact first point where candidate trajectory structurally diverged from baseline."""

    alignment_position: int
    kind: str  # "arg_drift" | "tool_switch" | "inserted" | "deleted"
    baseline_step_index: int | None
    candidate_step_index: int | None
    baseline_action: str | None
    candidate_action: str | None
    reason: str
    arg_diff: ArgDiff | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "alignment_position": self.alignment_position,
            "kind": self.kind,
            "baseline_step_index": self.baseline_step_index,
            "candidate_step_index": self.candidate_step_index,
            "baseline_action": self.baseline_action,
            "candidate_action": self.candidate_action,
            "reason": self.reason,
            "arg_diff": self.arg_diff.to_dict() if self.arg_diff else None,
        }


@dataclass
class RegressionFlag:
    """Classified behavioral or efficiency regression."""

    kind: str
    severity: str  # "info" | "warning" | "critical"
    message: str
    baseline_steps: list[int] = field(default_factory=list)
    candidate_steps: list[int] = field(default_factory=list)
    delta: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "message": self.message,
            "baseline_steps": self.baseline_steps,
            "candidate_steps": self.candidate_steps,
            "delta": self.delta,
        }


@dataclass
class ToolCostAttribution:
    """Token and USD delta attributed to a specific tool or final response phase."""

    name: str
    baseline_calls: int
    candidate_calls: int
    baseline_tokens: int
    candidate_tokens: int
    token_delta: int
    baseline_usd: float
    candidate_usd: float
    cost_delta_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "baseline_calls": self.baseline_calls,
            "candidate_calls": self.candidate_calls,
            "baseline_tokens": self.baseline_tokens,
            "candidate_tokens": self.candidate_tokens,
            "token_delta": self.token_delta,
            "baseline_usd": round(self.baseline_usd, 6),
            "candidate_usd": round(self.candidate_usd, 6),
            "cost_delta_usd": round(self.cost_delta_usd, 6),
        }


@dataclass
class DiffReport:
    """Complete structural trajectory diff and regression attribution report."""

    baseline_trace_id: str
    candidate_trace_id: str
    similarity_score: float
    severity: str  # "none" | "info" | "warning" | "critical"
    has_regressions: bool
    first_divergence: DivergencePoint | None
    aligned_steps: list[AlignedStep]
    regressions: list[RegressionFlag]
    baseline_usage: TokenUsage
    candidate_usage: TokenUsage
    token_delta: int
    token_delta_pct: float
    cost_delta_usd: float
    cost_delta_pct: float
    cache_ratio_delta: float
    duration_delta_ms: float
    tool_attribution: list[ToolCostAttribution]
    baseline_profile: ProfileReport
    candidate_profile: ProfileReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_trace_id": self.baseline_trace_id,
            "candidate_trace_id": self.candidate_trace_id,
            "similarity_score": round(self.similarity_score, 4),
            "severity": self.severity,
            "has_regressions": self.has_regressions,
            "first_divergence": self.first_divergence.to_dict() if self.first_divergence else None,
            "aligned_steps": [row.to_dict() for row in self.aligned_steps],
            "regressions": [r.to_dict() for r in self.regressions],
            "baseline_usage": self.baseline_usage.to_dict(),
            "candidate_usage": self.candidate_usage.to_dict(),
            "token_delta": self.token_delta,
            "token_delta_pct": round(self.token_delta_pct, 4),
            "cost_delta_usd": round(self.cost_delta_usd, 6),
            "cost_delta_pct": round(self.cost_delta_pct, 4),
            "cache_ratio_delta": round(self.cache_ratio_delta, 4),
            "duration_delta_ms": round(self.duration_delta_ms, 2),
            "tool_attribution": [a.to_dict() for a in self.tool_attribution],
        }


@dataclass
class _ProjectedAction:
    """Internal normalized structural action with attributed LLM cost."""

    step: Step
    kind: str
    name: str
    norm_args: dict[str, Any]
    args_fingerprint: str
    attributed_tokens: int
    attributed_usd: float


def _diff_dicts(base: dict[str, Any], cand: dict[str, Any]) -> ArgDiff:
    added = {k: cand[k] for k in cand if k not in base}
    removed = {k: base[k] for k in base if k not in cand}
    changed = {
        k: {"baseline": base[k], "candidate": cand[k]}
        for k in base
        if k in cand and base[k] != cand[k]
    }
    return ArgDiff(added=added, removed=removed, changed=changed)


def _project_structural_actions(trajectory: Trajectory) -> tuple[list[_ProjectedAction], dict[str, tuple[int, int, float]]]:
    """Project a trajectory onto its noise-stripped structural decision actions.

    Each `LLM_TURN`'s token & USD cost is attributed to the `TOOL_CALL` step(s)
    triggered by that turn, or tracked under `final_response` when the turn emits
    no tool calls.
    """
    # Map LLM turn step_id -> list of child TOOL_CALL step indices
    turn_to_calls: dict[str, list[int]] = {}
    llm_by_id = {s.step_id: s for s in trajectory.llm_turns}
    last_llm_id: str | None = None

    for s in trajectory.steps:
        if s.kind == StepKind.LLM_TURN:
            last_llm_id = s.step_id
            turn_to_calls.setdefault(s.step_id, [])
        elif s.kind == StepKind.TOOL_CALL:
            owner = s.parent_id if s.parent_id in llm_by_id else last_llm_id
            if owner is not None:
                turn_to_calls.setdefault(owner, []).append(s.index)

    # Compute attributed tokens & USD per tool-call step index
    step_tok: dict[int, int] = {}
    step_usd: dict[int, float] = {}
    # Rollup table: tool_name -> [call_count, tokens, usd]
    rollup: dict[str, list[Any]] = {}

    for turn in trajectory.llm_turns:
        children = turn_to_calls.get(turn.step_id, [])
        if children:
            per_tok = turn.usage.total_tokens / len(children)
            per_usd = turn.usage.estimated_usd / len(children)
            for idx in children:
                step_tok[idx] = step_tok.get(idx, 0) + int(round(per_tok))
                step_usd[idx] = step_usd.get(idx, 0.0) + per_usd
        elif not turn.usage.is_empty:
            entry = rollup.setdefault("final_response", [0, 0, 0.0])
            entry[0] += 1
            entry[1] += turn.usage.total_tokens
            entry[2] += turn.usage.estimated_usd

    structural_steps = [
        s for s in trajectory.steps if s.kind in (StepKind.TOOL_CALL, StepKind.ERROR)
    ]
    # Fallback for pure-LLM trajectories with no tool calls
    if not structural_steps:
        structural_steps = list(trajectory.llm_turns)

    actions: list[_ProjectedAction] = []
    for s in structural_steps:
        if s.kind == StepKind.TOOL_CALL:
            norm = normalize_value(s.arguments)
            norm_dict = norm if isinstance(norm, dict) else {"value": norm}
            tok = step_tok.get(s.index, s.usage.total_tokens)
            usd = step_usd.get(s.index, s.usage.estimated_usd)
            entry = rollup.setdefault(s.name, [0, 0, 0.0])
            entry[0] += 1
            entry[1] += tok
            entry[2] += usd
        elif s.kind == StepKind.ERROR:
            norm_dict = {"error": normalize_text(s.error or s.content)}
            tok = s.usage.total_tokens
            usd = s.usage.estimated_usd
            entry = rollup.setdefault(f"error:{s.name or 'step'}", [0, 0, 0.0])
            entry[0] += 1
            entry[1] += tok
            entry[2] += usd
        else:
            norm_dict = {"content": normalize_text(s.content)}
            tok = s.usage.total_tokens
            usd = s.usage.estimated_usd

        actions.append(
            _ProjectedAction(
                step=s,
                kind=s.kind.value,
                name=s.name or s.kind.value,
                norm_args=norm_dict,
                args_fingerprint=canonical_json(norm_dict),
                attributed_tokens=tok,
                attributed_usd=usd,
            )
        )

    rollup_tuples = {k: (int(v[0]), int(v[1]), float(v[2])) for k, v in rollup.items()}
    return actions, rollup_tuples


def _pair_score(a: _ProjectedAction, b: _ProjectedAction) -> tuple[int, str]:
    """Needleman-Wunsch pair scoring function."""
    if a.kind == b.kind and a.name == b.name:
        if a.args_fingerprint == b.args_fingerprint:
            return 4, "match"
        return 2, "arg_drift"
    if a.kind == b.kind:
        return -1, "tool_switch"
    return -2, "tool_switch"


def _align_actions(
    base_actions: list[_ProjectedAction],
    cand_actions: list[_ProjectedAction],
) -> list[tuple[_ProjectedAction | None, _ProjectedAction | None, str]]:
    """Global Needleman-Wunsch structural alignment of projected actions."""
    m = len(base_actions)
    n = len(cand_actions)
    gap = -2

    dp = [[0] * (n + 1) for _ in range(m + 1)]
    bt = [[""] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = i * gap
        bt[i][0] = "U"
    for j in range(1, n + 1):
        dp[0][j] = j * gap
        bt[0][j] = "L"

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            pair_sc, _ = _pair_score(base_actions[i - 1], cand_actions[j - 1])
            diag = dp[i - 1][j - 1] + pair_sc
            up = dp[i - 1][j] + gap
            left = dp[i][j - 1] + gap

            if diag >= up and diag >= left:
                dp[i][j] = diag
                bt[i][j] = "D"
            elif left >= up:
                dp[i][j] = left
                bt[i][j] = "L"
            else:
                dp[i][j] = up
                bt[i][j] = "U"

    aligned: list[tuple[_ProjectedAction | None, _ProjectedAction | None, str]] = []
    i, j = m, n
    while i > 0 or j > 0:
        move = bt[i][j]
        if move == "D":
            a = base_actions[i - 1]
            b = cand_actions[j - 1]
            _, status = _pair_score(a, b)
            aligned.append((a, b, status))
            i -= 1
            j -= 1
        elif move == "L":
            aligned.append((None, cand_actions[j - 1], "inserted"))
            j -= 1
        else:
            aligned.append((base_actions[i - 1], None, "deleted"))
            i -= 1

    aligned.reverse()
    return aligned


def diff_trajectories(
    baseline: Trajectory,
    candidate: Trajectory,
    *,
    token_regression_threshold: float = 0.20,
    cost_regression_threshold: float = 0.25,
    cache_drop_threshold: float = 0.15,
) -> DiffReport:
    """Perform noise-aware structural diff and regression attribution between two Trajectories."""
    base_prof = profile_trajectory(baseline)
    cand_prof = profile_trajectory(candidate)

    base_actions, base_rollup = _project_structural_actions(baseline)
    cand_actions, cand_rollup = _project_structural_actions(candidate)
    raw_alignment = _align_actions(base_actions, cand_actions)

    aligned_rows: list[AlignedStep] = []
    first_div: DivergencePoint | None = None
    exact_matches = 0
    drift_matches = 0

    switched_pairs: list[tuple[int, int, str, str]] = []
    drifted_pairs: list[tuple[int, int, str]] = []
    inserted_indices: list[int] = []
    deleted_indices: list[int] = []

    for pos, (a, b, status) in enumerate(raw_alignment):
        arg_diff: ArgDiff | None = None
        note = ""
        if status == "match":
            exact_matches += 1
            note = "Identical normalized action"
        elif status == "arg_drift" and a is not None and b is not None:
            drift_matches += 1
            arg_diff = _diff_dicts(a.norm_args, b.norm_args)
            keys = sorted(set(arg_diff.added) | set(arg_diff.removed) | set(arg_diff.changed))
            note = f"Arguments drifted on key(s): {', '.join(keys)}"
            drifted_pairs.append((a.step.index, b.step.index, a.name))
        elif status == "tool_switch" and a is not None and b is not None:
            note = f"Switched from '{a.name}' to '{b.name}'"
            switched_pairs.append((a.step.index, b.step.index, a.name, b.name))
        elif status == "inserted" and b is not None:
            note = f"Extra candidate action '{b.name}'"
            inserted_indices.append(b.step.index)
        elif status == "deleted" and a is not None:
            note = f"Missing baseline action '{a.name}'"
            deleted_indices.append(a.step.index)

        b_tok = a.attributed_tokens if a else 0
        c_tok = b.attributed_tokens if b else 0
        b_usd = a.attributed_usd if a else 0.0
        c_usd = b.attributed_usd if b else 0.0

        row = AlignedStep(
            position=pos,
            status=status,
            baseline_step_index=a.step.index if a else None,
            candidate_step_index=b.step.index if b else None,
            baseline_name=a.name if a else None,
            candidate_name=b.name if b else None,
            baseline_kind=a.kind if a else None,
            candidate_kind=b.kind if b else None,
            baseline_tokens=b_tok,
            candidate_tokens=c_tok,
            token_delta=c_tok - b_tok,
            baseline_usd=b_usd,
            candidate_usd=c_usd,
            cost_delta_usd=c_usd - b_usd,
            arg_diff=arg_diff,
            note=note,
        )
        aligned_rows.append(row)

        if first_div is None and status != "match":
            first_div = DivergencePoint(
                alignment_position=pos,
                kind=status,
                baseline_step_index=row.baseline_step_index,
                candidate_step_index=row.candidate_step_index,
                baseline_action=row.baseline_name,
                candidate_action=row.candidate_name,
                reason=note,
                arg_diff=arg_diff,
            )

    total_aligned = len(aligned_rows)
    if total_aligned == 0:
        similarity = 1.0
    else:
        similarity = (exact_matches + 0.65 * drift_matches) / total_aligned

    # Usage & latency deltas
    base_u = baseline.total_usage
    cand_u = candidate.total_usage
    tok_delta = cand_u.total_tokens - base_u.total_tokens
    tok_pct = (tok_delta / base_u.total_tokens) if base_u.total_tokens > 0 else (1.0 if tok_delta > 0 else 0.0)
    usd_delta = round(cand_u.estimated_usd - base_u.estimated_usd, 6)
    usd_pct = (usd_delta / base_u.estimated_usd) if base_u.estimated_usd > 0 else (1.0 if usd_delta > 0 else 0.0)
    cache_delta = round(cand_prof.cache.cache_hit_ratio - base_prof.cache.cache_hit_ratio, 4)
    dur_delta = round(candidate.total_duration_ms - baseline.total_duration_ms, 2)

    # Tool-level cost/token attribution
    all_tool_names = sorted(set(base_rollup) | set(cand_rollup))
    attribution: list[ToolCostAttribution] = []
    for name in all_tool_names:
        bc, bt, bu = base_rollup.get(name, (0, 0, 0.0))
        cc, ct, cu = cand_rollup.get(name, (0, 0, 0.0))
        attribution.append(
            ToolCostAttribution(
                name=name,
                baseline_calls=bc,
                candidate_calls=cc,
                baseline_tokens=bt,
                candidate_tokens=ct,
                token_delta=ct - bt,
                baseline_usd=bu,
                candidate_usd=cu,
                cost_delta_usd=cu - bu,
            )
        )
    attribution.sort(key=lambda item: (-abs(item.token_delta), item.name))

    # Classify regressions
    regressions: list[RegressionFlag] = []

    if cand_prof.max_loop_cycles > base_prof.max_loop_cycles:
        loop_steps = sorted({idx for lp in cand_prof.loops for idx in lp.step_indices})
        extra = cand_prof.max_loop_cycles - base_prof.max_loop_cycles
        regressions.append(
            RegressionFlag(
                kind="loop_introduced",
                severity="critical",
                message=(
                    f"Introduced {extra} extra tool-call loop cycle(s) "
                    f"(baseline={base_prof.max_loop_cycles}, candidate={cand_prof.max_loop_cycles}) "
                    f"at candidate steps {loop_steps}."
                ),
                candidate_steps=loop_steps,
                delta=extra,
            )
        )

    if switched_pairs:
        first_sw = switched_pairs[0]
        regressions.append(
            RegressionFlag(
                kind="tool_switched",
                severity="critical" if len(switched_pairs) >= 2 else "warning",
                message=(
                    f"Tool choice switched {len(switched_pairs)} time(s); "
                    f"first at base step {first_sw[0]} ('{first_sw[2]}') -> cand step {first_sw[1]} ('{first_sw[3]}')."
                ),
                baseline_steps=[p[0] for p in switched_pairs],
                candidate_steps=[p[1] for p in switched_pairs],
                delta=len(switched_pairs),
            )
        )

    if inserted_indices:
        sev = "critical" if len(inserted_indices) >= 3 else "warning"
        regressions.append(
            RegressionFlag(
                kind="extra_tool_calls",
                severity=sev,
                message=(
                    f"Candidate executed {len(inserted_indices)} extra tool/action step(s) "
                    f"at candidate steps {inserted_indices}."
                ),
                candidate_steps=inserted_indices,
                delta=len(inserted_indices),
            )
        )

    if deleted_indices:
        regressions.append(
            RegressionFlag(
                kind="missing_tool_call",
                severity="warning",
                message=(
                    f"Candidate omitted {len(deleted_indices)} baseline action(s) "
                    f"from baseline steps {deleted_indices}."
                ),
                baseline_steps=deleted_indices,
                delta=-len(deleted_indices),
            )
        )

    if drifted_pairs:
        regressions.append(
            RegressionFlag(
                kind="argument_drift",
                severity="warning",
                message=(
                    f"Tool arguments drifted on {len(drifted_pairs)} aligned call(s): "
                    f"{', '.join(p[2] for p in drifted_pairs)}."
                ),
                baseline_steps=[p[0] for p in drifted_pairs],
                candidate_steps=[p[1] for p in drifted_pairs],
                delta=len(drifted_pairs),
            )
        )

    if base_u.total_tokens > 0 and tok_pct >= token_regression_threshold and tok_delta >= 200:
        sev = "critical" if tok_pct >= 0.50 else "warning"
        regressions.append(
            RegressionFlag(
                kind="token_regression",
                severity=sev,
                message=(
                    f"Total tokens increased by +{tok_delta:,} (+{tok_pct:.1%}) "
                    f"from {base_u.total_tokens:,} to {cand_u.total_tokens:,}."
                ),
                delta=tok_delta,
            )
        )

    if base_u.estimated_usd > 0 and usd_pct >= cost_regression_threshold and usd_delta >= 0.001:
        sev = "critical" if usd_pct >= 0.60 else "warning"
        regressions.append(
            RegressionFlag(
                kind="cost_regression",
                severity=sev,
                message=(
                    f"Estimated cost increased by +${usd_delta:.4f} (+{usd_pct:.1%}) "
                    f"from ${base_u.estimated_usd:.4f} to ${cand_u.estimated_usd:.4f}."
                ),
                delta=usd_delta,
            )
        )

    if (
        len(base_prof.cache.turn_hit_ratios) >= 2
        and len(cand_prof.cache.turn_hit_ratios) >= 2
        and base_prof.cache.cache_hit_ratio >= 0.20
        and cache_delta <= -cache_drop_threshold
    ):
        sev = "critical" if cache_delta <= -0.35 else "warning"
        regressions.append(
            RegressionFlag(
                kind="cache_drop",
                severity=sev,
                message=(
                    f"Prompt-cache hit ratio dropped by {cache_delta:.1%} "
                    f"({base_prof.cache.cache_hit_ratio:.1%} -> {cand_prof.cache.cache_hit_ratio:.1%})."
                ),
                candidate_steps=list(cand_prof.cache.cache_drop_turns),
                delta=cache_delta,
            )
        )

    if cand_prof.error_count > base_prof.error_count:
        extra_errs = cand_prof.error_count - base_prof.error_count
        err_steps = [s.index for s in candidate.error_steps]
        regressions.append(
            RegressionFlag(
                kind="new_error",
                severity="critical",
                message=(
                    f"Candidate introduced {extra_errs} new error step(s) at candidate steps {err_steps}."
                ),
                candidate_steps=err_steps,
                delta=extra_errs,
            )
        )

    # Overall severity rollup
    severities = {r.severity for r in regressions}
    if "critical" in severities:
        overall_sev = "critical"
    elif "warning" in severities:
        overall_sev = "warning"
    elif "info" in severities or first_div is not None:
        overall_sev = "info"
    else:
        overall_sev = "none"

    return DiffReport(
        baseline_trace_id=baseline.trace_id,
        candidate_trace_id=candidate.trace_id,
        similarity_score=similarity,
        severity=overall_sev,
        has_regressions=bool(regressions),
        first_divergence=first_div,
        aligned_steps=aligned_rows,
        regressions=regressions,
        baseline_usage=base_u,
        candidate_usage=cand_u,
        token_delta=tok_delta,
        token_delta_pct=tok_pct,
        cost_delta_usd=usd_delta,
        cost_delta_pct=usd_pct,
        cache_ratio_delta=cache_delta,
        duration_delta_ms=dur_delta,
        tool_attribution=attribution,
        baseline_profile=base_prof,
        candidate_profile=cand_prof,
    )
