"""Deterministic mock-tool runtime, trajectory recorder, and CI test assertion helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from trajgauge.assertions import CheckReport, Contract
from trajgauge.diff import DiffReport, diff_trajectories
from trajgauge.model import Step, StepKind, TokenUsage, Trajectory
from trajgauge.profiler import ProfileReport, profile_trajectory


@dataclass
class ToolFault:
    """Scripted tool fault injected deterministically by MockToolRuntime."""

    message: str
    code: str = "TOOL_ERROR"
    latency_ms: float = 25.0


@dataclass
class _MockToolSpec:
    name: str
    handler: Callable[[dict[str, Any], int], Any] | None = None
    returns: Any = None
    sequence: list[Any] | None = None
    latency_ms: float = 20.0
    fault_on_calls: set[int] = field(default_factory=set)
    fault_message: str = "Simulated tool failure"


class MockToolRuntime:
    """Deterministic local mock-tool runtime that records a canonical Trajectory.

    Designed for zero-API-key agent CI regression tests: script tool outputs,
    deterministic latencies, and transient/permanent faults while capturing
    exact causal parent links, token usage, and timing spans.
    """

    def __init__(
        self,
        trace_id: str = "sim-trace",
        *,
        model: str = "claude-sonnet-4",
        agent_name: str = "simulated-agent",
        start_timestamp_ms: float = 1_760_000_000_000.0,
        raise_on_fault: bool = False,
    ) -> None:
        self.trace_id = trace_id
        self.model = model
        self.agent_name = agent_name
        self.raise_on_fault = raise_on_fault
        self._clock_ms = float(start_timestamp_ms)
        self._start_ms = float(start_timestamp_ms)
        self._tools: dict[str, _MockToolSpec] = {}
        self._call_counts: dict[str, int] = {}
        self._steps: list[Step] = []
        self._last_llm_step_id: str | None = None

    @property
    def call_counts(self) -> dict[str, int]:
        return dict(self._call_counts)

    def register(
        self,
        name: str,
        *,
        handler: Callable[[dict[str, Any], int], Any] | None = None,
        returns: Any = None,
        sequence: Sequence[Any] | None = None,
        latency_ms: float = 20.0,
        fault_on_calls: Sequence[int] | None = None,
        fault_message: str = "Simulated tool failure",
    ) -> MockToolRuntime:
        """Register a deterministic mock tool (chainable)."""
        self._tools[name] = _MockToolSpec(
            name=name,
            handler=handler,
            returns=returns,
            sequence=list(sequence) if sequence is not None else None,
            latency_ms=float(latency_ms),
            fault_on_calls=set(fault_on_calls or ()),
            fault_message=fault_message,
        )
        return self

    def record_system(self, content: str) -> Step:
        step = Step(
            index=len(self._steps),
            step_id=f"sys-{len(self._steps)}",
            kind=StepKind.SYSTEM,
            name="system",
            timestamp_ms=self._clock_ms,
            content=content,
        )
        self._steps.append(step)
        self._clock_ms += 1.0
        return step

    def record_user(self, content: str) -> Step:
        step = Step(
            index=len(self._steps),
            step_id=f"user-{len(self._steps)}",
            kind=StepKind.USER,
            name="user",
            timestamp_ms=self._clock_ms,
            content=content,
        )
        self._steps.append(step)
        self._clock_ms += 5.0
        return step

    def record_reasoning(self, content: str, *, parent_id: str | None = None) -> Step:
        step = Step(
            index=len(self._steps),
            step_id=f"think-{len(self._steps)}",
            kind=StepKind.REASONING,
            name="reasoning",
            model=self.model,
            timestamp_ms=self._clock_ms,
            duration_ms=10.0,
            parent_id=parent_id if parent_id is not None else self._last_llm_step_id,
            content=content,
        )
        self._steps.append(step)
        self._clock_ms += 10.0
        return step

    def record_llm_turn(
        self,
        content: str = "",
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_input_tokens: int = 0,
        reasoning_tokens: int = 0,
        estimated_usd: float = 0.0,
        duration_ms: float = 350.0,
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Step:
        eff_model = model or self.model
        usage = TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            reasoning_tokens=reasoning_tokens,
            estimated_usd=estimated_usd,
        ).with_estimated_cost(eff_model)
        sid = f"llm-{len(self._steps)}"
        step = Step(
            index=len(self._steps),
            step_id=sid,
            kind=StepKind.LLM_TURN,
            name="llm.turn",
            model=eff_model,
            timestamp_ms=self._clock_ms,
            duration_ms=float(duration_ms),
            parent_id=self._last_llm_step_id,
            content=content,
            usage=usage,
            metadata=dict(metadata or {}),
        )
        self._steps.append(step)
        self._last_llm_step_id = sid
        self._clock_ms += float(duration_ms) + 2.0
        return step

    def record_error(
        self,
        message: str,
        *,
        name: str = "runtime_error",
        parent_id: str | None = None,
    ) -> Step:
        step = Step(
            index=len(self._steps),
            step_id=f"err-{len(self._steps)}",
            kind=StepKind.ERROR,
            name=name,
            model=self.model,
            timestamp_ms=self._clock_ms,
            parent_id=parent_id if parent_id is not None else self._last_llm_step_id,
            error=message,
            is_error=True,
        )
        self._steps.append(step)
        self._clock_ms += 5.0
        return step

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        parent_id: str | None = None,
    ) -> Any:
        """Invoke a registered mock tool, recording TOOL_CALL + TOOL_RESULT spans."""
        args = dict(arguments or {})
        count = self._call_counts.get(name, 0) + 1
        self._call_counts[name] = count

        spec = self._tools.get(name)
        call_ts = self._clock_ms
        call_id = f"call-{len(self._steps)}-{count}"
        call_sid = f"tc-{len(self._steps)}"
        owner = parent_id if parent_id is not None else self._last_llm_step_id

        latency = spec.latency_ms if spec else 10.0
        is_error = False
        err_msg: str | None = None
        result_val: Any = None

        if spec is None:
            is_error = True
            err_msg = f"Unregistered mock tool: {name}"
            result_val = {"error": err_msg}
        elif count in spec.fault_on_calls:
            is_error = True
            err_msg = spec.fault_message
            result_val = {"error": err_msg}
        elif spec.sequence is not None:
            idx = min(count - 1, len(spec.sequence) - 1) if spec.sequence else 0
            item = spec.sequence[idx] if spec.sequence else None
            if isinstance(item, ToolFault):
                is_error = True
                err_msg = item.message
                latency = item.latency_ms
                result_val = {"error": item.message, "code": item.code}
            elif isinstance(item, Exception):
                is_error = True
                err_msg = str(item)
                result_val = {"error": err_msg}
            else:
                result_val = item
        elif spec.handler is not None:
            try:
                out = spec.handler(args, count)
                if isinstance(out, ToolFault):
                    is_error = True
                    err_msg = out.message
                    latency = out.latency_ms
                    result_val = {"error": out.message, "code": out.code}
                else:
                    result_val = out
            except Exception as exc:
                is_error = True
                err_msg = str(exc)
                result_val = {"error": err_msg}
        else:
            result_val = spec.returns

        call_step = Step(
            index=len(self._steps),
            step_id=call_sid,
            kind=StepKind.TOOL_CALL,
            name=name,
            model=self.model,
            timestamp_ms=call_ts,
            duration_ms=latency,
            parent_id=owner,
            call_id=call_id,
            arguments=args,
            is_error=is_error,
            error=err_msg,
        )
        self._steps.append(call_step)
        self._clock_ms += latency

        res_step = Step(
            index=len(self._steps),
            step_id=f"tr-{len(self._steps)}",
            kind=StepKind.TOOL_RESULT,
            name=name,
            model=self.model,
            timestamp_ms=self._clock_ms,
            duration_ms=1.0,
            parent_id=call_sid,
            call_id=call_id,
            result=result_val,
            content=str(result_val) if result_val is not None else "",
            is_error=is_error,
            error=err_msg,
        )
        self._steps.append(res_step)
        self._clock_ms += 5.0

        if is_error and self.raise_on_fault:
            raise RuntimeError(err_msg or f"Tool '{name}' failed")
        return result_val

    def build_trajectory(self, *, metadata: dict[str, Any] | None = None) -> Trajectory:
        """Finalize and return the recorded canonical Trajectory."""
        return Trajectory(
            trace_id=self.trace_id,
            source_format="simulator",
            model=self.model,
            agent_name=self.agent_name,
            started_at_ms=self._start_ms,
            ended_at_ms=self._clock_ms,
            steps=[Step.from_dict(s.to_dict()) for s in self._steps],
            metadata=dict(metadata or {}),
        )


@dataclass
class ScriptedTurn:
    """Declarative turn definition for ScriptedAgent simulations."""

    content: str = ""
    reasoning: str = ""
    tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    input_tokens: int = 1200
    output_tokens: int = 180
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    duration_ms: float = 320.0


def run_scripted_simulation(
    runtime: MockToolRuntime,
    turns: Sequence[ScriptedTurn],
    *,
    user_prompt: str | None = None,
    system_prompt: str | None = None,
) -> Trajectory:
    """Execute a deterministic sequence of ScriptedTurns against a MockToolRuntime."""
    if system_prompt:
        runtime.record_system(system_prompt)
    if user_prompt:
        runtime.record_user(user_prompt)

    for turn in turns:
        if turn.reasoning:
            runtime.record_reasoning(turn.reasoning)
        llm_step = runtime.record_llm_turn(
            content=turn.content,
            input_tokens=turn.input_tokens,
            output_tokens=turn.output_tokens,
            cached_input_tokens=turn.cached_input_tokens,
            reasoning_tokens=turn.reasoning_tokens,
            duration_ms=turn.duration_ms,
        )
        for tool_name, tool_args in turn.tool_calls:
            runtime.call_tool(tool_name, tool_args, parent_id=llm_step.step_id)

    return runtime.build_trajectory()


# --- CI test helpers (unittest & pytest compatible, zero pytest import required) ---

_SEVERITY_ORDER: dict[str, int] = {"none": 0, "info": 1, "warning": 2, "critical": 3}


def assert_trajectory_contract(
    trajectory: Trajectory,
    contract: Contract,
) -> CheckReport:
    """Evaluate `contract` and raise AssertionError with offending steps if any error rule fails."""
    report = contract.evaluate(trajectory)
    if not report.passed:
        failed_lines = [
            f"  - [{v.severity.upper()}] {v.rule_id}: {v.message} (steps={v.offending_steps})"
            for v in report.verdicts
            if not v.passed
        ]
        raise AssertionError(
            f"Trajectory '{trajectory.trace_id}' failed contract '{contract.name}' "
            f"({report.error_count} error(s), {report.warning_count} warning(s)):\n"
            + "\n".join(failed_lines)
        )
    return report


def assert_no_regression(
    baseline: Trajectory,
    candidate: Trajectory,
    *,
    fail_on: str = "warning",
    token_regression_threshold: float = 0.20,
    cost_regression_threshold: float = 0.25,
    cache_drop_threshold: float = 0.15,
) -> DiffReport:
    """Diff two trajectories and raise AssertionError if severity reaches `fail_on`."""
    report = diff_trajectories(
        baseline,
        candidate,
        token_regression_threshold=token_regression_threshold,
        cost_regression_threshold=cost_regression_threshold,
        cache_drop_threshold=cache_drop_threshold,
    )
    threshold_rank = _SEVERITY_ORDER.get(fail_on.lower(), 2)
    actual_rank = _SEVERITY_ORDER.get(report.severity, 0)
    if actual_rank >= threshold_rank and threshold_rank > 0:
        div = report.first_divergence
        div_line = (
            f"First divergence: {div.kind} (base step {div.baseline_step_index} -> "
            f"cand step {div.candidate_step_index}): {div.reason}"
            if div
            else "No structural step divergence."
        )
        reg_lines = [
            f"  - [{r.severity.upper()}] {r.kind}: {r.message}"
            for r in report.regressions
        ]
        raise AssertionError(
            f"Trajectory regression detected ({report.severity.upper()}, "
            f"similarity={report.similarity_score:.1%}, token_delta={report.token_delta:+,}):\n"
            f"{div_line}\n"
            + "\n".join(reg_lines)
        )
    return report


def assert_min_health(trajectory: Trajectory, min_score: float = 75.0) -> ProfileReport:
    """Profile a trajectory and raise AssertionError if health_score < min_score."""
    prof = profile_trajectory(trajectory)
    if prof.health_score < min_score:
        notes = [f"  - [{f.severity.upper()}] {f.code}: {f.message}" for f in prof.findings]
        raise AssertionError(
            f"Trajectory '{trajectory.trace_id}' health score {prof.health_score:.1f} "
            f"(grade {prof.grade}) is below minimum {min_score:.1f}:\n"
            + "\n".join(notes)
        )
    return prof


class TrajectoryAssertionsMixin:
    """Drop-in `unittest.TestCase` mixin for deterministic agent regression suites."""

    def assertTrajectoryContract(self, trajectory: Trajectory, contract: Contract) -> CheckReport:
        return assert_trajectory_contract(trajectory, contract)

    def assertNoTrajectoryRegression(
        self,
        baseline: Trajectory,
        candidate: Trajectory,
        *,
        fail_on: str = "warning",
        token_regression_threshold: float = 0.20,
    ) -> DiffReport:
        return assert_no_regression(
            baseline,
            candidate,
            fail_on=fail_on,
            token_regression_threshold=token_regression_threshold,
        )

    def assertTrajectoryHealth(self, trajectory: Trajectory, min_score: float = 75.0) -> ProfileReport:
        return assert_min_health(trajectory, min_score=min_score)
