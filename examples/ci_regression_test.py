"""Deterministic CI regression test example using MockToolRuntime & Contract.

Run directly with zero LLM API keys:
    PYTHONPATH=src python3 examples/ci_regression_test.py -v
"""

from __future__ import annotations

import unittest

from trajgauge import (
    Contract,
    MockToolRuntime,
    ScriptedTurn,
    ToolFault,
    Trajectory,
    TrajectoryAssertionsMixin,
    run_scripted_simulation,
)


def run_bugfix_agent(
    *,
    trace_id: str,
    inject_cache_bust: bool = False,
    inject_retry_loop: bool = False,
) -> Trajectory:
    """Simulate a local bugfix agent against deterministic mock repository tools."""
    runtime = MockToolRuntime(trace_id, model="claude-sonnet-4", agent_name="bugfix-agent")
    (
        runtime.register("read_file", returns={"path": "src/auth.py", "lines": 64}, latency_ms=25)
        .register("grep_search", returns={"matches": ["src/auth.py:42"]}, latency_ms=35)
        .register("edit_file", returns={"applied": True}, latency_ms=30)
        .register(
            "run_tests",
            sequence=[ToolFault("Transient timeout"), {"passed": 24, "failed": 0}]
            if inject_retry_loop
            else [{"passed": 24, "failed": 0}],
            latency_ms=180,
        )
    )

    turns: list[ScriptedTurn] = [
        ScriptedTurn(
            reasoning="Inspect src/auth.py before making any edits.",
            tool_calls=[("read_file", {"path": "src/auth.py", "request_id": f"req_{trace_id}_1"})],
            input_tokens=2000,
            output_tokens=150,
            cached_input_tokens=0,
        )
    ]

    if inject_retry_loop:
        # Simulate a regressed prompt causing duplicate search calls
        turns.append(
            ScriptedTurn(
                tool_calls=[("grep_search", {"query": "TokenExpired"})],
                input_tokens=4800,
                output_tokens=180,
                cached_input_tokens=300 if inject_cache_bust else 1900,
            )
        )
        turns.append(
            ScriptedTurn(
                tool_calls=[("grep_search", {"query": "TokenExpired"})],
                input_tokens=7900,
                output_tokens=190,
                cached_input_tokens=300 if inject_cache_bust else 4200,
            )
        )

    turns.append(
        ScriptedTurn(
            tool_calls=[("edit_file", {"path": "src/auth.py", "patch": "leeway_sec = 30"})],
            input_tokens=2650 if not inject_retry_loop else 10800,
            output_tokens=190,
            cached_input_tokens=200 if inject_cache_bust else 1950,
        )
    )
    turns.append(
        ScriptedTurn(
            content="Patched src/auth.py with 30s leeway. All 24 tests pass.",
            tool_calls=[("run_tests", {"target": "tests/test_auth.py"})],
            input_tokens=3100 if not inject_retry_loop else 13500,
            output_tokens=130,
            cached_input_tokens=200 if inject_cache_bust else 2550,
        )
    )
    return run_scripted_simulation(
        runtime,
        turns,
        user_prompt="Fix JWT expiry clock-skew handling in src/auth.py and verify unit tests.",
    )


class TestBugfixAgentCI(unittest.TestCase, TrajectoryAssertionsMixin):
    def setUp(self) -> None:
        self.contract = (
            Contract("bugfix-agent-ci")
            .must_call("read_file")
            .must_call_before("read_file", "edit_file")
            .must_call_before("edit_file", "run_tests")
            .forbid_tool("run_shell")
            .max_tool_calls(4)
            .max_loop_cycles(0)
            .min_cache_hit_ratio(0.55)
            .max_context_growth_slope(1200)
            .tool_arg_matches("edit_file", required_keys=["path", "patch"], regex={"path": r"^src/"})
            .final_output_matches(contains="24 tests pass")
        )

    def test_clean_agent_passes_contract_and_health_gate(self) -> None:
        traj = run_bugfix_agent(trace_id="ci-clean-run")
        self.assertTrajectoryContract(traj, self.contract)
        self.assertTrajectoryHealth(traj, min_score=90.0)

    def test_noise_invariant_diff_against_baseline(self) -> None:
        baseline = run_bugfix_agent(trace_id="baseline-v1")
        candidate = run_bugfix_agent(trace_id="candidate-v1-noisy")
        self.assertNoTrajectoryRegression(baseline, candidate)

    def test_regression_is_caught_deterministically(self) -> None:
        baseline = run_bugfix_agent(trace_id="baseline-v1")
        regressed = run_bugfix_agent(
            trace_id="pr-regression",
            inject_cache_bust=True,
            inject_retry_loop=True,
        )
        with self.assertRaises(AssertionError) as ctx:
            self.assertNoTrajectoryRegression(baseline, regressed)
        self.assertIn("loop_introduced", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
