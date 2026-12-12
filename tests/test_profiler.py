"""Tests for loop/thrashing detection, cache waste, context growth slope, and health score."""

from __future__ import annotations

import unittest
from pathlib import Path

from trajgauge.model import Step, StepKind, TokenUsage, Trajectory
from trajgauge.parsers import detect_and_parse
from trajgauge.profiler import (
    compute_cache_metrics,
    compute_context_growth,
    detect_loops,
    detect_redundant_retries,
    profile_trajectory,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


class TestProfiler(unittest.TestCase):
    def test_identical_repeat_ignores_volatile_ids(self) -> None:
        traj = Trajectory(
            trace_id="repeat-1",
            steps=[
                Step(0, "c0", StepKind.TOOL_CALL, name="search", arguments={"q": "jwt", "request_id": "req_1111"}),
                Step(1, "c1", StepKind.TOOL_CALL, name="search", arguments={"q": "jwt", "request_id": "req_2222"}),
                Step(2, "c2", StepKind.TOOL_CALL, name="search", arguments={"q": "jwt", "request_id": "req_3333"}),
            ],
        )
        loops = detect_loops(traj)
        self.assertEqual(len(loops), 1)
        self.assertEqual(loops[0].kind, "identical_repeat")
        self.assertEqual(loops[0].repetitions, 3)
        self.assertEqual(loops[0].extra_cycles, 2)
        self.assertEqual(loops[0].step_indices, [0, 1, 2])

    def test_oscillating_cycle_detection(self) -> None:
        traj = Trajectory(
            trace_id="osc-1",
            steps=[
                Step(0, "c0", StepKind.TOOL_CALL, name="read_file", arguments={"path": "a.py"}),
                Step(1, "c1", StepKind.TOOL_CALL, name="run_tests", arguments={"suite": "unit"}),
                Step(2, "c2", StepKind.TOOL_CALL, name="read_file", arguments={"path": "b.py"}),
                Step(3, "c3", StepKind.TOOL_CALL, name="run_tests", arguments={"suite": "unit"}),
                Step(4, "c4", StepKind.TOOL_CALL, name="read_file", arguments={"path": "c.py"}),
                Step(5, "c5", StepKind.TOOL_CALL, name="run_tests", arguments={"suite": "unit"}),
            ],
        )
        loops = detect_loops(traj)
        self.assertEqual(len(loops), 1)
        self.assertEqual(loops[0].kind, "oscillating_cycle")
        self.assertEqual(loops[0].pattern, ["read_file", "run_tests"])
        self.assertEqual(loops[0].repetitions, 3)
        self.assertEqual(loops[0].extra_cycles, 2)

    def test_non_consecutive_redundant_retry(self) -> None:
        traj = Trajectory(
            trace_id="retry-1",
            steps=[
                Step(0, "c0", StepKind.TOOL_CALL, name="fetch_config", arguments={"env": "prod"}),
                Step(1, "c1", StepKind.TOOL_CALL, name="read_file", arguments={"path": "x.py"}),
                Step(2, "c2", StepKind.TOOL_CALL, name="fetch_config", arguments={"env": "prod", "nonce": "abc"}),
            ],
        )
        retries = detect_redundant_retries(traj)
        self.assertEqual(len(retries), 1)
        self.assertEqual(retries[0].tool_name, "fetch_config")
        self.assertEqual(retries[0].step_indices, [0, 2])

    def test_exact_ols_context_growth_and_cache_waste(self) -> None:
        # Exact linear growth: 1000, 3500, 6000, 8500 -> slope = 2500.0, R^2 = 1.0
        traj = Trajectory(
            trace_id="bloat-1",
            model="claude-sonnet-4",
            steps=[
                Step(0, "l0", StepKind.LLM_TURN, usage=TokenUsage(1000, 100, 0)),
                Step(1, "l1", StepKind.LLM_TURN, usage=TokenUsage(3500, 100, 100)),
                Step(2, "l2", StepKind.LLM_TURN, usage=TokenUsage(6000, 100, 100)),
                Step(3, "l3", StepKind.LLM_TURN, usage=TokenUsage(8500, 100, 100)),
            ],
        )
        cg = compute_context_growth(traj)
        self.assertAlmostEqual(cg.slope_tokens_per_turn, 2500.0, places=4)
        self.assertAlmostEqual(cg.r_squared, 1.0, places=4)
        self.assertTrue(cg.is_bloating)
        self.assertAlmostEqual(cg.growth_factor, 8.5, places=4)

        cm = compute_cache_metrics(traj)
        # Expected cacheable on turns 1..3: 1000 + 3500 + 6000 = 10500; cached = 300; missed = 10200
        self.assertEqual(cm.wasted_uncached_tokens, 10200)
        self.assertGreater(cm.estimated_missed_savings_usd, 0.0)
        self.assertEqual(cm.cache_drop_turns, [1, 2, 3])

    def test_baseline_vs_regressed_health_scores(self) -> None:
        base_prof = profile_trajectory(detect_and_parse(FIXTURES / "otlp_baseline.json"))
        reg_prof = profile_trajectory(detect_and_parse(FIXTURES / "otlp_regressed_loop.json"))

        self.assertGreaterEqual(base_prof.health_score, 90.0)
        self.assertEqual(base_prof.grade, "A")
        self.assertEqual(base_prof.max_loop_cycles, 0)

        self.assertLess(reg_prof.health_score, 55.0)
        self.assertEqual(reg_prof.grade, "F")
        self.assertGreaterEqual(reg_prof.max_loop_cycles, 1)
        codes = {f.code for f in reg_prof.findings}
        self.assertTrue({"loop_thrashing", "cache_waste", "context_bloat", "tool_errors"}.issubset(codes))


if __name__ == "__main__":
    unittest.main()
