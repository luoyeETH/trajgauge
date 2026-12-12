"""Tests for noise-aware structural trajectory alignment, divergence pinpointing, and attribution."""

from __future__ import annotations

import unittest
from pathlib import Path

from trajgauge.diff import diff_trajectories
from trajgauge.model import Step, StepKind, TokenUsage, Trajectory
from trajgauge.parsers import detect_and_parse

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


class TestTrajectoryDiff(unittest.TestCase):
    def test_noise_immunity_on_volatile_ids_timestamps_and_wording(self) -> None:
        base = Trajectory(
            trace_id="base-noisy",
            model="claude-sonnet-4",
            steps=[
                Step(0, "l0", StepKind.LLM_TURN, content="Let me read auth.py first.", usage=TokenUsage(2000, 120, 0)),
                Step(
                    1,
                    "c0",
                    StepKind.TOOL_CALL,
                    name="read_file",
                    parent_id="l0",
                    arguments={
                        "path": "src/auth.py",
                        "request_id": "req_1111aaaa",
                        "timestamp": "2026-04-01T10:00:00Z",
                        "note": "session 550e8400-e29b-41d4-a716-446655440000 in /tmp/run-1/out.log",
                    },
                ),
                Step(2, "l1", StepKind.LLM_TURN, content="Applying patch now.", usage=TokenUsage(2500, 140, 1800)),
                Step(3, "c1", StepKind.TOOL_CALL, name="edit_file", parent_id="l1", arguments={"path": "src/auth.py", "patch": "+ok"}),
            ],
        )
        cand = Trajectory(
            trace_id="cand-noisy",
            model="claude-sonnet-4",
            steps=[
                Step(0, "l0", StepKind.LLM_TURN, content="Sure! Inspecting src/auth.py right away.", usage=TokenUsage(2040, 125, 0)),
                Step(
                    1,
                    "c0",
                    StepKind.TOOL_CALL,
                    name="read_file",
                    parent_id="l0",
                    arguments={
                        "path": "src/auth.py",
                        "request_id": "req_9999zzzz",
                        "timestamp": "2026-04-12T22:15:30Z",
                        "note": "session 123e4567-e89b-12d3-a456-426614174000 in /tmp/run-99/out.log",
                    },
                ),
                Step(2, "l1", StepKind.LLM_TURN, content="Updating auth.py.", usage=TokenUsage(2520, 138, 1820)),
                Step(3, "c1", StepKind.TOOL_CALL, name="edit_file", parent_id="l1", arguments={"path": "src/auth.py", "patch": "+ok"}),
            ],
        )

        report = diff_trajectories(base, cand)
        self.assertEqual(report.similarity_score, 1.0)
        self.assertIsNone(report.first_divergence)
        self.assertFalse(report.has_regressions)
        self.assertEqual(report.severity, "none")

    def test_exact_first_divergence_for_arg_drift_and_tool_switch(self) -> None:
        base = Trajectory(
            trace_id="base-div",
            steps=[
                Step(0, "c0", StepKind.TOOL_CALL, name="read_file", arguments={"path": "src/a.py"}),
                Step(1, "c1", StepKind.TOOL_CALL, name="edit_file", arguments={"path": "src/a.py", "mode": "safe"}),
                Step(2, "c2", StepKind.TOOL_CALL, name="run_tests", arguments={"suite": "unit"}),
            ],
        )
        # Argument drift on step 1
        cand_drift = Trajectory(
            trace_id="cand-drift",
            steps=[
                Step(0, "c0", StepKind.TOOL_CALL, name="read_file", arguments={"path": "src/a.py"}),
                Step(1, "c1", StepKind.TOOL_CALL, name="edit_file", arguments={"path": "src/a.py", "mode": "force", "extra": 1}),
                Step(2, "c2", StepKind.TOOL_CALL, name="run_tests", arguments={"suite": "unit"}),
            ],
        )
        d_drift = diff_trajectories(base, cand_drift)
        self.assertIsNotNone(d_drift.first_divergence)
        self.assertEqual(d_drift.first_divergence.kind, "arg_drift")
        self.assertEqual(d_drift.first_divergence.candidate_step_index, 1)
        self.assertIn("mode", d_drift.first_divergence.arg_diff.changed)
        self.assertIn("extra", d_drift.first_divergence.arg_diff.added)
        self.assertIn("argument_drift", {r.kind for r in d_drift.regressions})

        # Tool switch on step 1
        cand_switch = Trajectory(
            trace_id="cand-switch",
            steps=[
                Step(0, "c0", StepKind.TOOL_CALL, name="read_file", arguments={"path": "src/a.py"}),
                Step(1, "c1", StepKind.TOOL_CALL, name="run_shell", arguments={"cmd": "sed -i ..."}),
                Step(2, "c2", StepKind.TOOL_CALL, name="run_tests", arguments={"suite": "unit"}),
            ],
        )
        d_switch = diff_trajectories(base, cand_switch)
        self.assertIsNotNone(d_switch.first_divergence)
        self.assertEqual(d_switch.first_divergence.kind, "tool_switch")
        self.assertEqual(d_switch.first_divergence.baseline_action, "edit_file")
        self.assertEqual(d_switch.first_divergence.candidate_action, "run_shell")
        self.assertIn("tool_switched", {r.kind for r in d_switch.regressions})

    def test_otlp_baseline_vs_regressed_fixture_diff(self) -> None:
        base = detect_and_parse(FIXTURES / "otlp_baseline.json")
        cand = detect_and_parse(FIXTURES / "otlp_regressed_loop.json")
        report = diff_trajectories(base, cand)

        self.assertEqual(report.severity, "critical")
        self.assertTrue(report.has_regressions)
        self.assertIsNotNone(report.first_divergence)
        # Step 2 (read_file) matches; candidate diverges right at grep_search (step 5)
        self.assertEqual(report.first_divergence.candidate_action, "grep_search")
        self.assertEqual(report.first_divergence.candidate_step_index, 5)

        reg_kinds = {r.kind for r in report.regressions}
        self.assertTrue(
            {"loop_introduced", "extra_tool_calls", "token_regression", "cost_regression", "cache_drop", "new_error"}.issubset(
                reg_kinds
            )
        )
        # Attribution should explain token growth cleanly
        attr_by_name = {a.name: a for a in report.tool_attribution}
        self.assertIn("grep_search", attr_by_name)
        self.assertGreater(attr_by_name["grep_search"].token_delta, 10_000)
        self.assertIn("run_shell", attr_by_name)


if __name__ == "__main__":
    unittest.main()
