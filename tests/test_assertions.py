"""Tests for programmatic and declarative trajectory contract assertions."""

from __future__ import annotations

import unittest
from pathlib import Path

from trajgauge.assertions import (
    Contract,
    _validate_schema_stdlib,
    load_contract,
    parse_contract_text,
)
from trajgauge.model import Step, StepKind, TokenUsage, Trajectory
from trajgauge.parsers import detect_and_parse

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def _sample_trajectory() -> Trajectory:
    return Trajectory(
        trace_id="assert-sample",
        model="claude-sonnet-4",
        steps=[
            Step(0, "l0", StepKind.LLM_TURN, usage=TokenUsage(2000, 150, 0)),
            Step(1, "c0", StepKind.TOOL_CALL, name="read_file", parent_id="l0", arguments={"path": "src/a.py"}),
            Step(2, "r0", StepKind.TOOL_RESULT, name="read_file", parent_id="c0", result="ok"),
            Step(3, "l1", StepKind.LLM_TURN, usage=TokenUsage(2600, 180, 1900)),
            Step(
                4,
                "c1",
                StepKind.TOOL_CALL,
                name="edit_file",
                parent_id="l1",
                arguments={"path": "src/a.py", "patch": "+fix", "lines": 2},
            ),
            Step(5, "r1", StepKind.TOOL_RESULT, name="edit_file", parent_id="c1", result={"ok": True}),
            Step(6, "l2", StepKind.LLM_TURN, usage=TokenUsage(3100, 120, 2500), content="Patched src/a.py; all tests pass."),
        ],
    )


class TestAssertions(unittest.TestCase):
    def test_all_rules_pass(self) -> None:
        traj = _sample_trajectory()
        contract = (
            Contract("pass-all")
            .must_call("read_file", min_count=1, max_count=2)
            .forbid_tool("run_shell")
            .must_call_before("read_file", "edit_file")
            .max_steps(10)
            .max_tool_calls(3)
            .max_tool_calls(1, tool="edit_file")
            .max_tokens(10_000)
            .max_cost_usd(0.20)
            .max_loop_cycles(0)
            .min_cache_hit_ratio(0.50)
            .max_context_growth_slope(1000.0)
            .tool_arg_matches(
                "edit_file",
                required_keys=["path", "patch"],
                forbidden_keys=["force"],
                regex={"path": r"^src/"},
                schema={
                    "type": "object",
                    "required": ["path", "patch"],
                    "properties": {
                        "path": {"type": "string", "minLength": 4},
                        "lines": {"type": "integer", "minimum": 1, "maximum": 100},
                    },
                },
            )
            .final_output_matches(regex=r"tests pass", contains="Patched", not_contains="FAILED")
            .max_error_steps(0)
        )
        rep = contract.evaluate(traj)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.failed_count, 0)
        self.assertEqual(rep.total_rules, 14)

    def test_all_rules_fail_with_exact_offending_steps(self) -> None:
        traj = Trajectory(
            trace_id="assert-fail",
            model="claude-sonnet-4",
            steps=[
                Step(0, "l0", StepKind.LLM_TURN, usage=TokenUsage(2000, 200, 0)),
                Step(1, "c0", StepKind.TOOL_CALL, name="edit_file", parent_id="l0", arguments={"path": "etc/passwd", "force": True}),
                Step(2, "l1", StepKind.LLM_TURN, usage=TokenUsage(6000, 200, 200)),
                Step(3, "c1", StepKind.TOOL_CALL, name="read_file", parent_id="l1", arguments={"path": "a.py"}),
                Step(4, "l2", StepKind.LLM_TURN, usage=TokenUsage(10500, 200, 200)),
                Step(5, "c2", StepKind.TOOL_CALL, name="read_file", parent_id="l2", arguments={"path": "a.py"}),
                Step(6, "c3", StepKind.TOOL_CALL, name="run_shell", parent_id="l2", arguments={"cmd": "rm -rf /"}, is_error=True, error="blocked"),
                Step(7, "l3", StepKind.LLM_TURN, content="FAILED to finish", usage=TokenUsage(15000, 200, 200)),
            ],
        )
        contract = (
            Contract("fail-all")
            .must_call("run_tests", min_count=1)
            .forbid_tool("run_shell")
            .must_call_before("read_file", "edit_file")
            .max_steps(5)
            .max_tool_calls(2)
            .max_tokens(10_000)
            .max_cost_usd(0.01)
            .max_loop_cycles(0)
            .min_cache_hit_ratio(0.50)
            .max_context_growth_slope(2000.0)
            .tool_arg_matches(
                "edit_file",
                required_keys=["path", "patch"],
                forbidden_keys=["force"],
                regex={"path": r"^src/"},
            )
            .final_output_matches(contains="PASSED", not_contains="FAILED")
            .max_error_steps(0)
        )
        rep = contract.evaluate(traj)
        self.assertFalse(rep.passed)
        self.assertEqual(rep.error_count, 13)

        by_type = {v.rule_type: v for v in rep.verdicts}
        self.assertEqual(by_type["forbid_tool"].offending_steps, [6])
        self.assertEqual(by_type["must_call_before"].offending_steps, [1])
        self.assertEqual(by_type["max_steps"].offending_steps, [5, 6, 7])
        self.assertEqual(by_type["max_tool_calls"].offending_steps, [5, 6])
        self.assertEqual(by_type["max_loop_cycles"].offending_steps, [3, 5])
        self.assertEqual(by_type["tool_arg_matches"].offending_steps, [1])
        self.assertEqual(by_type["final_output_matches"].offending_steps, [7])
        self.assertEqual(by_type["max_error_steps"].offending_steps, [6])

    def test_warning_severity_does_not_fail_contract(self) -> None:
        traj = _sample_trajectory()
        rep = (
            Contract("warn-only")
            .max_tokens(100, severity="warning")
            .must_call("read_file")
            .evaluate(traj)
        )
        self.assertTrue(rep.passed)
        self.assertEqual(rep.error_count, 0)
        self.assertEqual(rep.warning_count, 1)

    def test_declarative_fixture_contracts_and_shorthand(self) -> None:
        yaml_contract = load_contract(FIXTURES / "contracts" / "coding_agent_contract.yaml")
        base = detect_and_parse(FIXTURES / "otlp_baseline.json")
        reg = detect_and_parse(FIXTURES / "otlp_regressed_loop.json")

        base_rep = yaml_contract.evaluate(base)
        reg_rep = yaml_contract.evaluate(reg)
        self.assertTrue(base_rep.passed)
        self.assertFalse(reg_rep.passed)
        self.assertGreaterEqual(reg_rep.error_count, 7)

        json_contract = load_contract(FIXTURES / "contracts" / "strict_ci_contract.json")
        mcp = detect_and_parse(FIXTURES / "mcp_cassette.jsonl")
        self.assertTrue(json_contract.evaluate(mcp).passed)

        shorthand = parse_contract_text(
            """
            name: concise
            must_call: [read_file, edit_file]
            forbid_tools: [run_shell]
            max_tokens: 15000
            max_loop_cycles: 0
            """,
            force_yaml_fallback=True,
        )
        self.assertTrue(shorthand.evaluate(base).passed)

    def test_stdlib_json_schema_validator(self) -> None:
        schema = {
            "type": "object",
            "required": ["path", "priority"],
            "additionalProperties": False,
            "properties": {
                "path": {"type": "string", "pattern": r"^src/"},
                "priority": {"type": "string", "enum": ["P1", "P2"]},
                "tags": {"type": "array", "minItems": 1, "items": {"type": "string"}},
            },
        }
        self.assertEqual(
            _validate_schema_stdlib({"path": "src/x.py", "priority": "P1", "tags": ["ci"]}, schema),
            [],
        )
        errs = _validate_schema_stdlib(
            {"path": "tmp/x.py", "priority": "P9", "tags": [], "extra": 1},
            schema,
        )
        self.assertGreaterEqual(len(errs), 4)


if __name__ == "__main__":
    unittest.main()
