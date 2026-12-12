"""Tests for canonical Trajectory data model and zero-dependency YAML loader."""

from __future__ import annotations

import unittest
from pathlib import Path

from trajgauge.model import Step, StepKind, TokenUsage, Trajectory, estimate_cost_usd
from trajgauge.yaml_lite import YamlParseError, load_structured_file, load_yaml_or_json

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


class TestCanonicalModel(unittest.TestCase):
    def test_token_usage_math_and_pricing(self) -> None:
        u1 = TokenUsage(input_tokens=4000, output_tokens=500, cached_input_tokens=3000)
        u2 = TokenUsage(input_tokens=2000, output_tokens=250, cached_input_tokens=1000)
        combined = u1 + u2
        self.assertEqual(combined.input_tokens, 6000)
        self.assertEqual(combined.output_tokens, 750)
        self.assertEqual(combined.cached_input_tokens, 4000)
        self.assertEqual(combined.uncached_input_tokens, 2000)
        self.assertEqual(combined.total_tokens, 6750)
        self.assertAlmostEqual(combined.cache_hit_ratio, 4000 / 6000, places=6)

        cost = estimate_cost_usd("claude-sonnet-4-20250514", 1_000_000, 100_000, cached_input_tokens=500_000)
        # 500k uncached * $3/1M ($1.50) + 500k cached * $0.30/1M ($0.15) + 100k out * $15/1M ($1.50) = $3.15
        self.assertAlmostEqual(cost, 3.15, places=6)

    def test_causal_dag_and_json_roundtrip(self) -> None:
        traj = Trajectory(
            trace_id="trace-dag-1",
            source_format="canonical",
            model="gpt-4.1",
            agent_name="coder",
            steps=[
                Step(0, "u0", StepKind.USER, name="user", timestamp_ms=1000, content="Fix bug"),
                Step(
                    1,
                    "l0",
                    StepKind.LLM_TURN,
                    name="chat",
                    timestamp_ms=1010,
                    duration_ms=400,
                    parent_id="u0",
                    usage=TokenUsage(1500, 120, 0),
                ),
                Step(
                    2,
                    "c0",
                    StepKind.TOOL_CALL,
                    name="read_file",
                    timestamp_ms=1410,
                    duration_ms=25,
                    parent_id="l0",
                    call_id="call_1",
                    arguments={"path": "app.py"},
                ),
                Step(
                    3,
                    "r0",
                    StepKind.TOOL_RESULT,
                    name="read_file",
                    timestamp_ms=1435,
                    duration_ms=2,
                    parent_id="c0",
                    call_id="call_1",
                    result={"lines": 20},
                ),
                Step(
                    4,
                    "l1",
                    StepKind.LLM_TURN,
                    name="chat",
                    timestamp_ms=1450,
                    duration_ms=300,
                    parent_id="l0",
                    content="Done fixing bug.",
                    usage=TokenUsage(1900, 80, 1400),
                ),
            ],
        )

        dag = traj.causal_dag()
        self.assertEqual(dag["__root__"], ["u0"])
        self.assertEqual(dag["l0"], ["c0", "l1"])
        self.assertEqual(dag["c0"], ["r0"])
        self.assertEqual(traj.find_tool_result("call_1").step_id, "r0")
        self.assertEqual(traj.final_output, "Done fixing bug.")
        self.assertEqual(traj.total_duration_ms, 750.0)
        self.assertGreater(traj.total_usage.estimated_usd, 0.0)

        roundtripped = Trajectory.from_json(traj.to_json())
        self.assertEqual(roundtripped.to_dict(), traj.to_dict())


class TestYamlLite(unittest.TestCase):
    def test_fallback_matches_full_contract_fixture(self) -> None:
        contract_path = FIXTURES / "contracts" / "coding_agent_contract.yaml"
        primary = load_structured_file(contract_path, force_fallback=False)
        fallback = load_structured_file(contract_path, force_fallback=True)
        self.assertEqual(fallback, primary)

    def test_fallback_handles_nested_structures_comments_and_block_scalars(self) -> None:
        doc = """
        # Top comment
        name: "quoted: name"
        enabled: true
        ratio: 0.75
        empty_val: null
        inline_list: [a, b, 3]
        inline_map: {k1: "v1", k2: 42}
        notes: |
          line one
          line two
        rules:
          - type: must_call
            tool: read_file  # inline comment
            min_count: 1
          - type: tool_arg_matches
            tool: edit_file
            schema:
              type: object
              required: [path]
        """
        parsed = load_yaml_or_json(doc, force_fallback=True)
        self.assertEqual(parsed["name"], "quoted: name")
        self.assertIs(parsed["enabled"], True)
        self.assertEqual(parsed["ratio"], 0.75)
        self.assertIsNone(parsed["empty_val"])
        self.assertEqual(parsed["inline_list"], ["a", "b", 3])
        self.assertEqual(parsed["inline_map"], {"k1": "v1", "k2": 42})
        self.assertEqual(parsed["notes"], "line one\nline two")
        self.assertEqual(parsed["rules"][1]["schema"]["required"], ["path"])

    def test_fallback_rejects_tab_indentation(self) -> None:
        with self.assertRaises(YamlParseError):
            load_yaml_or_json("a:\n\tb: 1\n", force_fallback=True)


if __name__ == "__main__":
    unittest.main()
