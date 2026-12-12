"""Tests for all 5 trace format adapters and deterministic auto-detection."""

from __future__ import annotations

import unittest
from pathlib import Path

from trajgauge.model import StepKind
from trajgauge.parsers import (
    TraceParseError,
    detect_and_parse,
    detect_format,
    parse_payload,
    parse_trajectory,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


class TestTraceParsers(unittest.TestCase):
    def test_otlp_baseline_and_regressed(self) -> None:
        base = detect_and_parse(FIXTURES / "otlp_baseline.json")
        self.assertEqual(base.source_format, "otlp")
        self.assertEqual(base.trace_id, "4bf92f3577b34da6a3ce929d0e0e4736")
        self.assertEqual(base.model, "claude-sonnet-4-20250514")
        self.assertEqual(base.tool_sequence, ["read_file", "edit_file", "run_tests"])
        self.assertEqual(len(base.llm_turns), 4)
        self.assertEqual(len(base.error_steps), 0)
        self.assertIn("28 unit tests pass", base.final_output)
        self.assertAlmostEqual(base.total_usage.cache_hit_ratio, (2300 + 3020 + 3450) / (2400 + 3100 + 3550 + 3800), places=4)

        reg = detect_and_parse(FIXTURES / "otlp_regressed_loop.json")
        self.assertEqual(reg.source_format, "otlp")
        self.assertIn("run_shell", reg.tool_sequence)
        self.assertGreaterEqual(len(reg.error_steps), 2)
        self.assertGreater(reg.total_usage.total_tokens, base.total_usage.total_tokens * 5)

    def test_openai_tool_loop(self) -> None:
        traj = detect_and_parse(FIXTURES / "openai_tool_loop.json")
        self.assertEqual(traj.source_format, "openai")
        self.assertEqual(traj.model, "gpt-4.1-2025-04-14")
        self.assertEqual(traj.tool_sequence, ["query_metrics", "fetch_recent_deploys"])
        self.assertEqual(len(traj.llm_turns), 3)
        self.assertEqual(traj.total_usage.reasoning_tokens, 48)
        self.assertEqual(traj.total_usage.cached_input_tokens, 1680 + 2260)
        self.assertIn("8f31d2c", traj.final_output)
        # Verify causal link from tool_result back to tool_call
        tc = traj.tool_calls[0]
        tr = traj.find_tool_result(tc.call_id)
        self.assertIsNotNone(tr)
        self.assertEqual(tr.parent_id, tc.step_id)

    def test_anthropic_messages(self) -> None:
        traj = detect_and_parse(FIXTURES / "anthropic_messages.json")
        self.assertEqual(traj.source_format, "anthropic")
        self.assertEqual(traj.tool_sequence, ["read_file", "edit_file"])
        reasoning_steps = [s for s in traj.steps if s.kind == StepKind.REASONING]
        self.assertEqual(len(reasoning_steps), 2)
        # Canonical input_tokens sums raw + cache_read across all 3 turns
        expected_input = 1950 + (410 + 1850) + (220 + 2220)
        self.assertEqual(traj.total_usage.input_tokens, expected_input)
        self.assertEqual(traj.total_usage.cached_input_tokens, 1850 + 2220)
        self.assertIn("hmac.compare_digest", traj.final_output)

    def test_mcp_cassette_jsonl_and_errors(self) -> None:
        traj = detect_and_parse(FIXTURES / "mcp_cassette.jsonl")
        self.assertEqual(traj.source_format, "mcp")
        self.assertEqual(
            traj.tool_sequence,
            ["mcp:tools/list", "search_docs", "mcp:resources/read", "open_ticket"],
        )
        self.assertEqual(len(traj.tool_results), 4)
        self.assertEqual(len(traj.error_steps), 0)

        # Also test paired cassette envelope with JSON-RPC error + sampling
        envelope = {
            "protocol": "mcp",
            "trace_id": "mcp-env-1",
            "entries": [
                {
                    "timestamp_ms": 1000,
                    "duration_ms": 35,
                    "request": {
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "tools/call",
                        "params": {"name": "delete_file", "arguments": {"path": "/etc/hosts"}},
                    },
                    "response": {
                        "jsonrpc": "2.0",
                        "id": 10,
                        "error": {"code": -32001, "message": "Access denied"},
                    },
                },
                {
                    "timestamp_ms": 1100,
                    "duration_ms": 210,
                    "request": {
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "sampling/createMessage",
                        "params": {"messages": [{"role": "user", "content": "Summarize"}]},
                    },
                    "response": {
                        "jsonrpc": "2.0",
                        "id": 11,
                        "result": {
                            "model": "claude-sonnet-4",
                            "content": {"type": "text", "text": "Summary complete."},
                            "usage": {"input_tokens": 500, "output_tokens": 40},
                        },
                    },
                },
            ],
        }
        self.assertEqual(detect_format(envelope), "mcp")
        t_env = parse_payload(envelope)
        self.assertEqual(len(t_env.error_steps), 1)
        self.assertEqual(t_env.llm_turns[0].content, "Summary complete.")

    def test_coding_cli_claude_and_codex(self) -> None:
        cc = detect_and_parse(FIXTURES / "coding_cli_claude.jsonl")
        self.assertEqual(cc.source_format, "coding_cli")
        self.assertEqual(cc.agent_name, "claude-code")
        self.assertEqual(cc.trace_id, "cc-sess-9012")
        self.assertEqual(cc.tool_sequence, ["Read", "Edit"])
        self.assertAlmostEqual(cc.total_usage.estimated_usd, 0.0094 + 0.0052 + 0.0034, places=4)
        self.assertIn("tenant_id", cc.final_output)

        cdx = detect_and_parse(FIXTURES / "coding_cli_codex.jsonl")
        self.assertEqual(cdx.source_format, "coding_cli")
        self.assertEqual(cdx.agent_name, "codex")
        self.assertEqual(cdx.trace_id, "codex-sess-7741")
        self.assertEqual(cdx.tool_sequence, ["shell_exec"])
        self.assertEqual(cdx.total_usage.input_tokens, 1650 + 2100)
        self.assertEqual(cdx.total_usage.cached_input_tokens, 1520)
        self.assertEqual(cdx.total_usage.reasoning_tokens, 115)
        self.assertAlmostEqual(cdx.tool_calls[0].duration_ms, 570.0, places=1)

    def test_canonical_passthrough_and_unknown_error(self) -> None:
        base = parse_trajectory(FIXTURES / "otlp_baseline.json")
        canonical = parse_payload(base.to_dict(), fmt="auto")
        self.assertEqual(canonical.trace_id, base.trace_id)
        self.assertEqual(len(canonical.steps), len(base.steps))

        with self.assertRaises(TraceParseError):
            detect_format({"hello": "world"})
        with self.assertRaises(TraceParseError):
            parse_payload({"hello": "world"}, fmt="nonexistent")


if __name__ == "__main__":
    unittest.main()
