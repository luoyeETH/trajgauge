"""Tests for MockToolRuntime, scripted agent simulation, and CI assertion helpers."""

from __future__ import annotations

import unittest

from trajgauge.assertions import Contract
from trajgauge.simulator import (
    MockToolRuntime,
    ScriptedTurn,
    ToolFault,
    TrajectoryAssertionsMixin,
    assert_min_health,
    assert_no_regression,
    assert_trajectory_contract,
    run_scripted_simulation,
)


class TestSimulator(unittest.TestCase, TrajectoryAssertionsMixin):
    def test_mock_runtime_handlers_sequences_and_fault_injection(self) -> None:
        rt = MockToolRuntime("sim-faults", model="gpt-4.1")
        rt.register("echo", handler=lambda args, n: {"echo": args.get("msg"), "attempt": n}, latency_ms=12)
        rt.register("flaky", sequence=[ToolFault("503 timeout", code="TIMEOUT"), {"ok": True}], latency_ms=30)
        rt.register("always_fail", returns="never", fault_on_calls=[1], fault_message="Forbidden")

        rt.record_user("Run mock test")
        t1 = rt.record_llm_turn("Calling tools", input_tokens=1000, output_tokens=80)
        r1 = rt.call_tool("echo", {"msg": "hi"}, parent_id=t1.step_id)
        self.assertEqual(r1, {"echo": "hi", "attempt": 1})

        f1 = rt.call_tool("flaky", {"id": 1})
        self.assertEqual(f1["code"], "TIMEOUT")
        f2 = rt.call_tool("flaky", {"id": 1})
        self.assertEqual(f2, {"ok": True})

        af = rt.call_tool("always_fail", {})
        self.assertIn("Forbidden", af["error"])

        traj = rt.build_trajectory()
        self.assertEqual(rt.call_counts, {"echo": 1, "flaky": 2, "always_fail": 1})
        self.assertEqual(traj.tool_sequence, ["echo", "flaky", "flaky", "always_fail"])
        # 2 faults * (TOOL_CALL + TOOL_RESULT) = 4 error steps
        self.assertEqual(len(traj.error_steps), 4)

    def test_raise_on_fault_still_records_trajectory(self) -> None:
        rt = MockToolRuntime("sim-raise", raise_on_fault=True)
        rt.register("boom", fault_on_calls=[1], fault_message="Kaboom")
        with self.assertRaises(RuntimeError):
            rt.call_tool("boom", {})
        traj = rt.build_trajectory()
        self.assertEqual(len(traj.error_steps), 2)

    def test_ci_assertion_helpers_pass_and_raise(self) -> None:
        def build_run(trace_id: str, extra_loop: bool = False):
            rt = MockToolRuntime(trace_id)
            rt.register("read_file", returns="ok").register("edit_file", returns="ok")
            turns = [
                ScriptedTurn(tool_calls=[("read_file", {"path": "a.py"})], input_tokens=1500, output_tokens=100),
            ]
            if extra_loop:
                turns.append(ScriptedTurn(tool_calls=[("read_file", {"path": "a.py"})], input_tokens=4500, cached_input_tokens=200, output_tokens=100))
            turns.append(
                ScriptedTurn(
                    content="Finished cleanly.",
                    tool_calls=[("edit_file", {"path": "a.py", "patch": "+1"})],
                    input_tokens=2200 if not extra_loop else 8000,
                    cached_input_tokens=1400 if not extra_loop else 300,
                    output_tokens=110,
                )
            )
            return run_scripted_simulation(rt, turns)

        base = build_run("ci-base", extra_loop=False)
        same = build_run("ci-same", extra_loop=False)
        bad = build_run("ci-bad", extra_loop=True)

        contract = Contract("ci").must_call_before("read_file", "edit_file").max_loop_cycles(0)
        self.assertTrajectoryContract(base, contract)
        self.assertNoTrajectoryRegression(base, same)
        self.assertTrajectoryHealth(base, min_score=85.0)

        with self.assertRaises(AssertionError) as ctx1:
            assert_trajectory_contract(bad, contract)
        self.assertIn("max_loop_cycles", str(ctx1.exception))

        with self.assertRaises(AssertionError) as ctx2:
            assert_no_regression(base, bad)
        self.assertIn("loop_introduced", str(ctx2.exception))

        with self.assertRaises(AssertionError) as ctx3:
            assert_min_health(bad, min_score=90.0)
        self.assertIn("below minimum", str(ctx3.exception))


if __name__ == "__main__":
    unittest.main()
