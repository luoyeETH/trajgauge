"""Command-line interface for trajgauge (`inspect`, `check`, `diff`, `profile`, `report`, `demo`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from trajgauge import __version__
from trajgauge.assertions import Contract, load_contract
from trajgauge.diff import diff_trajectories
from trajgauge.parsers import SUPPORTED_FORMATS, TraceParseError, parse_trajectory
from trajgauge.profiler import profile_trajectory
from trajgauge.report import (
    render_check_text,
    render_diff_text,
    render_html_report,
    render_inspect_text,
    render_json,
    render_junit_xml,
    render_profile_text,
)
from trajgauge.simulator import MockToolRuntime, ScriptedTurn, ToolFault, run_scripted_simulation
from trajgauge.yaml_lite import YamlParseError

_SEVERITY_RANK = {"none": 0, "info": 1, "warning": 2, "critical": 3}


def _write_text(path: str | Path, content: str) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    return dest


def _cmd_inspect(args: argparse.Namespace, *, color: bool | None) -> int:
    traj = parse_trajectory(args.trace, fmt=args.format)
    if args.out:
        _write_text(args.out, traj.to_json())
    if args.json:
        print(render_json(traj))
    else:
        print(render_inspect_text(traj, color=color))
    return 0


def _cmd_check(args: argparse.Namespace, *, color: bool | None) -> int:
    traj = parse_trajectory(args.trace, fmt=args.format)
    contract = load_contract(args.contract)
    prof = profile_trajectory(traj)
    report = contract.evaluate(traj, profile=prof)

    if args.junit:
        _write_text(args.junit, render_junit_xml(check=report))
    if args.html:
        _write_text(args.html, render_html_report(traj, profile=prof, check=report))

    if args.json:
        print(render_json(report))
    else:
        print(render_check_text(report, color=color))

    return 0 if report.passed else 1


def _cmd_diff(args: argparse.Namespace, *, color: bool | None) -> int:
    base_fmt = args.baseline_format or args.format
    cand_fmt = args.candidate_format or args.format
    baseline = parse_trajectory(args.baseline, fmt=base_fmt)
    candidate = parse_trajectory(args.candidate, fmt=cand_fmt)

    report = diff_trajectories(
        baseline,
        candidate,
        token_regression_threshold=args.token_threshold,
        cost_regression_threshold=args.cost_threshold,
        cache_drop_threshold=args.cache_drop_threshold,
    )

    if args.junit:
        _write_text(
            args.junit,
            render_junit_xml(diff=report, fail_on_diff=args.fail_on),
        )
    if args.html:
        _write_text(
            args.html,
            render_html_report(
                candidate,
                profile=report.candidate_profile,
                diff=report,
                baseline=baseline,
            ),
        )

    if args.json:
        print(render_json(report))
    else:
        print(render_diff_text(report, color=color))

    fail_rank = _SEVERITY_RANK.get(args.fail_on.lower(), 2)
    actual_rank = _SEVERITY_RANK.get(report.severity, 0)
    if fail_rank > 0 and actual_rank >= fail_rank:
        return 1
    return 0


def _cmd_profile(args: argparse.Namespace, *, color: bool | None) -> int:
    traj = parse_trajectory(args.trace, fmt=args.format)
    report = profile_trajectory(traj)

    if args.junit:
        min_h = args.min_health if args.min_health > 0 else None
        _write_text(args.junit, render_junit_xml(profile=report, min_health=min_h))
    if args.html:
        _write_text(args.html, render_html_report(traj, profile=report))

    if args.json:
        print(render_json(report))
    else:
        print(render_profile_text(report, color=color))

    if args.min_health > 0 and report.health_score < args.min_health:
        return 1
    return 0


def _cmd_report(args: argparse.Namespace, *, color: bool | None) -> int:
    traj = parse_trajectory(args.trace, fmt=args.format)
    prof = profile_trajectory(traj)
    baseline = None
    diff_rep = None
    check_rep = None

    if args.baseline:
        baseline = parse_trajectory(args.baseline, fmt=args.baseline_format or args.format)
        diff_rep = diff_trajectories(baseline, traj)
    if args.contract:
        contract = load_contract(args.contract)
        check_rep = contract.evaluate(traj, profile=prof)

    html_doc = render_html_report(
        traj,
        profile=prof,
        check=check_rep,
        diff=diff_rep,
        baseline=baseline,
        title=args.title,
    )
    out_path = _write_text(args.out, html_doc)

    junit_path = None
    if args.junit:
        junit_path = _write_text(
            args.junit,
            render_junit_xml(check=check_rep, diff=diff_rep, profile=prof),
        )

    print(f"HTML report written to: {out_path} ({len(html_doc):,} bytes)")
    if junit_path:
        print(f"JUnit XML written to:   {junit_path}")
    print(f"Summary: trace={traj.trace_id} | health={prof.health_score:.1f} ({prof.grade})", end="")
    if check_rep is not None:
        print(f" | contract={'PASS' if check_rep.passed else 'FAIL'} ({check_rep.passed_count}/{check_rep.total_rules})", end="")
    if diff_rep is not None:
        print(f" | diff={diff_rep.severity.upper()} ({diff_rep.similarity_score:.0%} match)", end="")
    print()

    if args.strict:
        if check_rep is not None and not check_rep.passed:
            return 1
        if diff_rep is not None and _SEVERITY_RANK.get(diff_rep.severity, 0) >= 2:
            return 1
    return 0


def _cmd_demo(args: argparse.Namespace, *, color: bool | None) -> int:
    """Run an offline zero-key showcase comparing a clean baseline vs a regressed candidate."""
    base_rt = MockToolRuntime("demo-baseline-v1", model="claude-sonnet-4", agent_name="bugfix-agent")
    (
        base_rt.register("read_file", returns={"path": "src/auth.py", "lines": 84}, latency_ms=28)
        .register("edit_file", returns={"applied": True, "hunks": 1}, latency_ms=35)
        .register("run_tests", returns={"passed": 42, "failed": 0}, latency_ms=420)
    )
    baseline = run_scripted_simulation(
        base_rt,
        user_prompt="Fix expired JWT clock-skew handling in src/auth.py and verify unit tests.",
        turns=[
            ScriptedTurn(
                reasoning="Read src/auth.py to locate the token expiry check.",
                tool_calls=[("read_file", {"path": "src/auth.py", "request_id": "req_base_01"})],
                input_tokens=2200,
                output_tokens=160,
                cached_input_tokens=0,
                duration_ms=420,
            ),
            ScriptedTurn(
                reasoning="Add 30s leeway to verify_exp and save patch.",
                tool_calls=[("edit_file", {"path": "src/auth.py", "patch": "leeway=30"})],
                input_tokens=2850,
                output_tokens=210,
                cached_input_tokens=2100,
                duration_ms=510,
            ),
            ScriptedTurn(
                content="Applied a 30-second JWT clock-skew leeway in src/auth.py. All 42 tests pass.",
                tool_calls=[("run_tests", {"target": "tests/test_auth.py"})],
                input_tokens=3200,
                output_tokens=140,
                cached_input_tokens=2750,
                duration_ms=380,
            ),
        ],
    )

    cand_rt = MockToolRuntime("demo-candidate-v2", model="claude-sonnet-4", agent_name="bugfix-agent")
    (
        cand_rt.register("read_file", returns={"path": "src/auth.py", "lines": 84}, latency_ms=30)
        .register("grep_search", returns={"matches": ["src/auth.py:44"]}, latency_ms=45)
        .register("edit_file", returns={"applied": True, "hunks": 1}, latency_ms=40)
        .register("run_tests", sequence=[ToolFault("AssertionError: leeway mismatch"), {"passed": 42, "failed": 0}], latency_ms=460)
    )
    candidate = run_scripted_simulation(
        cand_rt,
        user_prompt="Fix expired JWT clock-skew handling in src/auth.py and verify unit tests.",
        turns=[
            ScriptedTurn(
                tool_calls=[("read_file", {"path": "src/auth.py", "request_id": "req_cand_99"})],
                input_tokens=2250,
                output_tokens=170,
                cached_input_tokens=0,
                duration_ms=440,
            ),
            ScriptedTurn(
                tool_calls=[("grep_search", {"query": "verify_exp"})],
                input_tokens=5100,
                output_tokens=220,
                cached_input_tokens=400,
                duration_ms=620,
            ),
            ScriptedTurn(
                tool_calls=[("grep_search", {"query": "verify_exp"})],
                input_tokens=8400,
                output_tokens=240,
                cached_input_tokens=450,
                duration_ms=680,
            ),
            ScriptedTurn(
                tool_calls=[("edit_file", {"path": "src/auth.py", "patch": "leeway=30"})],
                input_tokens=11600,
                output_tokens=210,
                cached_input_tokens=600,
                duration_ms=710,
            ),
            ScriptedTurn(
                tool_calls=[("run_tests", {"target": "tests/test_auth.py"})],
                input_tokens=14200,
                output_tokens=180,
                cached_input_tokens=900,
                duration_ms=640,
            ),
            ScriptedTurn(
                content="Applied JWT clock-skew fix after retry. All 42 tests pass.",
                tool_calls=[("run_tests", {"target": "tests/test_auth.py"})],
                input_tokens=16800,
                output_tokens=150,
                cached_input_tokens=1100,
                duration_ms=590,
            ),
        ],
    )

    contract = (
        Contract("bugfix-ci-guard", description="Zero-loop, cache-efficient bugfix contract")
        .must_call("read_file")
        .must_call_before("read_file", "edit_file")
        .must_call_before("edit_file", "run_tests")
        .forbid_tool("run_shell")
        .max_tool_calls(5)
        .max_loop_cycles(0)
        .min_cache_hit_ratio(0.50)
        .max_context_growth_slope(2000)
        .final_output_matches(contains="42 tests pass")
    )

    check_rep = contract.evaluate(candidate)
    diff_rep = diff_trajectories(baseline, candidate)
    prof_rep = profile_trajectory(candidate)

    print(render_check_text(check_rep, color=color))
    print()
    print(render_diff_text(diff_rep, color=color))
    print()
    print(render_profile_text(prof_rep, color=color))

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        html_file = _write_text(
            out_dir / "demo-report.html",
            render_html_report(
                candidate,
                profile=prof_rep,
                check=check_rep,
                diff=diff_rep,
                baseline=baseline,
                title="trajgauge Demo — Baseline vs Regressed Candidate",
            ),
        )
        junit_file = _write_text(
            out_dir / "demo-junit.xml",
            render_junit_xml(check=check_rep, diff=diff_rep, profile=prof_rep),
        )
        print()
        print(f"Demo artifacts written: {html_file} and {junit_file}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    fmt_choices = ("auto",) + SUPPORTED_FORMATS
    parser = argparse.ArgumentParser(
        prog="trajgauge",
        description="Deterministic agent trajectory evaluator, structural divergence differ, and CI profiler.",
    )
    parser.add_argument("--version", action="version", version=f"trajgauge {__version__}")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI terminal colors.")

    sub = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_insp = sub.add_parser("inspect", help="Parse and summarize a trace file.")
    p_insp.add_argument("trace", help="Path to trace file (OTLP, OpenAI, Anthropic, MCP, coding CLI, or canonical).")
    p_insp.add_argument("--format", default="auto", choices=fmt_choices, help="Trace format (default: auto).")
    p_insp.add_argument("--json", action="store_true", help="Emit canonical Trajectory JSON.")
    p_insp.add_argument("--out", help="Optional path to write canonical Trajectory JSON.")

    # check
    p_chk = sub.add_parser("check", help="Evaluate a trajectory against a declarative YAML/JSON contract.")
    p_chk.add_argument("trace", help="Path to trace file.")
    p_chk.add_argument("-c", "--contract", required=True, help="Path to YAML or JSON contract file.")
    p_chk.add_argument("--format", default="auto", choices=fmt_choices, help="Trace format (default: auto).")
    p_chk.add_argument("--json", action="store_true", help="Emit machine-readable JSON verdict report.")
    p_chk.add_argument("--junit", help="Write JUnit XML report to this path.")
    p_chk.add_argument("--html", help="Write single-file interactive HTML report to this path.")

    # diff
    p_diff = sub.add_parser("diff", help="Noise-aware structural diff and regression attribution between two traces.")
    p_diff.add_argument("baseline", help="Path to baseline trace file.")
    p_diff.add_argument("candidate", help="Path to candidate trace file.")
    p_diff.add_argument("--format", default="auto", choices=fmt_choices, help="Default format for both traces.")
    p_diff.add_argument("--baseline-format", choices=fmt_choices, help="Override baseline trace format.")
    p_diff.add_argument("--candidate-format", choices=fmt_choices, help="Override candidate trace format.")
    p_diff.add_argument(
        "--fail-on",
        default="warning",
        choices=("none", "info", "warning", "critical"),
        help="Minimum regression severity that triggers non-zero CI exit code (default: warning).",
    )
    p_diff.add_argument("--token-threshold", type=float, default=0.20, help="Token regression ratio threshold (default: 0.20).")
    p_diff.add_argument("--cost-threshold", type=float, default=0.25, help="Cost regression ratio threshold (default: 0.25).")
    p_diff.add_argument("--cache-drop-threshold", type=float, default=0.15, help="Cache hit-ratio drop threshold (default: 0.15).")
    p_diff.add_argument("--json", action="store_true", help="Emit machine-readable JSON diff report.")
    p_diff.add_argument("--junit", help="Write JUnit XML report to this path.")
    p_diff.add_argument("--html", help="Write interactive HTML diff & flamegraph report to this path.")

    # profile
    p_prof = sub.add_parser("profile", help="Diagnose tool loops, prompt-cache waste, and context bloat.")
    p_prof.add_argument("trace", help="Path to trace file.")
    p_prof.add_argument("--format", default="auto", choices=fmt_choices, help="Trace format (default: auto).")
    p_prof.add_argument("--min-health", type=float, default=0.0, help="Fail with exit code 1 if health score is below this value.")
    p_prof.add_argument("--json", action="store_true", help="Emit machine-readable JSON profile report.")
    p_prof.add_argument("--junit", help="Write JUnit XML report to this path.")
    p_prof.add_argument("--html", help="Write interactive HTML flamegraph report to this path.")

    # report
    p_rep = sub.add_parser("report", help="Export a single-file dark-mode interactive HTML flamegraph & diff viewer.")
    p_rep.add_argument("trace", help="Path to target (candidate) trace file.")
    p_rep.add_argument("--baseline", help="Optional baseline trace file to embed side-by-side diff.")
    p_rep.add_argument("-c", "--contract", help="Optional YAML/JSON contract file to embed check verdicts.")
    p_rep.add_argument("--format", default="auto", choices=fmt_choices, help="Trace format (default: auto).")
    p_rep.add_argument("--baseline-format", choices=fmt_choices, help="Override baseline trace format.")
    p_rep.add_argument("-o", "--out", default="trajgauge-report.html", help="Destination HTML path.")
    p_rep.add_argument("--junit", help="Optional destination JUnit XML path.")
    p_rep.add_argument("--title", help="Custom HTML page title.")
    p_rep.add_argument("--strict", action="store_true", help="Return exit code 1 if embedded contract or diff fails.")

    # demo
    p_demo = sub.add_parser("demo", help="Run a built-in zero-API-key demonstration comparing baseline vs regressed runs.")
    p_demo.add_argument("--out-dir", help="Optional directory to also write demo-report.html and demo-junit.xml.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    color = False if args.no_color else None

    try:
        if args.command == "inspect":
            return _cmd_inspect(args, color=color)
        if args.command == "check":
            return _cmd_check(args, color=color)
        if args.command == "diff":
            return _cmd_diff(args, color=color)
        if args.command == "profile":
            return _cmd_profile(args, color=color)
        if args.command == "report":
            return _cmd_report(args, color=color)
        if args.command == "demo":
            return _cmd_demo(args, color=color)
    except (FileNotFoundError, TraceParseError, YamlParseError, ValueError) as exc:
        print(f"trajgauge error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
