"""trajgauge: Deterministic agent trajectory evaluator, structural differ, and CI profiler."""

from __future__ import annotations

from trajgauge.assertions import CheckReport, Contract, RuleVerdict, load_contract, parse_contract_text
from trajgauge.diff import (
    AlignedStep,
    ArgDiff,
    DiffReport,
    DivergencePoint,
    RegressionFlag,
    ToolCostAttribution,
    diff_trajectories,
)
from trajgauge.model import Step, StepKind, TokenUsage, Trajectory, estimate_cost_usd
from trajgauge.parsers import (
    SUPPORTED_FORMATS,
    TraceParseError,
    detect_and_parse,
    detect_format,
    parse_payload,
    parse_trajectory,
)
from trajgauge.profiler import (
    CacheMetrics,
    ContextGrowthMetrics,
    LoopCycle,
    ProfileFinding,
    ProfileReport,
    RedundantRetry,
    ToolStat,
    profile_trajectory,
)
from trajgauge.report import (
    render_check_text,
    render_diff_text,
    render_html_report,
    render_inspect_text,
    render_json,
    render_junit_xml,
    render_profile_text,
)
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

__version__ = "0.1.0"

__all__ = [
    "AlignedStep",
    "ArgDiff",
    "CacheMetrics",
    "CheckReport",
    "ContextGrowthMetrics",
    "Contract",
    "DiffReport",
    "DivergencePoint",
    "LoopCycle",
    "MockToolRuntime",
    "ProfileFinding",
    "ProfileReport",
    "RedundantRetry",
    "RegressionFlag",
    "RuleVerdict",
    "SUPPORTED_FORMATS",
    "ScriptedTurn",
    "Step",
    "StepKind",
    "TokenUsage",
    "ToolCostAttribution",
    "ToolFault",
    "ToolStat",
    "TraceParseError",
    "Trajectory",
    "TrajectoryAssertionsMixin",
    "__version__",
    "assert_min_health",
    "assert_no_regression",
    "assert_trajectory_contract",
    "detect_and_parse",
    "detect_format",
    "diff_trajectories",
    "estimate_cost_usd",
    "load_contract",
    "parse_contract_text",
    "parse_payload",
    "parse_trajectory",
    "profile_trajectory",
    "render_check_text",
    "render_diff_text",
    "render_html_report",
    "render_inspect_text",
    "render_json",
    "render_junit_xml",
    "render_profile_text",
    "run_scripted_simulation",
]
