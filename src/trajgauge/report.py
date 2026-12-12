"""Multi-format report renderers: ANSI terminal tables, JSON, and JUnit XML."""

from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET
from typing import Any

from trajgauge.assertions import CheckReport
from trajgauge.diff import DiffReport
from trajgauge.html_report import render_html_report
from trajgauge.model import Step, StepKind, Trajectory
from trajgauge.profiler import ProfileReport

__all__ = [
    "render_check_text",
    "render_diff_text",
    "render_html_report",
    "render_inspect_text",
    "render_json",
    "render_junit_xml",
    "render_profile_text",
]


class _Ansi:
    """Minimal ANSI color helper respecting NO_COLOR and explicit flags."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled and not os.environ.get("NO_COLOR")

    def wrap(self, text: str, code: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self.wrap(text, "1")

    def dim(self, text: str) -> str:
        return self.wrap(text, "2")

    def green(self, text: str) -> str:
        return self.wrap(text, "32")

    def red(self, text: str) -> str:
        return self.wrap(text, "31")

    def yellow(self, text: str) -> str:
        return self.wrap(text, "33")

    def cyan(self, text: str) -> str:
        return self.wrap(text, "36")

    def magenta(self, text: str) -> str:
        return self.wrap(text, "35")


def _default_color() -> bool:
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _trunc(text: str, width: int) -> str:
    clean = " ".join(str(text).split())
    if len(clean) <= width:
        return clean
    return clean[: max(width - 3, 1)] + "..."


def _fmt_usd_delta(amount: float) -> str:
    sign = "+" if amount >= 0 else "-"
    return f"{sign}${abs(amount):.4f}"


def _format_table(headers: list[str], rows: list[list[str]], *, max_widths: list[int] | None = None) -> str:
    if not rows:
        return "  (none)"
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    if max_widths:
        widths = [min(w, mw) if mw else w for w, mw in zip(widths, max_widths)]

    def fmt_row(cols: list[str]) -> str:
        return "  " + "  ".join(_trunc(c, widths[i]).ljust(widths[i]) for i, c in enumerate(cols))

    lines = [
        fmt_row(headers),
        "  " + "  ".join("-" * w for w in widths),
    ]
    for row in rows:
        lines.append(fmt_row(row))
    return "\n".join(lines)


def _step_preview(step: Step) -> str:
    if step.is_error and step.error:
        return f"ERR: {_trunc(step.error, 52)}"
    if step.kind == StepKind.TOOL_CALL:
        arg_str = json.dumps(step.arguments, ensure_ascii=False, separators=(",", ":"))
        return _trunc(arg_str, 56)
    if step.kind == StepKind.TOOL_RESULT:
        raw = step.content or json.dumps(step.result, ensure_ascii=False)
        return _trunc(raw, 56)
    if step.content:
        return _trunc(step.content, 56)
    return ""


def render_inspect_text(trajectory: Trajectory, *, color: bool | None = None) -> str:
    """Render a canonical Trajectory as a clean terminal summary + step timeline."""
    c = _Ansi(_default_color() if color is None else color)
    u = trajectory.total_usage
    lines = [
        c.bold(f"Trajectory: {trajectory.trace_id}") + c.dim(f"  [{trajectory.source_format}]"),
        (
            f"  Model: {trajectory.model or 'unknown'} | Agent: {trajectory.agent_name or 'n/a'} | "
            f"Duration: {trajectory.total_duration_ms:,.1f} ms"
        ),
        (
            f"  Steps: {len(trajectory.steps)} (LLM turns: {len(trajectory.llm_turns)}, "
            f"Tool calls: {len(trajectory.tool_calls)}, Errors: {len(trajectory.error_steps)})"
        ),
        (
            f"  Tokens: {u.total_tokens:,} (in={u.input_tokens:,}, cached={u.cached_input_tokens:,} "
            f"[{u.cache_hit_ratio:.1%}], out={u.output_tokens:,}) | Est. Cost: ${u.estimated_usd:.4f}"
        ),
        "",
        c.bold("Execution Timeline:"),
    ]

    rows: list[list[str]] = []
    for step in trajectory.steps:
        tok_s = f"{step.usage.total_tokens:,}" if step.usage.total_tokens > 0 else "-"
        dur_s = f"{step.duration_ms:.0f}ms" if step.duration_ms > 0 else "-"
        kind_s = step.kind.value + ("!" if step.is_error else "")
        rows.append([str(step.index), kind_s, step.name or "-", dur_s, tok_s, _step_preview(step)])

    lines.append(_format_table(["IDX", "KIND", "NAME", "DUR", "TOKENS", "DETAIL"], rows))
    return "\n".join(lines)


def render_check_text(report: CheckReport, *, color: bool | None = None) -> str:
    """Render a CheckReport as a clear CI pass/fail terminal table."""
    c = _Ansi(_default_color() if color is None else color)
    badge = c.green("PASS") if report.passed else c.red("FAIL")
    lines = [
        f"{c.bold('Contract Check:')} {report.contract_name}  [{badge}]",
        (
            f"  Trace: {report.trace_id} | Passed: {report.passed_count}/{report.total_rules} | "
            f"Errors: {report.error_count} | Warnings: {report.warning_count}"
        ),
        "",
    ]

    rows: list[list[str]] = []
    for v in report.verdicts:
        if v.passed:
            st = "PASS"
        elif v.severity == "warning":
            st = "WARN"
        else:
            st = "FAIL"
        steps_s = ",".join(str(i) for i in v.offending_steps[:6])
        if len(v.offending_steps) > 6:
            steps_s += f"...(+{len(v.offending_steps) - 6})"
        rows.append([
            st,
            v.rule_id,
            str(v.expected) if v.expected is not None else "-",
            str(v.actual) if v.actual is not None else "-",
            steps_s or "-",
            v.message,
        ])

    lines.append(
        _format_table(
            ["STATUS", "RULE", "EXPECTED", "ACTUAL", "STEPS", "MESSAGE"],
            rows,
            max_widths=[6, 28, 22, 22, 16, 68],
        )
    )
    return "\n".join(lines)


def render_diff_text(report: DiffReport, *, color: bool | None = None) -> str:
    """Render a DiffReport with divergence pinpointing, regressions, and token attribution."""
    c = _Ansi(_default_color() if color is None else color)
    sev_label = report.severity.upper()
    if report.severity == "critical":
        sev_badge = c.red(sev_label)
    elif report.severity == "warning":
        sev_badge = c.yellow(sev_label)
    elif report.severity == "info":
        sev_badge = c.cyan(sev_label)
    else:
        sev_badge = c.green("CLEAN")

    lines = [
        f"{c.bold('Trajectory Diff:')} {report.baseline_trace_id} -> {report.candidate_trace_id}  [{sev_badge}]",
        (
            f"  Similarity: {report.similarity_score:.1%} | "
            f"Tokens: {report.baseline_usage.total_tokens:,} -> {report.candidate_usage.total_tokens:,} "
            f"({report.token_delta:+,}, {report.token_delta_pct:+.1%})"
        ),
        (
            f"  Est. Cost: ${report.baseline_usage.estimated_usd:.4f} -> "
            f"${report.candidate_usage.estimated_usd:.4f} "
            f"({_fmt_usd_delta(report.cost_delta_usd)}, {report.cost_delta_pct:+.1%}) | "
            f"Cache Delta: {report.cache_ratio_delta:+.1%} | "
            f"Duration Delta: {report.duration_delta_ms:+,.1f} ms"
        ),
    ]

    if report.first_divergence is not None:
        d = report.first_divergence
        lines.extend(
            [
                "",
                c.bold("First Divergence:")
                + f" [{d.kind}] base_step={d.baseline_step_index} -> cand_step={d.candidate_step_index} | {d.reason}",
            ]
        )
    else:
        lines.extend(["", c.green("First Divergence: none (structurally identical after noise normalization)")])

    if report.regressions:
        lines.extend(["", c.bold("Regressions:")])
        reg_rows = [
            [
                r.severity.upper(),
                r.kind,
                ",".join(str(i) for i in r.candidate_steps[:6]) or "-",
                r.message,
            ]
            for r in report.regressions
        ]
        lines.append(
            _format_table(
                ["SEV", "KIND", "CAND_STEPS", "MESSAGE"],
                reg_rows,
                max_widths=[8, 22, 16, 74],
            )
        )

    lines.extend(["", c.bold("Structural Alignment:")])
    align_rows: list[list[str]] = []
    for row in report.aligned_steps:
        b_col = f"#{row.baseline_step_index} {row.baseline_name}" if row.baseline_step_index is not None else "-"
        c_col = f"#{row.candidate_step_index} {row.candidate_name}" if row.candidate_step_index is not None else "-"
        tok_s = f"{row.token_delta:+,}" if row.token_delta != 0 else "0"
        align_rows.append([str(row.position), row.status.upper(), b_col, c_col, tok_s, row.note])
    lines.append(
        _format_table(
            ["POS", "STATUS", "BASELINE", "CANDIDATE", "TOK_DELTA", "NOTE"],
            align_rows,
            max_widths=[4, 11, 24, 24, 10, 46],
        )
    )

    if report.tool_attribution:
        lines.extend(["", c.bold("Token & Cost Delta Attribution:")])
        attr_rows = [
            [
                a.name,
                f"{a.baseline_calls}->{a.candidate_calls}",
                f"{a.baseline_tokens:,}->{a.candidate_tokens:,}",
                f"{a.token_delta:+,}",
                _fmt_usd_delta(a.cost_delta_usd),
            ]
            for a in report.tool_attribution
        ]
        lines.append(
            _format_table(["TOOL / PHASE", "CALLS", "TOKENS", "TOKEN_DELTA", "COST_DELTA"], attr_rows)
        )

    return "\n".join(lines)


def render_profile_text(report: ProfileReport, *, color: bool | None = None) -> str:
    """Render a ProfileReport as a clear efficiency & health terminal summary."""
    c = _Ansi(_default_color() if color is None else color)
    grade_str = f"{report.health_score:.1f}/100 (Grade {report.grade})"
    if report.health_score >= 80:
        grade_badge = c.green(grade_str)
    elif report.health_score >= 60:
        grade_badge = c.yellow(grade_str)
    else:
        grade_badge = c.red(grade_str)

    u = report.total_usage
    cg = report.context_growth
    cm = report.cache
    lines = [
        f"{c.bold('Trajectory Profile:')} {report.trace_id}  [Health: {grade_badge}]",
        (
            f"  Model: {report.model or 'unknown'} | Steps: {report.total_steps} | "
            f"LLM Turns: {report.total_llm_turns} | Tool Calls: {report.total_tool_calls} | "
            f"Errors: {report.error_count}"
        ),
        (
            f"  Tokens: {u.total_tokens:,} (in={u.input_tokens:,}, out={u.output_tokens:,}) | "
            f"Est. Cost: ${u.estimated_usd:.4f} | Duration: {report.total_duration_ms:,.1f} ms"
        ),
        (
            f"  Prompt Cache: {cm.cache_hit_ratio:.1%} hit ratio | "
            f"Missed cacheable: {cm.wasted_uncached_tokens:,} tok "
            f"(~${cm.estimated_missed_savings_usd:.4f} wasted)"
        ),
        (
            f"  Context Growth: {cg.slope_tokens_per_turn:+,.1f} tok/turn "
            f"(R²={cg.r_squared:.2f}, peak={cg.peak_input_tokens:,}, "
            f"factor={cg.growth_factor:.2f}x, bloat={'YES' if cg.is_bloating else 'no'})"
        ),
        f"  Loops: {len(report.loops)} pattern(s) ({report.max_loop_cycles} extra cycle(s)) | Redundant retries: {len(report.redundant_retries)}",
    ]

    if report.tool_stats:
        lines.extend(["", c.bold("Tool Breakdown:")])
        t_rows = [
            [
                t.name,
                str(t.calls),
                str(t.errors),
                str(t.redundant_calls),
                f"{t.total_duration_ms:.0f}ms",
                f"{t.avg_duration_ms:.0f}ms",
            ]
            for t in report.tool_stats
        ]
        lines.append(_format_table(["TOOL", "CALLS", "ERRORS", "REDUNDANT", "TOTAL_DUR", "AVG_DUR"], t_rows))

    if report.findings:
        lines.extend(["", c.bold("Diagnostic Findings:")])
        f_rows = [
            [
                f.severity.upper(),
                f.code,
                ",".join(str(i) for i in f.step_indices[:6]) or "-",
                f.message,
            ]
            for f in report.findings
        ]
        lines.append(
            _format_table(
                ["SEV", "CODE", "STEPS", "MESSAGE"],
                f_rows,
                max_widths=[8, 16, 16, 74],
            )
        )
    else:
        lines.extend(["", c.green("Diagnostic Findings: no efficiency issues detected.")])

    return "\n".join(lines)


def render_json(payload: Any, *, indent: int = 2) -> str:
    """Serialize any trajgauge report, Trajectory, or dict to canonical JSON."""
    if hasattr(payload, "to_dict"):
        data = payload.to_dict()
    else:
        data = payload
    return json.dumps(data, indent=indent, ensure_ascii=False)


def render_junit_xml(
    *,
    check: CheckReport | None = None,
    diff: DiffReport | None = None,
    profile: ProfileReport | None = None,
    suite_name: str = "trajgauge",
    fail_on_diff: str = "warning",
    min_health: float | None = None,
) -> str:
    """Generate standards-compliant JUnit XML for GitHub Actions and CI test tabs."""
    root = ET.Element("testsuites", {"name": suite_name})
    total_tests = 0
    total_failures = 0

    if check is not None:
        suite = ET.SubElement(
            root,
            "testsuite",
            {
                "name": f"contract:{check.contract_name}",
                "tests": str(check.total_rules),
                "failures": str(check.error_count),
                "errors": "0",
                "skipped": "0",
            },
        )
        total_tests += check.total_rules
        total_failures += check.error_count
        for v in check.verdicts:
            tc = ET.SubElement(
                suite,
                "testcase",
                {
                    "classname": f"trajgauge.contract.{check.contract_name}",
                    "name": v.rule_id,
                },
            )
            if not v.passed and v.severity == "error":
                fail = ET.SubElement(
                    tc,
                    "failure",
                    {"type": v.rule_type, "message": v.message},
                )
                fail.text = (
                    f"Rule: {v.rule_id} ({v.rule_type})\n"
                    f"Trace: {check.trace_id}\n"
                    f"Expected: {v.expected}\n"
                    f"Actual: {v.actual}\n"
                    f"Offending steps: {v.offending_steps}\n"
                    f"Detail: {v.message}"
                )
            elif not v.passed:
                out = ET.SubElement(tc, "system-out")
                out.text = f"[WARNING] {v.message} (steps={v.offending_steps})"

    if diff is not None:
        sev_rank = {"none": 0, "info": 1, "warning": 2, "critical": 3}
        min_fail_rank = sev_rank.get(fail_on_diff.lower(), 2)
        cases = max(1, len(diff.regressions) + 1)
        failing_regs = [
            r for r in diff.regressions if sev_rank.get(r.severity, 0) >= min_fail_rank and min_fail_rank > 0
        ]
        struct_failed = (
            diff.first_divergence is not None
            and sev_rank.get(diff.severity, 0) >= min_fail_rank
            and min_fail_rank > 0
        )
        suite_fails = len(failing_regs) + (1 if struct_failed else 0)
        suite = ET.SubElement(
            root,
            "testsuite",
            {
                "name": f"diff:{diff.baseline_trace_id}->{diff.candidate_trace_id}",
                "tests": str(cases),
                "failures": str(suite_fails),
                "errors": "0",
                "skipped": "0",
            },
        )
        total_tests += cases
        total_failures += suite_fails

        align_tc = ET.SubElement(
            suite,
            "testcase",
            {"classname": "trajgauge.diff", "name": "structural_alignment"},
        )
        if struct_failed and diff.first_divergence is not None:
            d = diff.first_divergence
            fail = ET.SubElement(
                align_tc,
                "failure",
                {
                    "type": d.kind,
                    "message": (
                        f"First divergence at base step {d.baseline_step_index} -> "
                        f"cand step {d.candidate_step_index}: {d.reason}"
                    ),
                },
            )
            fail.text = (
                f"Similarity: {diff.similarity_score:.1%}\n"
                f"Token Delta: {diff.token_delta:+,} ({diff.token_delta_pct:+.1%})\n"
                f"Cost Delta: {_fmt_usd_delta(diff.cost_delta_usd)}\n"
                f"First Divergence: {d.kind} ({d.reason})"
            )

        for r in diff.regressions:
            tc = ET.SubElement(
                suite,
                "testcase",
                {"classname": "trajgauge.diff.regression", "name": r.kind},
            )
            if sev_rank.get(r.severity, 0) >= min_fail_rank and min_fail_rank > 0:
                fail = ET.SubElement(
                    tc,
                    "failure",
                    {"type": r.kind, "message": r.message},
                )
                fail.text = (
                    f"Severity: {r.severity}\n"
                    f"Baseline steps: {r.baseline_steps}\n"
                    f"Candidate steps: {r.candidate_steps}\n"
                    f"Delta: {r.delta}\n"
                    f"Detail: {r.message}"
                )

    if profile is not None:
        health_failed = min_health is not None and profile.health_score < min_health
        suite = ET.SubElement(
            root,
            "testsuite",
            {
                "name": f"profile:{profile.trace_id}",
                "tests": "1",
                "failures": "1" if health_failed else "0",
                "errors": "0",
                "skipped": "0",
            },
        )
        total_tests += 1
        total_failures += 1 if health_failed else 0
        tc = ET.SubElement(
            suite,
            "testcase",
            {"classname": "trajgauge.profile", "name": "trajectory_health"},
        )
        if health_failed:
            fail = ET.SubElement(
                tc,
                "failure",
                {
                    "type": "health_threshold",
                    "message": (
                        f"Health score {profile.health_score:.1f} ({profile.grade}) "
                        f"< minimum {min_health:.1f}"
                    ),
                },
            )
            fail.text = "\n".join(f"[{f.severity}] {f.code}: {f.message}" for f in profile.findings)

    root.set("tests", str(total_tests))
    root.set("failures", str(total_failures))
    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n{xml_body}\n'
