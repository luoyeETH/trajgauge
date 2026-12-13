"""Programmatic trace audit pipeline: parse, check, diff, profile, and export reports.

Usage:
    PYTHONPATH=src python3 examples/custom_contract_workflow.py
    PYTHONPATH=src python3 examples/custom_contract_workflow.py --out-dir /tmp/trajgauge-out
"""

from __future__ import annotations

import argparse
from pathlib import Path

from trajgauge import (
    detect_and_parse,
    diff_trajectories,
    load_contract,
    profile_trajectory,
    render_check_text,
    render_diff_text,
    render_html_report,
    render_junit_xml,
    render_profile_text,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = REPO_ROOT / "fixtures"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a programmatic trajgauge audit workflow.")
    parser.add_argument("--out-dir", help="Optional output directory for HTML and JUnit XML artifacts.")
    args = parser.parse_args()

    baseline = detect_and_parse(FIXTURES / "otlp_baseline.json")
    candidate = detect_and_parse(FIXTURES / "otlp_regressed_loop.json")
    contract = load_contract(FIXTURES / "contracts" / "coding_agent_contract.yaml")

    base_check = contract.evaluate(baseline)
    cand_check = contract.evaluate(candidate)
    diff_report = diff_trajectories(baseline, candidate)
    cand_profile = profile_trajectory(candidate)

    print("=== Baseline Contract Check ===")
    print(render_check_text(base_check, color=False))
    print("\n=== Candidate Contract Check ===")
    print(render_check_text(cand_check, color=False))
    print("\n=== Baseline vs Candidate Structural Diff ===")
    print(render_diff_text(diff_report, color=False))
    print("\n=== Candidate Efficiency Profile ===")
    print(render_profile_text(cand_profile, color=False))

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        html_path = out_dir / "audit-report.html"
        junit_path = out_dir / "audit-junit.xml"
        html_path.write_text(
            render_html_report(
                candidate,
                profile=cand_profile,
                check=cand_check,
                diff=diff_report,
                baseline=baseline,
                title="trajgauge Custom Audit — Baseline vs Regressed PR",
            ),
            encoding="utf-8",
        )
        junit_path.write_text(
            render_junit_xml(check=cand_check, diff=diff_report, profile=cand_profile),
            encoding="utf-8",
        )
        print(f"\nExported interactive HTML report to {html_path}")
        print(f"Exported CI JUnit XML report to     {junit_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
