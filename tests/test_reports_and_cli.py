"""Tests for terminal/JSON/JUnit XML/HTML report renderers and CLI E2E exit codes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from trajgauge.assertions import load_contract
from trajgauge.diff import diff_trajectories
from trajgauge.parsers import detect_and_parse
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

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = REPO_ROOT / "fixtures"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["NO_COLOR"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "trajgauge", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestReports(unittest.TestCase):
    def test_text_json_junit_and_html_reports(self) -> None:
        base = detect_and_parse(FIXTURES / "otlp_baseline.json")
        cand = detect_and_parse(FIXTURES / "otlp_regressed_loop.json")
        contract = load_contract(FIXTURES / "contracts" / "coding_agent_contract.yaml")

        chk = contract.evaluate(cand)
        diff = diff_trajectories(base, cand)
        prof = profile_trajectory(cand)

        self.assertIn("Execution Timeline", render_inspect_text(base, color=False))
        self.assertIn("FAIL", render_check_text(chk, color=False))
        self.assertIn("First Divergence:", render_diff_text(diff, color=False))
        self.assertIn("+$", render_diff_text(diff, color=False))
        self.assertIn("Grade F", render_profile_text(prof, color=False))

        # JSON validity
        parsed_json = json.loads(render_json(diff))
        self.assertEqual(parsed_json["severity"], "critical")

        # JUnit XML validity
        xml_text = render_junit_xml(check=chk, diff=diff, profile=prof, min_health=70.0)
        root = ET.fromstring(xml_text)
        self.assertEqual(root.tag, "testsuites")
        suites = root.findall("testsuite")
        self.assertEqual(len(suites), 3)
        self.assertGreater(int(root.attrib["failures"]), 0)
        failures = root.findall(".//failure")
        self.assertGreaterEqual(len(failures), chk.error_count + 1)

        # Single-file zero-CDN dark-mode HTML report validity
        html_doc = render_html_report(cand, profile=prof, check=chk, diff=diff, baseline=base)
        self.assertTrue(html_doc.startswith("<!DOCTYPE html>"))
        self.assertNotIn("http://", html_doc)
        self.assertNotIn("https://", html_doc)
        self.assertIn('id="flamegraph-svg"', html_doc)
        self.assertIn("Exact First Divergence", html_doc)
        self.assertIn("Contract Verdicts", html_doc)
        self.assertIn("Per-Tool Token", html_doc)


class TestCliEndToEnd(unittest.TestCase):
    def test_inspect_json_and_text(self) -> None:
        res = _run_cli("inspect", "fixtures/openai_tool_loop.json")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("openai-triage-2026-04", res.stdout)

        res_json = _run_cli("inspect", "fixtures/anthropic_messages.json", "--json")
        self.assertEqual(res_json.returncode, 0, res_json.stderr)
        payload = json.loads(res_json.stdout)
        self.assertEqual(payload["source_format"], "anthropic")

    def test_check_pass_and_fail_exit_codes_and_artifacts(self) -> None:
        res_pass = _run_cli(
            "check",
            "fixtures/otlp_baseline.json",
            "--contract",
            "fixtures/contracts/coding_agent_contract.yaml",
        )
        self.assertEqual(res_pass.returncode, 0, res_pass.stdout + res_pass.stderr)
        self.assertIn("[PASS]", res_pass.stdout)

        with tempfile.TemporaryDirectory() as tmpdir:
            junit_out = Path(tmpdir) / "check.xml"
            html_out = Path(tmpdir) / "check.html"
            res_fail = _run_cli(
                "check",
                "fixtures/otlp_regressed_loop.json",
                "--contract",
                "fixtures/contracts/coding_agent_contract.yaml",
                "--junit",
                str(junit_out),
                "--html",
                str(html_out),
            )
            self.assertEqual(res_fail.returncode, 1)
            self.assertIn("[FAIL]", res_fail.stdout)
            self.assertTrue(junit_out.exists())
            self.assertTrue(html_out.exists())
            ET.fromstring(junit_out.read_text(encoding="utf-8"))
            self.assertIn("flamegraph-svg", html_out.read_text(encoding="utf-8"))

    def test_diff_clean_vs_regressed_exit_codes(self) -> None:
        res_clean = _run_cli("diff", "fixtures/otlp_baseline.json", "fixtures/otlp_baseline.json")
        self.assertEqual(res_clean.returncode, 0, res_clean.stderr)
        self.assertIn("[CLEAN]", res_clean.stdout)

        res_reg = _run_cli("diff", "fixtures/otlp_baseline.json", "fixtures/otlp_regressed_loop.json")
        self.assertEqual(res_reg.returncode, 1)
        self.assertIn("[CRITICAL]", res_reg.stdout)
        self.assertIn("First Divergence:", res_reg.stdout)

        res_nofail = _run_cli(
            "diff",
            "fixtures/otlp_baseline.json",
            "fixtures/otlp_regressed_loop.json",
            "--fail-on",
            "none",
        )
        self.assertEqual(res_nofail.returncode, 0)

    def test_profile_min_health_gate(self) -> None:
        res_ok = _run_cli("profile", "fixtures/otlp_baseline.json", "--min-health", "80")
        self.assertEqual(res_ok.returncode, 0, res_ok.stderr)

        res_fail = _run_cli("profile", "fixtures/otlp_regressed_loop.json", "--min-health", "75")
        self.assertEqual(res_fail.returncode, 1)

    def test_report_and_demo_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            html_file = Path(tmpdir) / "full.html"
            junit_file = Path(tmpdir) / "full.xml"
            res = _run_cli(
                "report",
                "fixtures/otlp_regressed_loop.json",
                "--baseline",
                "fixtures/otlp_baseline.json",
                "--contract",
                "fixtures/contracts/coding_agent_contract.yaml",
                "--out",
                str(html_file),
                "--junit",
                str(junit_file),
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(html_file.exists())
            self.assertTrue(junit_file.exists())
            ET.fromstring(junit_file.read_text(encoding="utf-8"))

            demo_dir = Path(tmpdir) / "demo"
            res_demo = _run_cli("demo", "--out-dir", str(demo_dir))
            self.assertEqual(res_demo.returncode, 0, res_demo.stderr)
            self.assertTrue((demo_dir / "demo-report.html").exists())
            self.assertTrue((demo_dir / "demo-junit.xml").exists())

    def test_missing_file_returns_exit_code_2(self) -> None:
        res = _run_cli("inspect", "fixtures/does_not_exist.json")
        self.assertEqual(res.returncode, 2)
        self.assertIn("trajgauge error:", res.stderr)


if __name__ == "__main__":
    unittest.main()
