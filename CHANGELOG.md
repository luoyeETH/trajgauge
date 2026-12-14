# Changelog

All notable changes to `trajgauge` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-04-15

### Added
- **Canonical Execution Graph (`trajgauge.model`)**: Typed `Trajectory`, `Step`, `StepKind`, and `TokenUsage` data structures with causal parent DAG linking, model pricing estimation, and deterministic JSON serialization.
- **Multi-Format Trace Adapters (`trajgauge.parsers`)**: Automatic format detection and normalization across 5 trace formats: OpenTelemetry GenAI (`gen_ai.*` OTLP JSON), OpenAI Chat Completions tool loops, Anthropic Messages (`thinking` / `tool_use` / `tool_result`), MCP JSON-RPC 2.0 cassettes/JSONL, and Coding CLI session logs (Claude Code & Codex CLI), plus canonical `trajgauge.v1` JSON.
- **Declarative & Fluent Contract Engine (`trajgauge.assertions`)**: YAML/JSON declarative contracts (with pure-stdlib YAML subset fallback and JSON Schema validator) and fluent Python `Contract` DSL covering `must_call`, `forbid_tool`, `must_call_before`, `max_steps`, `max_tool_calls`, `max_tokens`, `max_cost_usd`, `max_loop_cycles`, `min_cache_hit_ratio`, `max_context_growth_slope`, `tool_arg_matches`, `final_output_matches`, and `max_error_steps` with exact offending step indices.
- **Noise-Aware Structural Differ (`trajgauge.diff`)**: Volatile ID/timestamp/wording normalization, weighted Needleman-Wunsch alignment, exact first-divergence locator, regression classification, and per-step / per-tool token & USD delta attribution.
- **Efficiency & Loop Profiler (`trajgauge.profiler`)**: Consecutive repeat & oscillating cycle detection, redundant retry grouping, prompt-cache hit ratio & missed-savings estimation, OLS context-growth slope analysis, and 0–100 health grading.
- **Deterministic Mock-Tool Simulator (`trajgauge.simulator`)**: `MockToolRuntime`, scriptable tool responses and `ToolFault` injection, `ScriptedTurn` runner, and `unittest`/`pytest`-compatible CI assertion helpers.
- **Multi-Format Reporting (`trajgauge.report`, `trajgauge.html_report`)**: ANSI terminal tables, machine-readable JSON, CI-ready JUnit XML, and a single-file, zero-CDN, dark-mode interactive HTML flamegraph & side-by-side trajectory diff viewer.
- **CLI (`trajgauge.cli`)**: Full `inspect`, `check`, `diff`, `profile`, `report`, and `demo` subcommands with deterministic CI exit codes.
- **Fixtures, Examples, Tests & CI**: Realistic multi-format trace fixtures, sample YAML/JSON contracts, runnable CI examples, 34-test unit/E2E suite, and Python 3.11–3.13 GitHub Actions workflow.
