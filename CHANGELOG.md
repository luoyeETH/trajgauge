# Changelog

All notable changes to `trajgauge` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-12-15

### Fixed

- **Consistent signed USD delta formatting** (`trajgauge.report`, `trajgauge.html_report`): standardized `+$0.0000` / `-$0.0000` cost-delta rendering across terminal diff summaries, per-tool attribution tables, JUnit XML failure payloads, and HTML reports.
- **Pure-stdlib YAML tab indentation check** (`trajgauge.yaml_lite`): reject leading tab characters reliably before indentation measurement.
- **Contract token-verdict copy** (`trajgauge.assertions`): avoided redundant `"Total total tokens"` phrasing when reporting total-token budget verdicts.

### Added

- **34-test unit, parser, contract, diff, profiler & CLI suite** (`tests/`): comprehensive zero-dependency `unittest` verification covering all 5 trace adapters, YAML fallback, declarative/fluent rules, Needleman-Wunsch diffing, OLS context slope, simulator fault injection, and CLI exit codes.
- **Runnable CI examples, GitHub Actions & documentation** (`examples/`, `.github/workflows/ci.yml`, `README.md`): end-to-end CI regression and custom workflow scripts, Python 3.11–3.13 CI workflow, architecture diagram, verified CLI captures, `CONTRIBUTING.md`, and `SECURITY.md`.

## [0.2.0] - 2026-12-10

### Added

- **Deterministic Mock-Tool Simulator (`trajgauge.simulator`)**: `MockToolRuntime`, scriptable tool responses and `ToolFault` injection, `ScriptedTurn` runner, and `unittest`/`pytest`-compatible CI assertion helpers (`assert_trajectory_contract`, `assert_no_regression`, `assert_min_health`).
- **Multi-Format CI Reporting (`trajgauge.report`, `trajgauge.html_report`)**: ANSI terminal tables, machine-readable JSON, CI-ready JUnit XML, and a single-file, zero-CDN, dark-mode interactive HTML flamegraph & side-by-side trajectory diff viewer.
- **Full CLI (`trajgauge.cli`)**: `inspect`, `check`, `diff`, `profile`, `report`, and `demo` subcommands with deterministic CI exit codes.
- **Multi-Format Fixtures & Sample Contracts (`fixtures/`)**: realistic OTLP baseline/regressed traces, OpenAI tool loop, Anthropic Messages, MCP JSON-RPC cassette, Claude Code / Codex CLI JSONL sessions, and sample YAML/JSON contracts.

## [0.1.0] - 2026-11-30

### Added

- **Canonical Execution Graph (`trajgauge.model`, `trajgauge.yaml_lite`)**: typed `Trajectory`, `Step`, `StepKind`, and `TokenUsage` data structures with causal parent DAG linking, model pricing estimation, deterministic JSON serialization, and a zero-dependency YAML subset parser.
- **Multi-Format Trace Adapters (`trajgauge.parsers`)**: automatic format detection and normalization across 5 trace formats — OpenTelemetry GenAI (`gen_ai.*` OTLP JSON), OpenAI Chat Completions tool loops, Anthropic Messages (`thinking` / `tool_use` / `tool_result`), MCP JSON-RPC 2.0 cassettes/JSONL, and Coding CLI session logs (Claude Code & Codex CLI), plus canonical `trajgauge.v1` JSON.
- **Efficiency & Loop Profiler (`trajgauge.profiler`)**: consecutive repeat & oscillating cycle detection, redundant retry grouping, prompt-cache hit ratio & missed-savings estimation, OLS context-growth slope analysis, and 0–100 health grading.
- **Declarative & Fluent Contract Engine (`trajgauge.assertions`)**: YAML/JSON declarative contracts (with stdlib JSON Schema validator) and fluent Python `Contract` DSL covering ordering, tool bans, call/step/token/cost budgets, loop/cache/slope thresholds, argument matching, and final-output assertions with exact offending step indices.
- **Noise-Aware Structural Differ (`trajgauge.diff`)**: volatile ID/timestamp/wording normalization, weighted Needleman-Wunsch alignment, exact first-divergence locator, regression classification, and per-step / per-tool token & USD delta attribution.

[0.2.1]: https://github.com/luoyeETH/trajgauge/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/luoyeETH/trajgauge/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/luoyeETH/trajgauge/releases/tag/v0.1.0
