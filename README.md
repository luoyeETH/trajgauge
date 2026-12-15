# trajgauge

**Deterministic Agent Trajectory Evaluator, Structural Divergence Differ & CI Profiler.**

[![CI](https://github.com/luoyeETH/trajgauge/actions/workflows/ci.yml/badge.svg)](https://github.com/luoyeETH/trajgauge/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab.svg)](https://www.python.org/downloads/)
[![Zero-Dep Core](https://img.shields.io/badge/core-zero--dependency%20stdlib-10b981.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Catch agent regressions in CI without flaky LLM judges: normalize 5 real trace formats into a canonical Execution Graph, assert declarative tool-call DAG contracts, pinpoint the exact first structural divergence across noisy runs, diagnose loop thrashing / prompt-cache collapse / context bloat, and export a single-file dark-mode interactive HTML flamegraph & diff viewer.

---

## Why `trajgauge`?

LLM-as-a-judge evals are slow, non-deterministic, cost money on every PR, and often miss silent structural regressions—like an agent that still passes the final answer check while burning 6x tokens in a retry loop, breaking prompt caching, or invoking a forbidden shell tool along the way.

| Capability | `trajgauge` | LLM-as-a-Judge Evals | Single-Vendor Trace UIs |
| --- | --- | --- | --- |
| **Determinism & CI Repeatability** | 100% deterministic, zero API keys | Stochastic, model-drift prone | Manual inspection only |
| **Multi-Format Trace Ingestion** | 5 formats + auto-detection (OTLP, OpenAI, Anthropic, MCP, Claude Code/Codex) | Framework-specific wrappers | Single SDK / SaaS lock-in |
| **Declarative Trajectory Contracts** | YAML/JSON + Python DSL (`must_call_before`, `forbid_tool`, schema, cache/slope floors) | Prompt rubrics only | None / alert thresholds |
| **Noise-Aware Structural Diff** | Strips volatile IDs/timestamps/wording; pinpoints exact first diverging step + per-tool token Δ | Pairwise LLM scoring (no step alignment) | Raw side-by-side logs |
| **Efficiency & Bloat Profiling** | Loop/oscillation detector, missed prompt-cache savings, OLS context growth slope | Rarely measured | Basic aggregate counters |
| **CI Artifacts** | JUnit XML + single-file zero-CDN dark-mode HTML flamegraph/diff | Hosted dashboards | Hosted SaaS required |

---

## Architecture

```mermaid
flowchart LR
    subgraph Inputs["Heterogeneous Agent Traces"]
        OTLP["OTLP GenAI JSON"]
        OAI["OpenAI Tool Loops"]
        ANT["Anthropic Messages"]
        MCP["MCP JSON-RPC 2.0"]
        CLI["Claude Code / Codex JSONL"]
        SIM["MockToolRuntime Simulator"]
    end

    DET["Format Auto-Detector & Adapters"]
    GRAPH["Canonical Execution Graph (Trajectory · Steps · Causal DAG · TokenUsage)"]

    subgraph Engines["Deterministic Analysis Engines"]
        CHK["Contract Engine (YAML / JSON / Python DSL)"]
        DIF["Noise-Aware Structural Differ (Needleman-Wunsch · First Divergence)"]
        PRF["Efficiency Profiler (Loops · Prompt Cache · OLS Context Slope)"]
    end

    subgraph Outputs["CI & Developer Reports"]
        TERM["ANSI Terminal Tables & Exit Codes"]
        JSON["Canonical JSON"]
        JUNIT["JUnit XML (CI Test Tabs)"]
        HTML["Single-File Dark-Mode HTML Flamegraph & Diff Viewer"]
    end

    OTLP --> DET
    OAI --> DET
    ANT --> DET
    MCP --> DET
    CLI --> DET
    DET --> GRAPH
    SIM --> GRAPH

    GRAPH --> CHK
    GRAPH --> DIF
    GRAPH --> PRF

    CHK --> TERM
    DIF --> TERM
    PRF --> TERM
    CHK --> JSON
    DIF --> JSON
    PRF --> JSON
    CHK --> JUNIT
    DIF --> JUNIT
    PRF --> JUNIT
    CHK --> HTML
    DIF --> HTML
    PRF --> HTML
```

---

## Supported Trace Formats

`trajgauge` auto-detects and normalizes **5 real-world agent trace formats** (plus its own canonical `trajgauge.v1` JSON):

| Format (`--format`) | Source | Captured Signals |
| --- | --- | --- |
| `otlp` | OpenTelemetry GenAI (`gen_ai.*` `resourceSpans` / spans JSON) | Causal `parentSpanId` tree, tool calls/results, span status errors, nanosecond latencies, cache & reasoning tokens |
| `openai` | OpenAI Chat Completions & tool-call loop JSON/JSONL | `tool_calls` ↔ `tool_call_id` linking, `prompt_tokens_details.cached_tokens`, `reasoning_tokens` |
| `anthropic` | Anthropic Messages API JSON/JSONL | `thinking`, `tool_use` ↔ `tool_result` linking, `cache_read_input_tokens` & `cache_creation_input_tokens` |
| `mcp` | MCP JSON-RPC 2.0 cassettes & JSONL streams | `tools/call`, `resources/read`, `tools/list`, `sampling/createMessage`, JSON-RPC errors & `isError` |
| `coding_cli` | Claude Code & Codex CLI session JSONL logs | `parentUuid` DAG & `costUSD` (Claude Code); `function_call`, `token_count` deltas & tool durations (Codex) |

---

## Quickstart

### Installation

```bash
git clone https://github.com/luoyeETH/trajgauge.git
cd trajgauge

# Editable install (core requires zero third-party packages; Python 3.11+)
pip install -e .

# Optional extras for PyYAML, jsonschema, and pytest
pip install -e ".[full]"
```

You can also run directly from source in a pure-stdlib environment with zero dependencies installed:

```bash
PYTHONPATH=src python3 -m trajgauge demo
```

### Run Against Included Fixtures

```bash
# 1. Inspect any supported trace format (auto-detected)
trajgauge inspect fixtures/openai_tool_loop.json

# 2. Enforce a declarative YAML contract (exit 0 on pass, 1 on failure)
trajgauge check fixtures/otlp_baseline.json \
  --contract fixtures/contracts/coding_agent_contract.yaml

# 3. Catch regressions by diffing a baseline against a regressed candidate
trajgauge diff fixtures/otlp_baseline.json fixtures/otlp_regressed_loop.json

# 4. Profile loop thrashing, prompt-cache collapse, and context bloat
trajgauge profile fixtures/otlp_regressed_loop.json --min-health 75

# 5. Export a single-file dark-mode interactive HTML flamegraph + diff viewer & JUnit XML
trajgauge report fixtures/otlp_regressed_loop.json \
  --baseline fixtures/otlp_baseline.json \
  --contract fixtures/contracts/coding_agent_contract.yaml \
  --out /tmp/trajgauge-report.html \
  --junit /tmp/trajgauge-junit.xml
```

---

## Real Captured CLI Output

### 1. Contract Evaluation (`trajgauge check`)

```text
$ trajgauge check fixtures/otlp_regressed_loop.json --contract fixtures/contracts/coding_agent_contract.yaml
Contract Check: coding-agent-ci-guard  [FAIL]
  Trace: 9df10a7712b34da6a3ce929d0e0e9911 | Passed: 5/13 | Errors: 8 | Warnings: 0

  STATUS  RULE                    EXPECTED                ACTUAL                  STEPS             MESSAGE
  ------  ----------------------  ----------------------  ----------------------  ----------------  -----------------------------------------------------------------
  PASS    read-before-edit        read_file < edit_file   read_file@2, edit_f...  -                 'read_file' (step 2) preceded all 'edit_file' call(s) [11].
  PASS    edit-before-test        edit_file < run_tests   edit_file@11, run_t...  -                 'edit_file' (step 11) preceded all 'run_tests' call(s) [17].
  PASS    require-tests           1..2                    1                       -                 Tool 'run_tests' called 1 time(s) (expected 1..2).
  FAIL    forbid-raw-shell        0                       1                       14                Forbidden tool 'run_shell' was invoked 1 time(s) at step(s) [14].
  FAIL    bounded-steps           <=16                    20                      16,17,18,19       Trajectory has 20 step(s) (limit 16).
  FAIL    bounded-tool-calls      <=5                     6                       17                Tool call count is 6 (limit 5).
  FAIL    bounded-tokens          <=25000                 88345                   10,13,16,19       Total tokens = 88,345 (limit 25,000).
  FAIL    bounded-cost            <=$0.1000               0.27084                 13,16,19          Estimated trajectory cost = $0.2708 (limit $0.1000).
  FAIL    zero-loop-thrashing     <=0                     1                       5,8               Detected 1 extra loop cycle(s) (limit 0).
  FAIL    warm-prompt-cache       >=0.55                  0.0466                  4,7,10,13,16,19   Prompt-cache hit ratio = 4.7% (minimum 55.0%).
  FAIL    bounded-context-growth  <=1500.0                3394.64                 1,4,7,10,13,1...  Context growth slope = 3,394.6 tokens/turn (limit 1,500.0).
  PASS    edit-file-schema        all 'edit_file' cal...  1/1 matched             -                 Tool 'edit_file' arguments satisfied constraints (1/1 call(s)).
  PASS    verify-final-summary    {'contains': 'tests...  Updated src/auth/jw...  -                 Final assistant output satisfied all matching criteria.
```

*(Exit code: `1` — whereas `fixtures/otlp_baseline.json` passes `13/13` with exit code `0`.)*

### 2. Noise-Aware Structural Diff (`trajgauge diff`)

```text
$ trajgauge diff fixtures/otlp_baseline.json fixtures/otlp_regressed_loop.json
Trajectory Diff: 4bf92f3577b34da6a3ce929d0e0e4736 -> 9df10a7712b34da6a3ce929d0e0e9911  [CRITICAL]
  Similarity: 50.0% | Tokens: 13,550 -> 88,345 (+74,795, +552.0%)
  Est. Cost: $0.0254 -> $0.2708 (+$0.2455, +967.5%) | Cache Delta: -63.6% | Duration Delta: +5,550.0 ms

First Divergence: [inserted] base_step=None -> cand_step=5 | Extra candidate action 'grep_search'

Regressions:
  SEV       KIND              CAND_STEPS       MESSAGE
  --------  ----------------  ---------------  --------------------------------------------------------------------------
  CRITICAL  loop_introduced   5,8              Introduced 1 extra tool-call loop cycle(s) (baseline=0, candidate=1) at...
  CRITICAL  extra_tool_calls  5,8,14           Candidate executed 3 extra tool/action step(s) at candidate steps [5, 8...
  CRITICAL  token_regression  -                Total tokens increased by +74,795 (+552.0%) from 13,550 to 88,345.
  CRITICAL  cost_regression   -                Estimated cost increased by +$0.2455 (+967.5%) from $0.0254 to $0.2708.
  CRITICAL  cache_drop        4,7,10,13,16,19  Prompt-cache hit ratio dropped by -63.6% (68.2% -> 4.7%).
  CRITICAL  new_error         14,15            Candidate introduced 2 new error step(s) at candidate steps [14, 15].

Structural Alignment:
  POS  STATUS    BASELINE      CANDIDATE       TOK_DELTA  NOTE
  ---  --------  ------------  --------------  ---------  ------------------------------------
  0    MATCH     #3 read_file  #2 read_file    +55        Identical normalized action
  1    INSERTED  -             #5 grep_search  +5,630     Extra candidate action 'grep_search'
  2    INSERTED  -             #8 grep_search  +9,140     Extra candidate action 'grep_search'
  3    MATCH     #6 edit_file  #11 edit_file   +9,280     Identical normalized action
  4    INSERTED  -             #14 run_shell   +16,080    Extra candidate action 'run_shell'
  5    MATCH     #9 run_tests  #17 run_tests   +15,980    Identical normalized action

Token & Cost Delta Attribution:
  TOOL / PHASE    CALLS  TOKENS         TOKEN_DELTA  COST_DELTA
  --------------  -----  -------------  -----------  ----------
  final_response  1->1   3,945->22,575  +18,630      +$0.0626
  run_shell       0->1   0->16,080      +16,080      +$0.0485
  run_tests       1->1   3,680->19,660  +15,980      +$0.0540
  grep_search     0->2   0->14,770      +14,770      +$0.0477
  edit_file       1->1   3,340->12,620  +9,280       +$0.0325
  read_file       1->1   2,585->2,640   +55          +$0.0002
```

Notice that `read_file` in baseline (`request_id: req_base_1001`) and candidate (`request_id: req_cand_9988`) still aligns as `MATCH` because volatile IDs, timestamps, UUIDs, and temp paths are normalized before alignment.

### 3. Cost, Loop & Context Efficiency Profiler (`trajgauge profile`)

```text
$ trajgauge profile fixtures/otlp_regressed_loop.json
Trajectory Profile: 9df10a7712b34da6a3ce929d0e0e9911  [Health: 42.0/100 (Grade F)]
  Model: claude-sonnet-4-20250514 | Steps: 20 | LLM Turns: 7 | Tool Calls: 6 | Errors: 2
  Tokens: 88,345 (in=86,950, out=1,395) | Est. Cost: $0.2708 | Duration: 8,700.0 ms
  Prompt Cache: 4.7% hit ratio | Missed cacheable: 60,500 tok (~$0.1634 wasted)
  Context Growth: +3,394.6 tok/turn (R²=1.00, peak=22,400, factor=9.14x, bloat=YES)
  Loops: 1 pattern(s) (1 extra cycle(s)) | Redundant retries: 1

Tool Breakdown:
  TOOL         CALLS  ERRORS  REDUNDANT  TOTAL_DUR  AVG_DUR
  -----------  -----  ------  ---------  ---------  -------
  grep_search  2      0       1          170ms      85ms
  edit_file    1      0       0          55ms       55ms
  read_file    1      0       0          55ms       55ms
  run_shell    1      1       0          190ms      190ms
  run_tests    1      0       0          800ms      800ms

Diagnostic Findings:
  SEV       CODE            STEPS            MESSAGE
  --------  --------------  ---------------  --------------------------------------------------------------------------
  WARNING   loop_thrashing  5,8              Detected identical repeat [grep_search] x2 (steps 5..8, ~7,385 wasted t...
  CRITICAL  cache_waste     4,7,10,13,16,19  Low prompt-cache hit ratio (4.7%); ~60,500 cacheable tokens missed (est...
  WARNING   context_bloat   1,4,7,10,13,16   Context bloat detected: +3,395 tokens/turn (R²=1.00, peak=22,400, 9.1x ...
  CRITICAL  tool_errors     14,15            2 error step(s) occurred at indices [14, 15].
```

---

## Declarative Contracts & Python SDK

### Declarative YAML / JSON Contracts

```yaml
name: coding-agent-ci-guard
rules:
  - id: read-before-edit
    type: must_call_before
    first: read_file
    second: edit_file
  - id: forbid-raw-shell
    type: forbid_tool
    tool: run_shell
  - id: zero-loop-thrashing
    type: max_loop_cycles
    limit: 0
  - id: warm-prompt-cache
    type: min_cache_hit_ratio
    threshold: 0.55
  - id: bounded-context-growth
    type: max_context_growth_slope
    limit: 1500
  - id: edit-file-schema
    type: tool_arg_matches
    tool: edit_file
    required_keys: [path, patch]
    regex:
      path: "^src/"
  - id: verify-final-summary
    type: final_output_matches
    contains: "tests pass"
```

### Fluent Python API & Deterministic Mock-Tool Simulator

```python
from trajgauge import (
    Contract,
    MockToolRuntime,
    ScriptedTurn,
    assert_no_regression,
    assert_trajectory_contract,
    run_scripted_simulation,
)

runtime = MockToolRuntime("ci-run-1", model="claude-sonnet-4")
(
    runtime.register("read_file", returns={"lines": 64})
    .register("edit_file", returns={"applied": True})
    .register("run_tests", returns={"passed": 24, "failed": 0})
)

trajectory = run_scripted_simulation(
    runtime,
    turns=[
        ScriptedTurn(tool_calls=[("read_file", {"path": "src/auth.py"})], input_tokens=2000, output_tokens=150),
        ScriptedTurn(tool_calls=[("edit_file", {"path": "src/auth.py", "patch": "leeway=30"})], input_tokens=2600, cached_input_tokens=1900, output_tokens=180),
        ScriptedTurn(content="All 24 tests pass.", tool_calls=[("run_tests", {"target": "tests/"})], input_tokens=3000, cached_input_tokens=2500, output_tokens=110),
    ],
)

contract = (
    Contract("ci-guard")
    .must_call_before("read_file", "edit_file")
    .forbid_tool("run_shell")
    .max_loop_cycles(0)
    .min_cache_hit_ratio(0.55)
)
assert_trajectory_contract(trajectory, contract)
```

See runnable examples in [`examples/ci_regression_test.py`](examples/ci_regression_test.py) and [`examples/custom_contract_workflow.py`](examples/custom_contract_workflow.py).

---

## GitHub Actions CI Integration

Drop `trajgauge` directly into your PR workflow to gate regressions, surface JUnit test failures natively in PR checks, and upload interactive flamegraphs as build artifacts:

```yaml
- name: Evaluate agent trajectory & check structural diff
  run: |
    pip install trajgauge
    trajgauge check artifacts/pr-trace.json \
      --contract contracts/coding_agent_contract.yaml \
      --junit reports/contract-junit.xml \
      --html reports/contract-flamegraph.html
    trajgauge diff baselines/main-trace.json artifacts/pr-trace.json \
      --fail-on warning \
      --junit reports/diff-junit.xml \
      --html reports/diff-flamegraph.html

- name: Upload interactive flamegraph & diff reports
  if: always()
  uses: actions/upload-artifact@v4
  with:
    name: trajgauge-reports
    path: reports/
```

---

## Testing & Verification

```bash
# Zero-dependency stdlib unit + CLI E2E test suite (34 tests)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Runnable CI regression & workflow examples
PYTHONPATH=src python3 examples/ci_regression_test.py -v
PYTHONPATH=src python3 examples/custom_contract_workflow.py
```

---

## License

MIT © 2026 [luoyeETH](https://github.com/luoyeETH). See [LICENSE](LICENSE).

---

### Verifiable Agent Stack

`trajgauge` is part of the **Verifiable Agent Stack** — five focused, local-first open-source tools covering every boundary of the autonomous agent lifecycle:

| Layer | Repository | Purpose |
| --- | --- | --- |
| **Value & Web3 Boundary** | [`txward`](https://github.com/luoyeETH/txward) | Deterministic x402 payment, EVM calldata & ERC-8004 policy firewall |
| **Tool Boundary** | [`mcp-ratchet`](https://github.com/luoyeETH/mcp-ratchet) | MCP CI contract lockfile, rug-pull scanner, context-tax auditor & cassette runner |
| **Inference & Streaming** | [`routevcr`](https://github.com/luoyeETH/routevcr) | Single-binary multi-model router, budget breaker & deterministic SSE VCR proxy |
| **State & Context** | [`episodag`](https://github.com/luoyeETH/episodag) | SQLite causal-episodic memory & deterministic token-budget context compiler + MCP server |
| **Eval & Observability** | [`trajgauge`](https://github.com/luoyeETH/trajgauge) | Deterministic trajectory assertion engine, structural divergence differ & CI profiler |
