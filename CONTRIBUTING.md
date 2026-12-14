# Contributing to `trajgauge`

Thank you for contributing to `trajgauge`. We welcome bug reports, new trace format adapters, contract rules, profiler diagnostics, and documentation improvements.

## Development Setup

`trajgauge` requires Python 3.11+ and keeps its core runtime dependency-free (standard library only). Optional extras add `PyYAML`, `jsonschema`, and `pytest`.

```bash
git clone https://github.com/luoyeETH/trajgauge.git
cd trajgauge

# Zero-dependency verification
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Editable install with optional extras
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Code Standards & Design Principles

- **Deterministic by default**: Never introduce network calls, LLM API dependencies, or wall-clock flakiness into core evaluation, diffing, or profiling logic.
- **Zero-dependency core**: All code under `src/trajgauge/` must import cleanly on Python 3.11+ with only the Python standard library. Optional integrations (`PyYAML`, `jsonschema`) must degrade gracefully.
- **Self-contained reports**: Interactive HTML reports must never reference external CDNs, stylesheets, or remote scripts, and all user-supplied trace strings must be safely escaped.
- **Conventional Commits**: Use concise commit subjects such as `feat(parsers): ...`, `fix(diff): ...`, `test: ...`, and `docs: ...`.

## Verification Checklist Before Opening a PR

1. Run the full test suite:
   ```bash
   PYTHONPATH=src python3 -m unittest discover -s tests -v
   ```
2. Run both runnable examples:
   ```bash
   PYTHONPATH=src python3 examples/ci_regression_test.py -v
   PYTHONPATH=src python3 examples/custom_contract_workflow.py
   ```
3. Smoke-test the CLI (`check`, `diff`, `profile`, `report`, `demo`) writing any output artifacts outside the repository (e.g. `/tmp`).
4. Confirm `git status` is clean of temporary files or bytecode caches.
