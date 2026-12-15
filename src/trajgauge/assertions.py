"""Declarative YAML/JSON and fluent Python trajectory contract assertion engine."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trajgauge.model import Step, Trajectory
from trajgauge.profiler import ProfileReport, profile_trajectory
from trajgauge.yaml_lite import load_structured_file, load_yaml_or_json


@dataclass
class RuleVerdict:
    """Structured pass/fail verdict for a single trajectory contract rule."""

    rule_id: str
    rule_type: str
    passed: bool
    severity: str = "error"  # "error" | "warning"
    message: str = ""
    offending_steps: list[int] = field(default_factory=list)
    expected: Any = None
    actual: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule_type": self.rule_type,
            "passed": self.passed,
            "severity": self.severity,
            "message": self.message,
            "offending_steps": self.offending_steps,
            "expected": self.expected,
            "actual": self.actual,
        }


@dataclass
class CheckReport:
    """Aggregated evaluation report for a Contract against a Trajectory."""

    contract_name: str
    trace_id: str
    passed: bool
    verdicts: list[RuleVerdict]
    description: str = ""

    @property
    def total_rules(self) -> int:
        return len(self.verdicts)

    @property
    def passed_count(self) -> int:
        return sum(1 for v in self.verdicts if v.passed)

    @property
    def failed_count(self) -> int:
        return sum(1 for v in self.verdicts if not v.passed)

    @property
    def error_count(self) -> int:
        return sum(1 for v in self.verdicts if not v.passed and v.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for v in self.verdicts if not v.passed and v.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_name": self.contract_name,
            "description": self.description,
            "trace_id": self.trace_id,
            "passed": self.passed,
            "total_rules": self.total_rules,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "verdicts": [v.to_dict() for v in self.verdicts],
        }


def _validate_schema_stdlib(instance: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Pure-stdlib JSON Schema subset validator (Draft-7/2020-12 core keywords)."""
    errors: list[str] = []
    expected_type = schema.get("type")
    if expected_type is not None:
        types = expected_type if isinstance(expected_type, list) else [expected_type]
        type_ok = False
        for t in types:
            if t == "object" and isinstance(instance, dict):
                type_ok = True
            elif t == "array" and isinstance(instance, list):
                type_ok = True
            elif t == "string" and isinstance(instance, str):
                type_ok = True
            elif t == "integer" and isinstance(instance, int) and not isinstance(instance, bool):
                type_ok = True
            elif t == "number" and isinstance(instance, (int, float)) and not isinstance(instance, bool):
                type_ok = True
            elif t == "boolean" and isinstance(instance, bool):
                type_ok = True
            elif t == "null" and instance is None:
                type_ok = True
        if not type_ok:
            errors.append(f"{path}: expected type {expected_type}, got {type(instance).__name__}")
            return errors

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            errors.append(f"{path}: length {len(instance)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > int(schema["maxLength"]):
            errors.append(f"{path}: length {len(instance)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and not re.search(str(schema["pattern"]), instance):
            errors.append(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < float(schema["minimum"]):
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > float(schema["maximum"]):
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")

    if isinstance(instance, dict):
        for req_key in schema.get("required", []) or []:
            if req_key not in instance:
                errors.append(f"{path}: missing required property '{req_key}'")
        props = schema.get("properties", {}) or {}
        for k, sub_schema in props.items():
            if k in instance and isinstance(sub_schema, dict):
                errors.extend(_validate_schema_stdlib(instance[k], sub_schema, f"{path}.{k}"))
        if schema.get("additionalProperties") is False:
            extra = sorted(set(instance.keys()) - set(props.keys()))
            if extra:
                errors.append(f"{path}: unexpected additional properties {extra}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            errors.append(f"{path}: length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            errors.append(f"{path}: length {len(instance)} > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(instance):
                errors.extend(_validate_schema_stdlib(item, item_schema, f"{path}[{idx}]"))

    return errors


def validate_json_schema(instance: Any, schema: dict[str, Any]) -> list[str]:
    """Validate `instance` against a JSON Schema dict (uses jsonschema if installed, else stdlib)."""
    try:
        import jsonschema  # type: ignore[import-untyped]

        validator = jsonschema.Draft202012Validator(schema)
        errs = sorted(validator.iter_errors(instance), key=lambda e: list(e.path))
        return [
            f"$.{'.'.join(str(p) for p in e.path) if e.path else ''}: {e.message}".replace("$.: ", "$: ")
            for e in errs
        ]
    except ImportError:
        return _validate_schema_stdlib(instance, schema)


@dataclass
class ContractRule:
    """Internal representation of one declarative or programmatic rule."""

    rule_type: str
    params: dict[str, Any] = field(default_factory=dict)
    rule_id: str | None = None
    severity: str = "error"


class Contract:
    """Fluent + declarative contract evaluator for canonical Trajectories."""

    def __init__(self, name: str = "trajectory-contract", description: str = "") -> None:
        self.name = name
        self.description = description
        self.rules: list[ContractRule] = []

    def _add(
        self,
        rule_type: str,
        params: dict[str, Any],
        *,
        rule_id: str | None = None,
        severity: str = "error",
    ) -> Contract:
        self.rules.append(
            ContractRule(
                rule_type=rule_type,
                params=params,
                rule_id=rule_id,
                severity=severity,
            )
        )
        return self

    # --- Fluent Python DSL methods ---

    def must_call(
        self,
        tool: str,
        *,
        min_count: int = 1,
        max_count: int | None = None,
        rule_id: str | None = None,
        severity: str = "error",
    ) -> Contract:
        return self._add(
            "must_call",
            {"tool": tool, "min_count": min_count, "max_count": max_count},
            rule_id=rule_id,
            severity=severity,
        )

    def forbid_tool(
        self,
        tool: str,
        *,
        rule_id: str | None = None,
        severity: str = "error",
    ) -> Contract:
        return self._add(
            "forbid_tool",
            {"tool": tool},
            rule_id=rule_id,
            severity=severity,
        )

    def must_call_before(
        self,
        first: str,
        second: str,
        *,
        require_both: bool = True,
        rule_id: str | None = None,
        severity: str = "error",
    ) -> Contract:
        return self._add(
            "must_call_before",
            {"first": first, "second": second, "require_both": require_both},
            rule_id=rule_id,
            severity=severity,
        )

    def max_steps(
        self,
        limit: int,
        *,
        rule_id: str | None = None,
        severity: str = "error",
    ) -> Contract:
        return self._add("max_steps", {"limit": limit}, rule_id=rule_id, severity=severity)

    def max_tool_calls(
        self,
        limit: int,
        *,
        tool: str | None = None,
        rule_id: str | None = None,
        severity: str = "error",
    ) -> Contract:
        return self._add(
            "max_tool_calls",
            {"limit": limit, "tool": tool},
            rule_id=rule_id,
            severity=severity,
        )

    def max_tokens(
        self,
        limit: int,
        *,
        kind: str = "total",
        rule_id: str | None = None,
        severity: str = "error",
    ) -> Contract:
        return self._add(
            "max_tokens",
            {"limit": limit, "kind": kind},
            rule_id=rule_id,
            severity=severity,
        )

    def max_cost_usd(
        self,
        limit: float,
        *,
        rule_id: str | None = None,
        severity: str = "error",
    ) -> Contract:
        return self._add(
            "max_cost_usd",
            {"limit": float(limit)},
            rule_id=rule_id,
            severity=severity,
        )

    def max_loop_cycles(
        self,
        limit: int = 0,
        *,
        rule_id: str | None = None,
        severity: str = "error",
    ) -> Contract:
        return self._add(
            "max_loop_cycles",
            {"limit": int(limit)},
            rule_id=rule_id,
            severity=severity,
        )

    def min_cache_hit_ratio(
        self,
        threshold: float,
        *,
        rule_id: str | None = None,
        severity: str = "error",
    ) -> Contract:
        return self._add(
            "min_cache_hit_ratio",
            {"threshold": float(threshold)},
            rule_id=rule_id,
            severity=severity,
        )

    def max_context_growth_slope(
        self,
        limit: float,
        *,
        rule_id: str | None = None,
        severity: str = "error",
    ) -> Contract:
        return self._add(
            "max_context_growth_slope",
            {"limit": float(limit)},
            rule_id=rule_id,
            severity=severity,
        )

    def tool_arg_matches(
        self,
        tool: str,
        *,
        required_keys: list[str] | None = None,
        forbidden_keys: list[str] | None = None,
        regex: str | dict[str, str] | None = None,
        schema: dict[str, Any] | None = None,
        occurrence: str = "all",  # "all" | "any"
        require_called: bool = False,
        rule_id: str | None = None,
        severity: str = "error",
    ) -> Contract:
        return self._add(
            "tool_arg_matches",
            {
                "tool": tool,
                "required_keys": required_keys or [],
                "forbidden_keys": forbidden_keys or [],
                "regex": regex,
                "schema": schema,
                "occurrence": occurrence,
                "require_called": require_called,
            },
            rule_id=rule_id,
            severity=severity,
        )

    def final_output_matches(
        self,
        *,
        regex: str | None = None,
        contains: str | list[str] | None = None,
        not_contains: str | list[str] | None = None,
        case_sensitive: bool = True,
        rule_id: str | None = None,
        severity: str = "error",
    ) -> Contract:
        return self._add(
            "final_output_matches",
            {
                "regex": regex,
                "contains": contains,
                "not_contains": not_contains,
                "case_sensitive": case_sensitive,
            },
            rule_id=rule_id,
            severity=severity,
        )

    def max_error_steps(
        self,
        limit: int = 0,
        *,
        rule_id: str | None = None,
        severity: str = "error",
    ) -> Contract:
        return self._add(
            "max_error_steps",
            {"limit": int(limit)},
            rule_id=rule_id,
            severity=severity,
        )

    # --- Evaluation engine ---

    def evaluate(
        self,
        trajectory: Trajectory,
        *,
        profile: ProfileReport | None = None,
    ) -> CheckReport:
        """Evaluate every contract rule against a canonical Trajectory."""
        prof = profile or profile_trajectory(trajectory)
        verdicts: list[RuleVerdict] = []
        for idx, rule in enumerate(self.rules):
            rid = rule.rule_id or f"rule-{idx + 1}:{rule.rule_type}"
            verdict = self._eval_rule(rule, rid, trajectory, prof)
            verdicts.append(verdict)

        passed = all(v.passed or v.severity != "error" for v in verdicts)
        return CheckReport(
            contract_name=self.name,
            description=self.description,
            trace_id=trajectory.trace_id,
            passed=passed,
            verdicts=verdicts,
        )

    def _eval_rule(
        self,
        rule: ContractRule,
        rule_id: str,
        trajectory: Trajectory,
        prof: ProfileReport,
    ) -> RuleVerdict:
        rtype = rule.rule_type
        p = rule.params
        sev = rule.severity

        if rtype == "must_call":
            tool = str(p["tool"])
            min_c = int(p.get("min_count", 1))
            max_c = p.get("max_count")
            matches = [s for s in trajectory.tool_calls if s.name == tool]
            count = len(matches)
            ok = count >= min_c and (max_c is None or count <= int(max_c))
            offending: list[int] = []
            if max_c is not None and count > int(max_c):
                offending = [s.index for s in matches[int(max_c) :]]
            exp_desc = f">={min_c}" if max_c is None else f"{min_c}..{max_c}"
            msg = (
                f"Tool '{tool}' called {count} time(s) (expected {exp_desc})."
                if ok
                else f"Tool '{tool}' called {count} time(s), violating expected range {exp_desc}."
            )
            return RuleVerdict(
                rule_id=rule_id,
                rule_type=rtype,
                passed=ok,
                severity=sev,
                message=msg,
                offending_steps=offending,
                expected=exp_desc,
                actual=count,
            )

        if rtype == "forbid_tool":
            tool = str(p["tool"])
            offending_steps = [s.index for s in trajectory.tool_calls if s.name == tool]
            ok = len(offending_steps) == 0
            msg = (
                f"Forbidden tool '{tool}' was never invoked."
                if ok
                else f"Forbidden tool '{tool}' was invoked {len(offending_steps)} time(s) at step(s) {offending_steps}."
            )
            return RuleVerdict(
                rule_id=rule_id,
                rule_type=rtype,
                passed=ok,
                severity=sev,
                message=msg,
                offending_steps=offending_steps,
                expected=0,
                actual=len(offending_steps),
            )

        if rtype == "must_call_before":
            first = str(p["first"])
            second = str(p["second"])
            require_both = bool(p.get("require_both", True))
            first_steps = [s.index for s in trajectory.tool_calls if s.name == first]
            second_steps = [s.index for s in trajectory.tool_calls if s.name == second]

            if not first_steps and not second_steps:
                ok = not require_both
                msg = (
                    f"Neither '{first}' nor '{second}' called (require_both={require_both})."
                )
                return RuleVerdict(
                    rule_id=rule_id,
                    rule_type=rtype,
                    passed=ok,
                    severity=sev,
                    message=msg,
                    expected=f"{first} before {second}",
                    actual="neither called",
                )
            if not first_steps:
                return RuleVerdict(
                    rule_id=rule_id,
                    rule_type=rtype,
                    passed=False,
                    severity=sev,
                    message=f"'{second}' called at step(s) {second_steps} without prior '{first}'.",
                    offending_steps=second_steps,
                    expected=f"{first} before {second}",
                    actual=f"{first} missing; {second}@{second_steps}",
                )
            if not second_steps:
                ok = not require_both
                return RuleVerdict(
                    rule_id=rule_id,
                    rule_type=rtype,
                    passed=ok,
                    severity=sev,
                    message=(
                        f"'{first}' called at step(s) {first_steps}; '{second}' was never called."
                    ),
                    expected=f"{first} before {second}",
                    actual=f"{first}@{first_steps}; {second} missing",
                )

            first_idx = first_steps[0]
            premature = [idx for idx in second_steps if idx < first_idx]
            ok = len(premature) == 0
            msg = (
                f"'{first}' (step {first_idx}) preceded all '{second}' call(s) {second_steps}."
                if ok
                else f"'{second}' called at step(s) {premature} before first '{first}' at step {first_idx}."
            )
            return RuleVerdict(
                rule_id=rule_id,
                rule_type=rtype,
                passed=ok,
                severity=sev,
                message=msg,
                offending_steps=premature,
                expected=f"{first} < {second}",
                actual=f"{first}@{first_idx}, {second}@{second_steps[0]}",
            )

        if rtype == "max_steps":
            limit = int(p["limit"])
            actual = len(trajectory.steps)
            ok = actual <= limit
            offending = [s.index for s in trajectory.steps[limit:]] if not ok else []
            return RuleVerdict(
                rule_id=rule_id,
                rule_type=rtype,
                passed=ok,
                severity=sev,
                message=f"Trajectory has {actual} step(s) (limit {limit}).",
                offending_steps=offending,
                expected=f"<={limit}",
                actual=actual,
            )

        if rtype == "max_tool_calls":
            limit = int(p["limit"])
            tool_filter = p.get("tool")
            calls = (
                [s for s in trajectory.tool_calls if s.name == tool_filter]
                if tool_filter
                else trajectory.tool_calls
            )
            actual = len(calls)
            ok = actual <= limit
            offending = [s.index for s in calls[limit:]] if not ok else []
            scope = f" for tool '{tool_filter}'" if tool_filter else ""
            return RuleVerdict(
                rule_id=rule_id,
                rule_type=rtype,
                passed=ok,
                severity=sev,
                message=f"Tool call count{scope} is {actual} (limit {limit}).",
                offending_steps=offending,
                expected=f"<={limit}",
                actual=actual,
            )

        if rtype == "max_tokens":
            limit = int(p["limit"])
            kind = str(p.get("kind", "total")).lower()

            def step_tok(s: Step) -> int:
                if kind == "input":
                    return s.usage.input_tokens
                if kind == "output":
                    return s.usage.output_tokens
                if kind == "cached":
                    return s.usage.cached_input_tokens
                if kind == "reasoning":
                    return s.usage.reasoning_tokens
                return s.usage.total_tokens

            running = 0
            offending = []
            for s in trajectory.steps:
                t_val = step_tok(s)
                if t_val > 0:
                    running += t_val
                    if running > limit:
                        offending.append(s.index)
            ok = running <= limit
            label = "Total" if kind == "total" else f"Total {kind}"
            return RuleVerdict(
                rule_id=rule_id,
                rule_type=rtype,
                passed=ok,
                severity=sev,
                message=f"{label} tokens = {running:,} (limit {limit:,}).",
                offending_steps=offending,
                expected=f"<={limit}",
                actual=running,
            )

        if rtype == "max_cost_usd":
            limit = float(p["limit"])
            running_usd = 0.0
            offending = []
            for s in trajectory.steps:
                if s.usage.estimated_usd > 0:
                    running_usd += s.usage.estimated_usd
                    if running_usd > limit + 1e-12:
                        offending.append(s.index)
            actual = round(running_usd, 6)
            ok = actual <= limit + 1e-12
            return RuleVerdict(
                rule_id=rule_id,
                rule_type=rtype,
                passed=ok,
                severity=sev,
                message=f"Estimated trajectory cost = ${actual:.4f} (limit ${limit:.4f}).",
                offending_steps=offending,
                expected=f"<=${limit:.4f}",
                actual=actual,
            )

        if rtype == "max_loop_cycles":
            limit = int(p["limit"])
            actual = prof.max_loop_cycles
            ok = actual <= limit
            offending = sorted({idx for lp in prof.loops for idx in lp.step_indices}) if not ok else []
            return RuleVerdict(
                rule_id=rule_id,
                rule_type=rtype,
                passed=ok,
                severity=sev,
                message=f"Detected {actual} extra loop cycle(s) (limit {limit}).",
                offending_steps=offending,
                expected=f"<={limit}",
                actual=actual,
            )

        if rtype == "min_cache_hit_ratio":
            threshold = float(p["threshold"])
            actual = round(prof.cache.cache_hit_ratio, 4)
            ok = actual >= threshold - 1e-9
            offending = []
            if not ok:
                offending = list(prof.cache.cache_drop_turns) or [
                    s.index
                    for s in trajectory.llm_turns
                    if s.usage.input_tokens > 0 and s.usage.cache_hit_ratio < threshold
                ]
            return RuleVerdict(
                rule_id=rule_id,
                rule_type=rtype,
                passed=ok,
                severity=sev,
                message=f"Prompt-cache hit ratio = {actual:.1%} (minimum {threshold:.1%}).",
                offending_steps=offending,
                expected=f">={threshold:.2f}",
                actual=actual,
            )

        if rtype == "max_context_growth_slope":
            limit = float(p["limit"])
            actual = round(prof.context_growth.slope_tokens_per_turn, 2)
            ok = actual <= limit + 1e-9
            offending = list(prof.context_growth.turn_step_indices) if not ok else []
            return RuleVerdict(
                rule_id=rule_id,
                rule_type=rtype,
                passed=ok,
                severity=sev,
                message=f"Context growth slope = {actual:,.1f} tokens/turn (limit {limit:,.1f}).",
                offending_steps=offending,
                expected=f"<={limit}",
                actual=actual,
            )

        if rtype == "tool_arg_matches":
            tool = str(p["tool"])
            req_keys = list(p.get("required_keys") or [])
            forb_keys = list(p.get("forbidden_keys") or [])
            regex_spec = p.get("regex")
            schema_spec = p.get("schema")
            occurrence = str(p.get("occurrence", "all")).lower()
            require_called = bool(p.get("require_called", False))

            calls = [s for s in trajectory.tool_calls if s.name == tool]
            if not calls:
                ok = not require_called
                return RuleVerdict(
                    rule_id=rule_id,
                    rule_type=rtype,
                    passed=ok,
                    severity=sev,
                    message=(
                        f"Tool '{tool}' was not called (require_called={require_called})."
                    ),
                    expected=f"{tool} args match",
                    actual="not called",
                )

            failing_details: list[str] = []
            offending = []
            passed_steps: list[int] = []
            for call in calls:
                step_errors: list[str] = []
                args = call.arguments or {}
                for k in req_keys:
                    if k not in args or args[k] is None or args[k] == "":
                        step_errors.append(f"missing required key '{k}'")
                for k in forb_keys:
                    if k in args:
                        step_errors.append(f"forbidden key '{k}' present")
                if isinstance(regex_spec, str):
                    serialized = json.dumps(args, sort_keys=True, ensure_ascii=False)
                    if not re.search(regex_spec, serialized):
                        step_errors.append(f"args did not match regex /{regex_spec}/")
                elif isinstance(regex_spec, dict):
                    for k, pattern in regex_spec.items():
                        val = args.get(k)
                        if val is None or not re.search(str(pattern), str(val)):
                            step_errors.append(f"key '{k}' ({val!r}) did not match /{pattern}/")
                if isinstance(schema_spec, dict):
                    step_errors.extend(validate_json_schema(args, schema_spec))

                if step_errors:
                    offending.append(call.index)
                    failing_details.append(f"step {call.index}: {'; '.join(step_errors)}")
                else:
                    passed_steps.append(call.index)

            if occurrence == "any":
                ok = len(passed_steps) > 0
                final_offending = [] if ok else offending
            else:
                ok = len(offending) == 0
                final_offending = offending

            msg = (
                f"Tool '{tool}' arguments satisfied constraints ({len(passed_steps)}/{len(calls)} call(s))."
                if ok
                else f"Tool '{tool}' argument constraint failed: {' | '.join(failing_details)}"
            )
            return RuleVerdict(
                rule_id=rule_id,
                rule_type=rtype,
                passed=ok,
                severity=sev,
                message=msg,
                offending_steps=final_offending,
                expected=f"{occurrence} '{tool}' calls match",
                actual=f"{len(passed_steps)}/{len(calls)} matched",
            )

        if rtype == "final_output_matches":
            output = trajectory.final_output
            regex_pat = p.get("regex")
            contains = p.get("contains")
            not_contains = p.get("not_contains")
            case_sensitive = bool(p.get("case_sensitive", True))
            flags = 0 if case_sensitive else re.IGNORECASE

            reasons: list[str] = []
            if regex_pat is not None and not re.search(str(regex_pat), output, flags):
                reasons.append(f"regex /{regex_pat}/ did not match")

            haystack = output if case_sensitive else output.lower()
            if contains is not None:
                needles = [contains] if isinstance(contains, str) else list(contains)
                for needle in needles:
                    cmp_needle = str(needle) if case_sensitive else str(needle).lower()
                    if cmp_needle not in haystack:
                        reasons.append(f"missing substring {needle!r}")

            if not_contains is not None:
                banned = [not_contains] if isinstance(not_contains, str) else list(not_contains)
                for item in banned:
                    cmp_item = str(item) if case_sensitive else str(item).lower()
                    if cmp_item in haystack:
                        reasons.append(f"contains forbidden substring {item!r}")

            ok = len(reasons) == 0
            last_llm = trajectory.llm_turns[-1].index if trajectory.llm_turns else (len(trajectory.steps) - 1 if trajectory.steps else 0)
            offending = [] if ok else [last_llm]
            msg = (
                "Final assistant output satisfied all matching criteria."
                if ok
                else f"Final assistant output check failed: {'; '.join(reasons)}."
            )
            return RuleVerdict(
                rule_id=rule_id,
                rule_type=rtype,
                passed=ok,
                severity=sev,
                message=msg,
                offending_steps=offending,
                expected={k: v for k, v in p.items() if v is not None},
                actual=output[:120] + ("..." if len(output) > 120 else ""),
            )

        if rtype == "max_error_steps":
            limit = int(p["limit"])
            errs = trajectory.error_steps
            actual = len(errs)
            ok = actual <= limit
            offending = [s.index for s in errs[limit:]] if not ok else []
            return RuleVerdict(
                rule_id=rule_id,
                rule_type=rtype,
                passed=ok,
                severity=sev,
                message=f"Trajectory has {actual} error step(s) (limit {limit}).",
                offending_steps=offending,
                expected=f"<={limit}",
                actual=actual,
            )

        raise ValueError(f"Unknown contract rule type: {rtype!r}")

    # --- Declarative serialization & loading ---

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Contract:
        """Build a Contract from a declarative YAML/JSON dictionary."""
        if not isinstance(data, dict):
            raise ValueError("Contract document must be a YAML/JSON mapping")

        contract = cls(
            name=str(data.get("name", "trajectory-contract")),
            description=str(data.get("description", "")),
        )

        # Support concise top-level shorthand keys as well as explicit `rules:` list
        if "must_call" in data and isinstance(data["must_call"], list):
            for entry in data["must_call"]:
                if isinstance(entry, str):
                    contract.must_call(entry)
                elif isinstance(entry, dict):
                    contract.must_call(
                        str(entry["tool"]),
                        min_count=int(entry.get("min_count", 1)),
                        max_count=entry.get("max_count"),
                        rule_id=entry.get("id"),
                        severity=str(entry.get("severity", "error")),
                    )

        for key in ("forbid_tools", "forbid_tool"):
            if key in data:
                items = data[key] if isinstance(data[key], list) else [data[key]]
                for tool_name in items:
                    contract.forbid_tool(str(tool_name))

        if "must_call_before" in data and isinstance(data["must_call_before"], list):
            for entry in data["must_call_before"]:
                if isinstance(entry, dict):
                    contract.must_call_before(
                        str(entry.get("first") or entry.get("before")),
                        str(entry.get("second") or entry.get("after")),
                        require_both=bool(entry.get("require_both", True)),
                        rule_id=entry.get("id"),
                        severity=str(entry.get("severity", "error")),
                    )

        shorthand_numeric: list[tuple[str, Any]] = [
            ("max_steps", lambda v: contract.max_steps(int(v))),
            ("max_tool_calls", lambda v: contract.max_tool_calls(int(v))),
            ("max_tokens", lambda v: contract.max_tokens(int(v))),
            ("max_cost_usd", lambda v: contract.max_cost_usd(float(v))),
            ("max_loop_cycles", lambda v: contract.max_loop_cycles(int(v))),
            ("min_cache_hit_ratio", lambda v: contract.min_cache_hit_ratio(float(v))),
            ("max_context_growth_slope", lambda v: contract.max_context_growth_slope(float(v))),
            ("max_error_steps", lambda v: contract.max_error_steps(int(v))),
        ]
        for key, fn in shorthand_numeric:
            if key in data and data[key] is not None:
                fn(data[key])

        for rule_def in data.get("rules", []) or []:
            if not isinstance(rule_def, dict):
                raise ValueError(f"Each rule entry must be a mapping, got {type(rule_def).__name__}")
            rtype = str(rule_def.get("type") or rule_def.get("rule") or "").strip()
            if not rtype:
                raise ValueError(f"Rule entry missing 'type': {rule_def!r}")
            rid = rule_def.get("id")
            sev = str(rule_def.get("severity", "error"))
            params = {
                k: v for k, v in rule_def.items() if k not in ("type", "rule", "id", "severity")
            }
            # Normalize convenient aliases
            if rtype == "must_call_before":
                if "before" in params and "first" not in params:
                    params["first"] = params.pop("before")
                if "after" in params and "second" not in params:
                    params["second"] = params.pop("after")
            if rtype in ("max_steps", "max_tool_calls", "max_tokens", "max_cost_usd", "max_loop_cycles", "max_context_growth_slope", "max_error_steps"):
                if "value" in params and "limit" not in params:
                    params["limit"] = params.pop("value")
                if "max" in params and "limit" not in params:
                    params["limit"] = params.pop("max")
            if rtype == "min_cache_hit_ratio":
                if "min" in params and "threshold" not in params:
                    params["threshold"] = params.pop("min")
                if "value" in params and "threshold" not in params:
                    params["threshold"] = params.pop("value")

            contract._add(rtype, params, rule_id=str(rid) if rid else None, severity=sev)

        return contract

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "rules": [
                {
                    "type": r.rule_type,
                    **({"id": r.rule_id} if r.rule_id else {}),
                    **({"severity": r.severity} if r.severity != "error" else {}),
                    **r.params,
                }
                for r in self.rules
            ],
        }


def load_contract(path: str | Path, *, force_yaml_fallback: bool = False) -> Contract:
    """Load a declarative YAML or JSON trajectory contract from disk."""
    raw = load_structured_file(path, force_fallback=force_yaml_fallback)
    return Contract.from_dict(raw)


def parse_contract_text(text: str, *, force_yaml_fallback: bool = False) -> Contract:
    """Parse a declarative YAML or JSON trajectory contract from text."""
    raw = load_yaml_or_json(text, force_fallback=force_yaml_fallback)
    return Contract.from_dict(raw)
