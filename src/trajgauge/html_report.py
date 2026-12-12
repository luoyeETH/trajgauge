"""Single-file, zero-CDN, dark-mode interactive HTML flamegraph & trajectory diff viewer."""

from __future__ import annotations

import html
import json
from typing import Any

from trajgauge.assertions import CheckReport
from trajgauge.diff import DiffReport
from trajgauge.model import Step, StepKind, Trajectory
from trajgauge.profiler import ProfileReport, profile_trajectory


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML <script> tag."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return raw.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _fmt_usd_delta(amount: float) -> str:
    sign = "+" if amount >= 0 else "-"
    return f"{sign}${abs(amount):.4f}"


def _compute_causal_depths(trajectory: Trajectory) -> dict[str, int]:
    """Assign flamegraph depth (row) to each step based on causal parent links."""
    id_to_step = {s.step_id: s for s in trajectory.steps}
    depths: dict[str, int] = {}

    def depth_of(step_id: str, visited: set[str]) -> int:
        if step_id in depths:
            return depths[step_id]
        step = id_to_step.get(step_id)
        if step is None or not step.parent_id or step.parent_id not in id_to_step:
            depths[step_id] = 0
            return 0
        if step.parent_id in visited:
            depths[step_id] = 0
            return 0
        visited.add(step_id)
        parent = id_to_step[step.parent_id]
        # Keep sequential LLM turns on depth 0; nest tool calls & results under their parent turn
        if step.kind == StepKind.LLM_TURN and parent.kind == StepKind.LLM_TURN:
            d = 0
        elif step.kind == StepKind.TOOL_CALL:
            d = 1
        elif step.kind == StepKind.TOOL_RESULT:
            d = 2
        elif step.kind == StepKind.REASONING:
            d = 1
        else:
            d = min(depth_of(step.parent_id, visited) + 1, 4)
        depths[step_id] = d
        return d

    for s in trajectory.steps:
        depth_of(s.step_id, set())
    return depths


def _build_flamegraph_svg(
    trajectory: Trajectory,
    loop_steps: set[int],
    offending_steps: set[int],
    divergence_step: int | None,
) -> str:
    """Render an interactive inline SVG flamegraph / causal span timeline."""
    steps = trajectory.steps
    if not steps:
        return '<div class="empty">No steps recorded in trajectory.</div>'

    depths = _compute_causal_depths(trajectory)
    max_depth = max(depths.values()) if depths else 0

    # Determine timeline span bounds (fall back to synthetic equal-width spans if timestamps are flat)
    starts = [s.timestamp_ms for s in steps]
    ends = [s.timestamp_ms + max(s.duration_ms, 15.0) for s in steps]
    min_ts = min(starts)
    max_ts = max(ends)
    use_synthetic = (max_ts - min_ts) <= 1.0

    row_h = 28
    row_gap = 8
    pad_top = 26
    pad_x = 14
    svg_w = 1040
    inner_w = svg_w - 2 * pad_x
    svg_h = pad_top + (max_depth + 1) * (row_h + row_gap) + 18

    kind_colors = {
        StepKind.LLM_TURN: ("#4f46e5", "#818cf8"),
        StepKind.TOOL_CALL: ("#0891b2", "#22d3ee"),
        StepKind.TOOL_RESULT: ("#059669", "#34d399"),
        StepKind.REASONING: ("#b45309", "#fbbf24"),
        StepKind.ERROR: ("#be123c", "#fb7185"),
        StepKind.USER: ("#334155", "#94a3b8"),
        StepKind.SYSTEM: ("#1e293b", "#64748b"),
    }

    parts: list[str] = [
        f'<svg id="flamegraph-svg" viewBox="0 0 {svg_w} {svg_h}" width="100%" '
        f'role="img" aria-label="Agent trajectory span flamegraph">',
        '<defs><pattern id="diag-warn" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">'
        '<line x1="0" y1="0" x2="0" y2="6" stroke="rgba(251,191,36,0.45)" stroke-width="2" />'
        "</pattern></defs>",
    ]

    # Axis ticks
    total_ms = max(max_ts - min_ts, 1.0)
    for tick in range(5):
        frac = tick / 4.0
        tx = pad_x + frac * inner_w
        label = f"Step {int(round(frac * max(len(steps) - 1, 1)))}" if use_synthetic else f"{(frac * total_ms):.0f}ms"
        parts.append(
            f'<line x1="{tx:.1f}" y1="18" x2="{tx:.1f}" y2="{svg_h - 6}" stroke="#1e293b" stroke-dasharray="3,3" />'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="13" fill="#64748b" font-size="10" '
            f'text-anchor="{"start" if tick == 0 else ("end" if tick == 4 else "middle")}">{html.escape(label)}</text>'
        )

    for idx, step in enumerate(steps):
        depth = depths.get(step.step_id, 0)
        y = pad_top + depth * (row_h + row_gap)
        if use_synthetic:
            x = pad_x + (idx / len(steps)) * inner_w
            w = max((1.0 / len(steps)) * inner_w - 3.0, 14.0)
        else:
            x = pad_x + ((step.timestamp_ms - min_ts) / total_ms) * inner_w
            raw_w = (max(step.duration_ms, total_ms * 0.018) / total_ms) * inner_w
            w = max(min(raw_w, pad_x + inner_w - x), 16.0)

        fill, stroke = kind_colors.get(step.kind, ("#334155", "#94a3b8"))
        if step.is_error:
            fill, stroke = "#be123c", "#fb7185"

        is_div = divergence_step is not None and idx == divergence_step
        is_loop = idx in loop_steps
        is_off = idx in offending_steps

        border = "#f43f5e" if is_div else ("#f59e0b" if (is_loop or is_off) else stroke)
        border_w = "2.4" if (is_div or is_loop or is_off) else "1"

        label = f"#{idx} {step.name or step.kind.value}"
        max_chars = max(int(w // 6.5), 3)
        short_label = label if len(label) <= max_chars else label[: max_chars - 1] + "…"
        tooltip = (
            f"Step #{idx} [{step.kind.value}] {step.name} | "
            f"{step.duration_ms:.0f}ms | {step.usage.total_tokens:,} tok"
        )
        if is_div:
            tooltip += " | FIRST DIVERGENCE"
        if is_loop:
            tooltip += " | LOOP CYCLE"

        parts.append(
            f'<g class="fg-bar" data-step="{idx}" tabindex="0" role="button" '
            f'aria-label="{html.escape(tooltip)}">'
            f'<title>{html.escape(tooltip)}</title>'
            f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{row_h}" rx="5" '
            f'fill="{fill}" fill-opacity="0.88" stroke="{border}" stroke-width="{border_w}" />'
        )
        if is_loop:
            parts.append(
                f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{row_h}" rx="5" fill="url(#diag-warn)" />'
            )
        if w >= 28:
            parts.append(
                f'<text x="{x + 6:.1f}" y="{y + 18}" fill="#f8fafc" font-size="11" '
                f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{html.escape(short_label)}</text>'
            )
        parts.append("</g>")

    parts.append("</svg>")
    return "\n".join(parts)


def _build_context_and_cache_svg(trajectory: Trajectory, profile: ProfileReport) -> str:
    """Render an inline SVG dual chart: context growth curve + cached vs uncached bars."""
    turns = [s for s in trajectory.llm_turns if s.usage.input_tokens > 0]
    if not turns:
        return '<div class="empty">No LLM turn token usage recorded for chart.</div>'

    svg_w = 500
    svg_h = 190
    pad_l, pad_r, pad_t, pad_b = 52, 18, 18, 30
    plot_w = svg_w - pad_l - pad_r
    plot_h = svg_h - pad_t - pad_b
    max_y = max(max(s.usage.input_tokens for s in turns), 100)

    n = len(turns)
    slot_w = plot_w / max(n, 1)
    bar_w = max(min(slot_w * 0.52, 42.0), 10.0)

    parts: list[str] = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="100%" role="img" aria-label="Token context growth and prompt cache chart">',
    ]

    # Horizontal gridlines
    for frac in (0.0, 0.5, 1.0):
        gy = pad_t + plot_h * (1.0 - frac)
        val = int(round(max_y * frac))
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{svg_w - pad_r}" y2="{gy:.1f}" stroke="#1e293b" />')
        parts.append(
            f'<text x="{pad_l - 6}" y="{gy + 4:.1f}" fill="#64748b" font-size="10" text-anchor="end">{val:,}</text>'
        )

    line_pts: list[str] = []
    for idx, turn in enumerate(turns):
        cx = pad_l + (idx + 0.5) * slot_w
        in_tok = turn.usage.input_tokens
        cached_tok = turn.usage.cached_input_tokens
        uncached_tok = turn.usage.uncached_input_tokens

        total_h = (in_tok / max_y) * plot_h
        cached_h = (cached_tok / max_y) * plot_h
        uncached_h = max(total_h - cached_h, 0.0)

        y_top = pad_t + plot_h - total_h
        y_cached = pad_t + plot_h - cached_h
        bx = cx - bar_w / 2.0

        line_pts.append(f"{cx:.1f},{y_top:.1f}")

        # Uncached segment (top) + Cached segment (bottom)
        parts.append(
            f'<g class="chart-turn" data-step="{turn.index}">'
            f'<title>Turn {idx + 1} (step #{turn.index}): {in_tok:,} input '
            f'({cached_tok:,} cached [{turn.usage.cache_hit_ratio:.0%}], {uncached_tok:,} uncached)</title>'
            f'<rect x="{bx:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" height="{uncached_h:.1f}" '
            f'rx="2" fill="#f59e0b" fill-opacity="0.72" />'
            f'<rect x="{bx:.1f}" y="{y_cached:.1f}" width="{bar_w:.1f}" height="{cached_h:.1f}" '
            f'rx="2" fill="#10b981" fill-opacity="0.82" />'
            f'<text x="{cx:.1f}" y="{svg_h - 10}" fill="#94a3b8" font-size="10" text-anchor="middle">T{idx + 1}</text>'
            "</g>"
        )

    if len(line_pts) >= 2:
        parts.append(
            f'<polyline fill="none" stroke="#818cf8" stroke-width="2" points="{" ".join(line_pts)}" />'
        )
    for pt in line_pts:
        px, py = pt.split(",")
        parts.append(f'<circle cx="{px}" cy="{py}" r="3.2" fill="#c7d2fe" stroke="#4f46e5" stroke-width="1.2" />')

    parts.append("</svg>")
    return "\n".join(parts)


def render_html_report(
    trajectory: Trajectory,
    *,
    profile: ProfileReport | None = None,
    check: CheckReport | None = None,
    diff: DiffReport | None = None,
    baseline: Trajectory | None = None,
    title: str | None = None,
) -> str:
    """Render a complete, zero-CDN, dark-mode interactive HTML flamegraph & diff report."""
    prof = profile or profile_trajectory(trajectory)
    page_title = title or f"trajgauge report — {trajectory.trace_id}"

    loop_steps = {idx for lp in prof.loops for idx in lp.step_indices}
    offending_steps: set[int] = set()
    step_violations: dict[int, list[str]] = {}
    if check is not None:
        for v in check.verdicts:
            if not v.passed:
                for si in v.offending_steps:
                    offending_steps.add(si)
                    step_violations.setdefault(si, []).append(f"[{v.severity.upper()}] {v.rule_id}: {v.message}")

    div_step = diff.first_divergence.candidate_step_index if (diff and diff.first_divergence) else None

    flamegraph_svg = _build_flamegraph_svg(trajectory, loop_steps, offending_steps, div_step)
    chart_svg = _build_context_and_cache_svg(trajectory, prof)

    # Embed step payload for client-side click inspector
    steps_payload: list[dict[str, Any]] = []
    for s in trajectory.steps:
        flags: list[str] = []
        if s.index == div_step:
            flags.append("FIRST_DIVERGENCE")
        if s.index in loop_steps:
            flags.append("LOOP_CYCLE")
        if s.is_error:
            flags.append("ERROR")
        if s.index in step_violations:
            flags.append("CONTRACT_VIOLATION")
        steps_payload.append(
            {
                "index": s.index,
                "step_id": s.step_id,
                "kind": s.kind.value,
                "name": s.name,
                "model": s.model,
                "duration_ms": round(s.duration_ms, 2),
                "parent_id": s.parent_id,
                "call_id": s.call_id,
                "arguments": s.arguments,
                "result": s.result,
                "content": s.content,
                "error": s.error,
                "is_error": s.is_error,
                "usage": s.usage.to_dict(),
                "flags": flags,
                "violations": step_violations.get(s.index, []),
            }
        )

    # Top-level verdict pill
    if check is not None:
        badge_cls = "badge-pass" if check.passed else "badge-fail"
        badge_txt = f"CONTRACT {'PASS' if check.passed else 'FAIL'} ({check.passed_count}/{check.total_rules})"
    elif diff is not None:
        badge_cls = "badge-pass" if not diff.has_regressions else ("badge-fail" if diff.severity == "critical" else "badge-warn")
        badge_txt = f"DIFF {diff.severity.upper()} ({diff.similarity_score:.0%} match)"
    else:
        badge_cls = "badge-pass" if prof.health_score >= 80 else ("badge-warn" if prof.health_score >= 60 else "badge-fail")
        badge_txt = f"HEALTH {prof.health_score:.0f}/100 (GRADE {prof.grade})"

    # Contract section HTML
    contract_html = ""
    if check is not None:
        rows_html: list[str] = []
        for v in check.verdicts:
            st_cls = "pill-pass" if v.passed else ("pill-warn" if v.severity == "warning" else "pill-fail")
            st_txt = "PASS" if v.passed else ("WARN" if v.severity == "warning" else "FAIL")
            step_btns = " ".join(
                f'<button class="step-chip" data-jump="{si}">#{si}</button>'
                for si in v.offending_steps[:8]
            ) or '<span class="muted">—</span>'
            rows_html.append(
                "<tr>"
                f'<td><span class="pill {st_cls}">{st_txt}</span></td>'
                f'<td><code>{html.escape(v.rule_id)}</code></td>'
                f'<td><code>{html.escape(str(v.expected))}</code></td>'
                f'<td><code>{html.escape(str(v.actual))}</code></td>'
                f"<td>{step_btns}</td>"
                f"<td>{html.escape(v.message)}</td>"
                "</tr>"
            )
        contract_html = f"""
        <section class="card">
          <div class="card-head">
            <h2>Contract Verdicts — {html.escape(check.contract_name)}</h2>
            <span class="pill {"pill-pass" if check.passed else "pill-fail"}">
              {check.passed_count}/{check.total_rules} passed · {check.error_count} error(s) · {check.warning_count} warning(s)
            </span>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Status</th><th>Rule</th><th>Expected</th><th>Actual</th><th>Offending Steps</th><th>Message</th></tr></thead>
              <tbody>{"".join(rows_html)}</tbody>
            </table>
          </div>
        </section>
        """

    # Diff section HTML
    diff_html = ""
    if diff is not None:
        div_banner = ""
        if diff.first_divergence is not None:
            d = diff.first_divergence
            jump_btn = (
                f'<button class="step-chip danger" data-jump="{d.candidate_step_index}">Inspect candidate #{d.candidate_step_index}</button>'
                if d.candidate_step_index is not None
                else ""
            )
            div_banner = (
                '<div class="callout callout-danger">'
                f'<div><strong>Exact First Divergence [{html.escape(d.kind)}]:</strong> '
                f'Baseline step <code>#{html.escape(str(d.baseline_step_index))}</code> '
                f'({html.escape(str(d.baseline_action or "—"))}) → '
                f'Candidate step <code>#{html.escape(str(d.candidate_step_index))}</code> '
                f'({html.escape(str(d.candidate_action or "—"))}) — {html.escape(d.reason)}</div>'
                f"{jump_btn}</div>"
            )
        else:
            div_banner = '<div class="callout callout-ok"><strong>Zero Structural Divergence:</strong> Candidate matches baseline action structure after noise normalization.</div>'

        reg_html = ""
        if diff.regressions:
            reg_items = "".join(
                f'<li><span class="pill {"pill-fail" if r.severity == "critical" else "pill-warn"}">{html.escape(r.severity.upper())}</span> '
                f'<code>{html.escape(r.kind)}</code> — {html.escape(r.message)}</li>'
                for r in diff.regressions
            )
            reg_html = f'<ul class="finding-list">{reg_items}</ul>'

        align_rows_html: list[str] = []
        for row in diff.aligned_steps:
            row_cls = f"diff-row diff-{row.status}"
            if diff.first_divergence and row.position == diff.first_divergence.alignment_position:
                row_cls += " diff-first"
            b_cell = (
                f'<code>#{row.baseline_step_index}</code> {html.escape(row.baseline_name or "")}'
                if row.baseline_step_index is not None
                else '<span class="muted">—</span>'
            )
            if row.candidate_step_index is not None:
                c_cell = (
                    f'<button class="step-chip" data-jump="{row.candidate_step_index}">#{row.candidate_step_index}</button> '
                    f"{html.escape(row.candidate_name or '')}"
                )
            else:
                c_cell = '<span class="muted">—</span>'

            delta_cls = "delta-pos" if row.token_delta > 0 else ("delta-neg" if row.token_delta < 0 else "muted")
            arg_note = html.escape(row.note)
            if row.arg_diff and not row.arg_diff.is_empty:
                arg_note += f"<details><summary>arg diff</summary><pre>{html.escape(json.dumps(row.arg_diff.to_dict(), indent=2))}</pre></details>"
            align_rows_html.append(
                f'<tr class="{row_cls}">'
                f"<td>{row.position}</td>"
                f'<td><span class="status-tag tag-{row.status}">{html.escape(row.status.upper())}</span></td>'
                f"<td>{b_cell}</td>"
                f"<td>{c_cell}</td>"
                f'<td class="{delta_cls}">{row.token_delta:+,}</td>'
                f"<td>{arg_note}</td>"
                "</tr>"
            )

        attr_rows_html = "".join(
            "<tr>"
            f"<td><code>{html.escape(a.name)}</code></td>"
            f"<td>{a.baseline_calls} → {a.candidate_calls}</td>"
            f"<td>{a.baseline_tokens:,} → {a.candidate_tokens:,}</td>"
            f'<td class="{"delta-pos" if a.token_delta > 0 else ("delta-neg" if a.token_delta < 0 else "muted")}">{a.token_delta:+,}</td>'
            f"<td>{_fmt_usd_delta(a.cost_delta_usd)}</td>"
            "</tr>"
            for a in diff.tool_attribution
        )

        diff_html = f"""
        <section class="card">
          <div class="card-head">
            <h2>Structural Trajectory Diff — {html.escape(diff.baseline_trace_id)} → {html.escape(diff.candidate_trace_id)}</h2>
            <span class="muted">Similarity: <strong>{diff.similarity_score:.1%}</strong> · Token Δ: <strong>{diff.token_delta:+,} ({diff.token_delta_pct:+.1%})</strong> · Cost Δ: <strong>{_fmt_usd_delta(diff.cost_delta_usd)}</strong></span>
          </div>
          {div_banner}
          {reg_html}
          <div class="table-wrap">
            <table>
              <thead><tr><th>Pos</th><th>Alignment</th><th>Baseline</th><th>Candidate</th><th>Token Δ</th><th>Detail</th></tr></thead>
              <tbody>{"".join(align_rows_html)}</tbody>
            </table>
          </div>
          <h3>Per-Tool Token &amp; Cost Attribution</h3>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Tool / Phase</th><th>Calls</th><th>Tokens</th><th>Token Δ</th><th>Cost Δ</th></tr></thead>
              <tbody>{attr_rows_html}</tbody>
            </table>
          </div>
        </section>
        """

    # Profiler findings HTML
    findings_html = (
        "<ul class=\"finding-list\">"
        + "".join(
            f'<li><span class="pill {"pill-fail" if f.severity == "critical" else "pill-warn"}">{html.escape(f.severity.upper())}</span> '
            f'<code>{html.escape(f.code)}</code> — {html.escape(f.message)} '
            + " ".join(f'<button class="step-chip" data-jump="{si}">#{si}</button>' for si in f.step_indices[:6])
            + "</li>"
            for f in prof.findings
        )
        + "</ul>"
        if prof.findings
        else '<div class="callout callout-ok">No loop thrashing, cache collapse, or context bloat detected.</div>'
    )

    u = trajectory.total_usage
    baseline_note = f" · Baseline: {html.escape(baseline.trace_id)}" if baseline else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(page_title)}</title>
  <style>
    :root {{
      --bg: #0b0f17;
      --surface: #111827;
      --surface-2: #161f30;
      --border: #1e293b;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --pass: #10b981;
      --warn: #f59e0b;
      --fail: #f43f5e;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      font-size: 14px;
      line-height: 1.5;
    }}
    .container {{ max-width: 1240px; margin: 0 auto; padding: 24px 20px 64px; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 20px; padding-bottom: 16px; border-bottom: 1px solid var(--border);
    }}
    h1 {{ margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }}
    h2 {{ margin: 0; font-size: 15px; font-weight: 600; }}
    h3 {{ margin: 18px 0 8px; font-size: 13px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
    .subtitle {{ color: var(--muted); font-size: 12.5px; margin-top: 4px; }}
    .badge {{
      padding: 6px 12px; border-radius: 6px; font-weight: 700; font-size: 12px;
      font-family: var(--mono); letter-spacing: 0.03em;
    }}
    .badge-pass {{ background: rgba(16,185,129,0.16); color: #34d399; border: 1px solid rgba(16,185,129,0.4); }}
    .badge-warn {{ background: rgba(245,158,11,0.16); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }}
    .badge-fail {{ background: rgba(244,63,94,0.16); color: #fb7185; border: 1px solid rgba(244,63,94,0.4); }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 12px; margin-bottom: 18px;
    }}
    .kpi {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
      padding: 12px 14px;
    }}
    .kpi-label {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-val {{ font-size: 20px; font-weight: 700; font-family: var(--mono); margin-top: 4px; }}
    .kpi-sub {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
    .card {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
      padding: 16px 18px; margin-bottom: 18px;
    }}
    .card-head {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 10px; margin-bottom: 12px;
    }}
    .grid-2 {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 16px; }}
    @media (max-width: 900px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 11.5px; color: var(--muted); }}
    .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }}
    .fg-bar {{ cursor: pointer; transition: opacity 0.12s; }}
    .fg-bar:hover rect {{ stroke: #ffffff; stroke-width: 2; }}
    .fg-bar.selected rect {{ stroke: #38bdf8; stroke-width: 2.5; }}
    .inspector-grid {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 16px; align-items: start; }}
    @media (max-width: 960px) {{ .inspector-grid {{ grid-template-columns: 1fr; }} }}
    .filter-bar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }}
    .filter-bar input, .filter-bar select {{
      background: var(--surface-2); border: 1px solid var(--border); color: var(--text);
      border-radius: 6px; padding: 6px 10px; font-size: 12.5px;
    }}
    .filter-bar input {{ flex: 1; min-width: 180px; }}
    .step-list {{ max-height: 440px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; }}
    .step-row {{
      display: grid; grid-template-columns: 44px 92px 1fr 70px; gap: 8px; align-items: center;
      padding: 8px 10px; border-bottom: 1px solid var(--border); cursor: pointer; font-size: 12.5px;
    }}
    .step-row:hover {{ background: var(--surface-2); }}
    .step-row.selected {{ background: rgba(56,189,248,0.14); border-left: 3px solid var(--accent); }}
    .step-row.has-flag {{ background: rgba(244,63,94,0.08); }}
    .inspector-box {{
      background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px;
      padding: 14px; min-height: 220px; max-height: 490px; overflow-y: auto;
    }}
    pre {{
      background: #090d14; border: 1px solid var(--border); border-radius: 6px;
      padding: 10px; overflow-x: auto; font-family: var(--mono); font-size: 12px;
      color: #cbd5e1; margin: 6px 0 12px; white-space: pre-wrap; word-break: break-word;
    }}
    code {{ font-family: var(--mono); font-size: 12px; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    th, td {{ padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; }}
    .pill {{
      display: inline-block; padding: 2px 7px; border-radius: 4px; font-family: var(--mono);
      font-size: 11px; font-weight: 700;
    }}
    .pill-pass {{ background: rgba(16,185,129,0.18); color: #34d399; }}
    .pill-warn {{ background: rgba(245,158,11,0.18); color: #fbbf24; }}
    .pill-fail {{ background: rgba(244,63,94,0.18); color: #fb7185; }}
    .step-chip {{
      background: var(--surface-2); border: 1px solid #334155; color: var(--accent);
      border-radius: 4px; padding: 2px 6px; font-family: var(--mono); font-size: 11px; cursor: pointer;
    }}
    .step-chip:hover {{ border-color: var(--accent); }}
    .step-chip.danger {{ border-color: #f43f5e; color: #fda4af; }}
    .callout {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
      padding: 10px 14px; border-radius: 8px; margin-bottom: 12px; font-size: 13px;
    }}
    .callout-danger {{ background: rgba(244,63,94,0.12); border: 1px solid rgba(244,63,94,0.4); color: #fecdd3; }}
    .callout-ok {{ background: rgba(16,185,129,0.10); border: 1px solid rgba(16,185,129,0.35); color: #a7f3d0; }}
    .finding-list {{ list-style: none; padding: 0; margin: 0 0 12px; display: flex; flex-direction: column; gap: 8px; }}
    .diff-first {{ background: rgba(244,63,94,0.14); }}
    .diff-inserted {{ background: rgba(245,158,11,0.08); }}
    .diff-tool_switch {{ background: rgba(244,63,94,0.10); }}
    .diff-arg_drift {{ background: rgba(56,189,248,0.08); }}
    .status-tag {{ font-family: var(--mono); font-size: 11px; font-weight: 700; padding: 2px 6px; border-radius: 4px; }}
    .tag-match {{ color: #34d399; background: rgba(16,185,129,0.12); }}
    .tag-arg_drift {{ color: #38bdf8; background: rgba(56,189,248,0.14); }}
    .tag-tool_switch {{ color: #fb7185; background: rgba(244,63,94,0.16); }}
    .tag-inserted {{ color: #fbbf24; background: rgba(245,158,11,0.16); }}
    .tag-deleted {{ color: #c084fc; background: rgba(192,132,252,0.16); }}
    .delta-pos {{ color: #fb7185; font-family: var(--mono); }}
    .delta-neg {{ color: #34d399; font-family: var(--mono); }}
    .muted {{ color: var(--muted); }}
    .empty {{ color: var(--muted); font-style: italic; padding: 12px 0; }}
    footer {{ text-align: center; color: #64748b; font-size: 12px; margin-top: 24px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>{html.escape(page_title)}</h1>
        <div class="subtitle">
          Trace: <code>{html.escape(trajectory.trace_id)}</code> ·
          Format: <code>{html.escape(trajectory.source_format)}</code> ·
          Model: <code>{html.escape(trajectory.model or "unknown")}</code>{baseline_note}
        </div>
      </div>
      <div class="badge {badge_cls}">{html.escape(badge_txt)}</div>
    </header>

    <section class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Health Score</div>
        <div class="kpi-val">{prof.health_score:.1f} <span class="muted">({prof.grade})</span></div>
        <div class="kpi-sub">{len(prof.findings)} diagnostic finding(s)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Total Tokens</div>
        <div class="kpi-val">{u.total_tokens:,}</div>
        <div class="kpi-sub">in {u.input_tokens:,} · out {u.output_tokens:,}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Est. Cost</div>
        <div class="kpi-val">${u.estimated_usd:.4f}</div>
        <div class="kpi-sub">duration {trajectory.total_duration_ms:,.0f} ms</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Prompt Cache</div>
        <div class="kpi-val">{prof.cache.cache_hit_ratio:.1%}</div>
        <div class="kpi-sub">{prof.cache.wasted_uncached_tokens:,} missed tok</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Loop Cycles</div>
        <div class="kpi-val">{prof.max_loop_cycles}</div>
        <div class="kpi-sub">{len(prof.loops)} cycle(s) · {len(prof.redundant_retries)} retry group(s)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Context Slope</div>
        <div class="kpi-val">{prof.context_growth.slope_tokens_per_turn:+,.0f}</div>
        <div class="kpi-sub">tok/turn · R²={prof.context_growth.r_squared:.2f}</div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <h2>Interactive Execution Flamegraph</h2>
        <div class="legend">
          <span><i class="dot" style="background:#4f46e5"></i>LLM Turn</span>
          <span><i class="dot" style="background:#0891b2"></i>Tool Call</span>
          <span><i class="dot" style="background:#059669"></i>Tool Result</span>
          <span><i class="dot" style="background:#b45309"></i>Reasoning</span>
          <span><i class="dot" style="background:#be123c"></i>Error / Divergence</span>
        </div>
      </div>
      {flamegraph_svg}
    </section>

    <div class="grid-2">
      <section class="card">
        <div class="card-head">
          <h2>Context Growth &amp; Prompt Cache per Turn</h2>
          <div class="legend">
            <span><i class="dot" style="background:#10b981"></i>Cached</span>
            <span><i class="dot" style="background:#f59e0b"></i>Uncached</span>
            <span><i class="dot" style="background:#818cf8"></i>Total Input</span>
          </div>
        </div>
        {chart_svg}
      </section>
      <section class="card">
        <div class="card-head">
          <h2>Profiler Diagnostics</h2>
          <span class="muted">{len(trajectory.steps)} steps · {len(trajectory.tool_calls)} tool calls · {prof.error_count} error(s)</span>
        </div>
        {findings_html}
      </section>
    </div>

    {diff_html}
    {contract_html}

    <section class="card">
      <div class="card-head">
        <h2>Step Inspector</h2>
        <span class="muted">Click any flamegraph span or timeline row to inspect arguments, results, and token usage.</span>
      </div>
      <div class="inspector-grid">
        <div>
          <div class="filter-bar">
            <input id="step-search" type="text" placeholder="Filter by tool name, argument, error, or output..." />
            <select id="kind-filter">
              <option value="all">All kinds</option>
              <option value="llm_turn">LLM turns</option>
              <option value="tool_call">Tool calls</option>
              <option value="tool_result">Tool results</option>
              <option value="reasoning">Reasoning</option>
              <option value="error">Errors / flagged</option>
            </select>
          </div>
          <div id="step-list" class="step-list"></div>
        </div>
        <div id="inspector-box" class="inspector-box">
          <div class="empty">Select a step to inspect its causal links, arguments, result, and usage.</div>
        </div>
      </div>
    </section>

    <footer>Generated locally by trajgauge · Zero external dependencies or telemetry</footer>
  </div>

  <script id="trajgauge-data" type="application/json">{_safe_json_for_script(steps_payload)}</script>
  <script>
  (function() {{
    const steps = JSON.parse(document.getElementById('trajgauge-data').textContent || '[]');
    const listEl = document.getElementById('step-list');
    const inspEl = document.getElementById('inspector-box');
    const searchEl = document.getElementById('step-search');
    const kindEl = document.getElementById('kind-filter');
    let selectedIdx = steps.length ? 0 : -1;

    function esc(v) {{
      return String(v == null ? '' : v)
        .replace(/&/g, '&amp;').replace(/</g, '&lt;')
        .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    }}

    function renderInspector(idx) {{
      selectedIdx = idx;
      const s = steps.find(x => x.index === idx);
      document.querySelectorAll('.fg-bar').forEach(el => {{
        el.classList.toggle('selected', Number(el.dataset.step) === idx);
      }});
      document.querySelectorAll('.step-row').forEach(el => {{
        el.classList.toggle('selected', Number(el.dataset.step) === idx);
      }});
      if (!s) {{
        inspEl.innerHTML = '<div class="empty">Step not found.</div>';
        return;
      }}
      const flagsHtml = (s.flags || []).map(f =>
        '<span class="pill ' + (f === 'ERROR' || f === 'FIRST_DIVERGENCE' || f === 'CONTRACT_VIOLATION' ? 'pill-fail' : 'pill-warn') + '">' + esc(f) + '</span>'
      ).join(' ');
      const violHtml = (s.violations && s.violations.length)
        ? '<h3>Contract Violations</h3><pre>' + esc(s.violations.join('\\n')) + '</pre>' : '';
      const argHtml = (s.arguments && Object.keys(s.arguments).length)
        ? '<h3>Arguments</h3><pre>' + esc(JSON.stringify(s.arguments, null, 2)) + '</pre>' : '';
      const resHtml = (s.result !== null && s.result !== undefined)
        ? '<h3>Result</h3><pre>' + esc(typeof s.result === 'string' ? s.result : JSON.stringify(s.result, null, 2)) + '</pre>' : '';
      const contentHtml = s.content
        ? '<h3>Content</h3><pre>' + esc(s.content) + '</pre>' : '';
      const errHtml = s.error
        ? '<h3>Error</h3><pre style="border-color:#f43f5e;color:#fda4af">' + esc(s.error) + '</pre>' : '';

      inspEl.innerHTML =
        '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">' +
          '<strong>Step #' + s.index + ' · ' + esc(s.name || s.kind) + '</strong>' +
          '<div>' + flagsHtml + '</div>' +
        '</div>' +
        '<div class="muted" style="font-size:12px;margin-bottom:10px;">' +
          'Kind: <code>' + esc(s.kind) + '</code> · ID: <code>' + esc(s.step_id) + '</code> · ' +
          'Parent: <code>' + esc(s.parent_id || 'root') + '</code> · ' +
          'Duration: <code>' + s.duration_ms + 'ms</code>' +
        '</div>' +
        '<div class="muted" style="font-size:12px;margin-bottom:10px;">' +
          'Tokens: <code>in=' + s.usage.input_tokens + '</code> · ' +
          '<code>cached=' + s.usage.cached_input_tokens + '</code> · ' +
          '<code>out=' + s.usage.output_tokens + '</code> · ' +
          '<code>$' + Number(s.usage.estimated_usd || 0).toFixed(5) + '</code>' +
        '</div>' +
        violHtml + errHtml + argHtml + resHtml + contentHtml;
    }}

    function renderList() {{
      const q = (searchEl.value || '').trim().toLowerCase();
      const k = kindEl.value;
      const filtered = steps.filter(s => {{
        if (k === 'error') {{
          if (!s.is_error && (!s.flags || !s.flags.length)) return false;
        }} else if (k !== 'all' && s.kind !== k) {{
          return false;
        }}
        if (!q) return true;
        const hay = (s.name + ' ' + s.kind + ' ' + s.content + ' ' + (s.error || '') + ' ' + JSON.stringify(s.arguments || {{}})).toLowerCase();
        return hay.includes(q);
      }});
      if (!filtered.length) {{
        listEl.innerHTML = '<div class="empty" style="padding:14px;">No matching steps.</div>';
        return;
      }}
      listEl.innerHTML = filtered.map(s => {{
        const flagCls = (s.flags && s.flags.length) ? ' has-flag' : '';
        const selCls = s.index === selectedIdx ? ' selected' : '';
        const tok = (s.usage.input_tokens + s.usage.output_tokens);
        return '<div class="step-row' + flagCls + selCls + '" data-step="' + s.index + '">' +
          '<code>#' + s.index + '</code>' +
          '<span class="muted">' + esc(s.kind) + '</span>' +
          '<span>' + esc(s.name || s.kind) + (s.flags.length ? ' <span class="pill pill-fail">' + esc(s.flags[0]) + '</span>' : '') + '</span>' +
          '<span class="muted" style="text-align:right">' + (tok ? tok.toLocaleString() + 't' : s.duration_ms + 'ms') + '</span>' +
        '</div>';
      }}).join('');
      listEl.querySelectorAll('.step-row').forEach(row => {{
        row.addEventListener('click', () => renderInspector(Number(row.dataset.step)));
      }});
    }}

    document.querySelectorAll('.fg-bar, .chart-turn').forEach(el => {{
      el.addEventListener('click', () => renderInspector(Number(el.dataset.step)));
    }});
    document.querySelectorAll('[data-jump]').forEach(btn => {{
      btn.addEventListener('click', () => {{
        const idx = Number(btn.dataset.jump);
        renderInspector(idx);
        inspEl.scrollIntoView({{ behavior: 'smooth', block: 'nearest' }});
      }});
    }});
    searchEl.addEventListener('input', renderList);
    kindEl.addEventListener('change', renderList);
    renderList();
    if (selectedIdx >= 0) renderInspector(selectedIdx);
  }})();
  </script>
</body>
</html>
"""
