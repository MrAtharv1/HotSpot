"""Pure-Python SVG visualisations for Phase 6 benchmark outputs."""

from __future__ import annotations

from typing import Any

from engine.world import CANONICAL_SCENARIO_IDS


def render_benchmark_frontier_svg(report: dict[str, Any]) -> str:
    """Render horizontal bar + 95% CI comparison of failures prevented & false-alarm truck rolls."""
    width, height = 980, 560
    pad_l, pad_r = 210, 40
    half_gap = 56
    chart_w = (width - pad_l - pad_r - half_gap) / 2.0
    x_left = float(pad_l)
    x_right = x_left + chart_w + half_gap

    pols = report["policies"]
    order = [
        ("P0_do_nothing", "#a1a1aa"),
        ("P1_threshold_80pct", "#71717a"),
        ("P2_lgbm_treeshap", "#d97706"),
        ("P3_unconstrained_l1_cf", "#ea580c"),
        ("P4_no_physics_prior", "#60a5fa"),
        ("P4_no_ensemble", "#3b82f6"),
        ("P4_no_probe_planner", "#2563eb"),
        ("P4_causaltwin", "#16a34a"),
        ("P5_oracle", "#18181b"),
    ]
    present = [(pid, col) for pid, col in order if pid in pols]

    max_fp = max(0.05, max(pols[p]["failures_prevented"]["ci_high"] for p, _ in present) * 1.15)
    max_fa = max(1.0, max(pols[p]["false_alarm_truck_rolls"]["ci_high"] for p, _ in present) * 1.2)

    hl = report["headline"]
    lines = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        "<style>",
        (
            "  text { font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; "
            "fill: #18181b; }"
        ),
        "  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .muted { fill: #52525b; font-size: 11px; }",
        "  .title { font-size: 16px; font-weight: 600; }",
        "  .panel { font-size: 12.5px; font-weight: 600; }",
        "  .grid { stroke: #e4e4e7; stroke-width: 1; }",
        "  .ci { stroke: #18181b; stroke-width: 1.6; }",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff" />',
        (
            '<text x="32" y="30" class="title">'
            "HOTSPOT (CausalTwin) — Phase 6 Policy Benchmark (Fixed 24 Crew-Hours)</text>"
        ),
        (
            f'<text x="32" y="49" class="muted">'
            f"MEASURED on SIMULATOR ASSUMPTION ({hl['n_seeds']} paired seeds, 10%/yr baseline) | "
            f"Headline P4-P2 delta: {hl['value']:+.4f} [{hl['ci_low']:+.4f}, "
            f"{hl['ci_high']:+.4f}] ({hl['relative_gain_pct']:+.1f}%)"
            "</text>"
        ),
        f'<text x="{x_left}" y="82" class="panel">Expected Failures Prevented (95% CI)</text>',
        (
            f'<text x="{x_right}" y="82" class="panel">'
            "False-Alarm Truck Rolls (lower is better)</text>"
        ),
    ]

    top_y = 98.0
    row_h = 44.0
    bar_h = 22.0

    for frac in (0.0, 0.5, 1.0):
        gx1 = x_left + frac * chart_w
        gx2 = x_right + frac * chart_w
        bot_y = top_y + len(present) * row_h
        lines.append(
            f'<line x1="{gx1:.1f}" y1="{top_y}" x2="{gx1:.1f}" y2="{bot_y}" class="grid" />'
        )
        lines.append(
            f'<text x="{gx1:.1f}" y="{bot_y + 16}" text-anchor="middle" '
            f'class="muted mono">{frac * max_fp:.2f}</text>'
        )
        lines.append(
            f'<line x1="{gx2:.1f}" y1="{top_y}" x2="{gx2:.1f}" y2="{bot_y}" class="grid" />'
        )
        lines.append(
            f'<text x="{gx2:.1f}" y="{bot_y + 16}" text-anchor="middle" '
            f'class="muted mono">{frac * max_fa:.1f}</text>'
        )

    for idx, (pid, col) in enumerate(present):
        ry = top_y + idx * row_h
        cy = ry + bar_h / 2.0
        fp = pols[pid]["failures_prevented"]
        fa = pols[pid]["false_alarm_truck_rolls"]

        lines.append(
            f'<text x="{x_left - 10}" y="{cy + 4:.1f}" text-anchor="end" '
            f'class="muted mono">{pid}</text>'
        )

        # Left bar: failures prevented + CI whisker
        w_fp = max(0.0, (fp["mean"] / max_fp) * chart_w)
        x_lo = x_left + max(0.0, (fp["ci_low"] / max_fp) * chart_w)
        x_hi = x_left + min(chart_w, (fp["ci_high"] / max_fp) * chart_w)
        lines.append(
            f'<rect x="{x_left:.1f}" y="{ry:.1f}" width="{w_fp:.1f}" height="{bar_h}" '
            f'fill="{col}" rx="2" />'
        )
        lines.append(
            f'<line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" class="ci" />'
        )
        lines.append(
            f'<text x="{x_hi + 6:.1f}" y="{cy + 4:.1f}" class="muted mono">{fp["mean"]:.3f}</text>'
        )

        # Right bar: false-alarm truck rolls + CI whisker
        w_fa = max(0.0, (fa["mean"] / max_fa) * chart_w)
        fx_lo = x_right + max(0.0, (fa["ci_low"] / max_fa) * chart_w)
        fx_hi = x_right + min(chart_w, (fa["ci_high"] / max_fa) * chart_w)
        lines.append(
            f'<rect x="{x_right:.1f}" y="{ry:.1f}" width="{w_fa:.1f}" height="{bar_h}" '
            f'fill="{col}" opacity="0.85" rx="2" />'
        )
        lines.append(
            f'<line x1="{fx_lo:.1f}" y1="{cy:.1f}" x2="{fx_hi:.1f}" y2="{cy:.1f}" class="ci" />'
        )
        lines.append(
            f'<text x="{fx_hi + 6:.1f}" y="{cy + 4:.1f}" class="muted mono">{fa["mean"]:.2f}</text>'
        )

    footer = (
        f"git={report['git_hash']} | "
        f"seeds={report['config']['seeds'][0]}..{report['config']['seeds'][-1]} "
        f"| where_we_lose entries={len(report['where_we_lose'])} | SIMULATOR ASSUMPTION"
    )
    lines.append(f'<text x="32" y="{height - 16}" class="muted mono">{footer}</text>')
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_benchmark_scenarios_svg(report: dict[str, Any]) -> str:
    """Render per-scenario failures prevented across P1, P2, P3, P4, P5 + 5/10/15% sensitivity."""
    width, height = 980, 560
    pad_l, pad_r = 72, 36
    plot_w = width - pad_l - pad_r

    scens = report["scenarios"]
    sens = report["sensitivity"]
    compare = [
        ("P1_threshold_80pct", "#71717a", "P1 Thresh"),
        ("P2_lgbm_treeshap", "#d97706", "P2 SHAP"),
        ("P3_unconstrained_l1_cf", "#ea580c", "P3 L1-CF"),
        ("P4_causaltwin", "#16a34a", "P4 CausalTwin"),
        ("P5_oracle", "#18181b", "P5 Oracle"),
    ]

    max_sc = max(
        0.01,
        max(
            scens[s][pid]["mean_failures_prevented"]
            for s in CANONICAL_SCENARIO_IDS
            if s in scens
            for pid, _, _ in compare
            if pid in scens[s]
        )
        * 1.15,
    )

    p1_y, p1_h = 84.0, 200.0
    p2_y, p2_h = 356.0, 145.0

    lines = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        "<style>",
        (
            "  text { font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; "
            "fill: #18181b; }"
        ),
        "  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .muted { fill: #52525b; font-size: 11px; }",
        "  .title { font-size: 16px; font-weight: 600; }",
        "  .panel { font-size: 12.5px; font-weight: 600; }",
        "  .grid { stroke: #e4e4e7; stroke-width: 1; }",
        "  .axis { stroke: #a1a1aa; stroke-width: 1.2; }",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff" />',
        (
            f'<text x="{pad_l}" y="30" class="title">'
            "HOTSPOT (CausalTwin) — Canonical Scenarios &amp; Failure-Rate Sensitivity</text>"
        ),
        (
            f'<text x="{pad_l}" y="49" class="muted">'
            "Mean expected failures prevented per scenario (top) and across "
            "5% / 10% / 15% annual failure rates (bottom)</text>"
        ),
    ]

    # Legend
    lx = float(pad_l)
    for _pid, col, lbl in compare:
        lines.append(f'<rect x="{lx:.1f}" y="60" width="12" height="10" fill="{col}" rx="2" />')
        lines.append(f'<text x="{lx + 16:.1f}" y="69" class="muted">{lbl}</text>')
        lx += 116.0

    # Top panel: 6 canonical scenarios
    for frac in (0.0, 0.5, 1.0):
        gy = p1_y + p1_h - frac * p1_h
        lines.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" y2="{gy:.1f}" class="grid" />'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" '
            f'class="muted mono">{frac * max_sc:.3f}</text>'
        )

    grp_w = plot_w / len(CANONICAL_SCENARIO_IDS)
    bw = min(20.0, (grp_w - 18.0) / len(compare))
    for s_idx, scen_id in enumerate(CANONICAL_SCENARIO_IDS):
        gx0 = pad_l + s_idx * grp_w + 9.0
        for p_idx, (pid, col, _lbl) in enumerate(compare):
            val = scens.get(scen_id, {}).get(pid, {}).get("mean_failures_prevented", 0.0)
            bh = max(0.0, (val / max_sc) * p1_h)
            bx = gx0 + p_idx * (bw + 2.0)
            lines.append(
                f'<rect x="{bx:.1f}" y="{p1_y + p1_h - bh:.1f}" width="{bw:.1f}" '
                f'height="{bh:.1f}" fill="{col}" rx="1.5" />'
            )
        cx = pad_l + (s_idx + 0.5) * grp_w
        lines.append(
            f'<text x="{cx:.1f}" y="{p1_y + p1_h + 16}" text-anchor="middle" '
            f'class="muted mono">{scen_id}</text>'
        )
    lines.append(
        f'<rect x="{pad_l}" y="{p1_y}" width="{plot_w}" height="{p1_h}" fill="none" class="axis" />'
    )

    # Bottom panel: 5% / 10% / 15% sensitivity
    lines.append(
        f'<text x="{pad_l}" y="{p2_y - 10}" class="panel">'
        "Fleet Failure-Rate Sensitivity (5% / 10% / 15% Annual Baseline)</text>"
    )
    rate_keys = list(sens.keys())
    max_sens = max(
        0.05,
        max(
            sens[rk]["policies"][pid]["failures_prevented"]["mean"]
            for rk in rate_keys
            for pid, _, _ in compare
            if pid in sens[rk]["policies"]
        )
        * 1.15,
    )
    for frac in (0.0, 0.5, 1.0):
        gy = p2_y + p2_h - frac * p2_h
        lines.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" y2="{gy:.1f}" class="grid" />'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" '
            f'class="muted mono">{frac * max_sens:.2f}</text>'
        )

    rgrp_w = plot_w / max(len(rate_keys), 1)
    rbw = min(32.0, (rgrp_w - 40.0) / len(compare))
    for r_idx, rk in enumerate(rate_keys):
        gx0 = pad_l + r_idx * rgrp_w + 20.0
        for p_idx, (pid, col, _lbl) in enumerate(compare):
            val = sens[rk]["policies"].get(pid, {}).get("failures_prevented", {}).get("mean", 0.0)
            bh = max(0.0, (val / max_sens) * p2_h)
            bx = gx0 + p_idx * (rbw + 4.0)
            lines.append(
                f'<rect x="{bx:.1f}" y="{p2_y + p2_h - bh:.1f}" width="{rbw:.1f}" '
                f'height="{bh:.1f}" fill="{col}" rx="2" />'
            )
        cx = pad_l + (r_idx + 0.5) * rgrp_w
        lines.append(
            f'<text x="{cx:.1f}" y="{p2_y + p2_h + 16}" text-anchor="middle" '
            f'class="muted mono">{rk} annual rate</text>'
        )
    lines.append(
        f'<rect x="{pad_l}" y="{p2_y}" width="{plot_w}" height="{p2_h}" fill="none" class="axis" />'
    )

    lines.append(
        f'<text x="{pad_l}" y="{height - 16}" class="muted mono">'
        f"git={report['git_hash']} | SIMULATOR ASSUMPTION | "
        "pre-registered docs/BENCH_PROTOCOL.md</text>"
    )
    lines.append("</svg>\n")
    return "\n".join(lines)
