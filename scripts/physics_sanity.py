"""Generate results/physics_sanity.svg and results/physics_sanity.json for Phase 1 Gate.

Simulates a 24-hour Indian summer heatwave day (15-min steps, 100 kVA ONAN DTR)
comparing IEC 60076-7 and IEEE C57.91 thermal trajectories plus phase-imbalance
impact. Pure-Python SVG output requires zero plotting dependencies.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

from engine.physics import (
    IEC60076ThermalModel,
    IEEEC5791ThermalModel,
    ThermalParams,
    effective_load_pu,
    rated_lv_current_amps,
)


def _git_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
            ).strip()
            or "uncommitted"
        )
    except Exception:
        return "uncommitted"


def _polyline(
    xs: np.ndarray,
    ys: np.ndarray,
    x0: float,
    y0: float,
    w: float,
    h: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> str:
    pts: list[str] = []
    for x, y in zip(xs, ys, strict=True):
        px = x0 + ((float(x) - x_min) / (x_max - x_min)) * w
        py = y0 + h - ((float(y) - y_min) / (y_max - y_min)) * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def render_sanity_svg(
    hours: np.ndarray,
    ambient_c: np.ndarray,
    k_balanced: np.ndarray,
    k_eff: np.ndarray,
    iec_oil: np.ndarray,
    iec_hot: np.ndarray,
    ieee_oil: np.ndarray,
    ieee_hot: np.ndarray,
    iec_ageing: np.ndarray,
    ieee_ageing: np.ndarray,
    meta: dict[str, str | float | int],
) -> str:
    width, height = 980, 620
    pad_l, pad_r = 72, 36
    plot_w = width - pad_l - pad_r

    # Panel 1: Temperatures (top)
    p1_y, p1_h = 74, 240
    t_min, t_max = (
        20.0,
        max(145.0, float(np.ceil(max(iec_hot.max(), ieee_hot.max()) / 10.0) * 10.0)),
    )

    # Panel 2: Effective Load K (bottom-left) & Relative Ageing Rate (bottom-right)
    p2_y, p2_h = 372, 180
    half_w = (plot_w - 56) / 2.0
    p2l_x = float(pad_l)
    p2r_x = float(pad_l) + half_w + 56.0
    k_min, k_max = 0.0, max(1.6, float(np.ceil(k_eff.max() * 5.0) / 5.0))
    v_max = max(20.0, float(np.ceil(max(iec_ageing.max(), ieee_ageing.max()) / 10.0) * 10.0))

    lines: list[str] = [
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
        "  .subtitle { font-size: 11.5px; fill: #52525b; }",
        "  .panel-title { font-size: 12.5px; font-weight: 600; }",
        "  .grid { stroke: #e4e4e7; stroke-width: 1; }",
        "  .axis { stroke: #a1a1aa; stroke-width: 1.2; }",
        "  .ref { stroke: #dc2626; stroke-width: 1; stroke-dasharray: 4 4; opacity: 0.65; }",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff" />',
        (
            f'<text x="{pad_l}" y="30" class="title">'
            "HOTSPOT (CausalTwin) — Phase 1 Thermal Physics Sanity Check (Heatwave Day)</text>"
        ),
        (
            f'<text x="{pad_l}" y="49" class="subtitle">'
            "SCENARIO forcing (45 C Indian heatwave + evening peak + 3-phase unbalance, "
            "100 kVA ONAN, 15-min ZOH) | "
            f"IEC peak hot-spot: {iec_hot.max():.1f} C | "
            f"IEEE peak hot-spot: {ieee_hot.max():.1f} C"
            "</text>"
        ),
    ]

    # --- Panel 1: Temperatures ---
    lines.append(
        f'<text x="{pad_l}" y="{p1_y - 10}" class="panel-title">'
        "Internal Temperatures (°C): IEC 60076-7 vs IEEE C57.91</text>"
    )
    for tick in range(20, int(t_max) + 1, 20):
        gy = p1_y + p1_h - ((tick - t_min) / (t_max - t_min)) * p1_h
        lines.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" y2="{gy:.1f}" class="grid" />'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" '
            f'class="muted mono">{tick}</text>'
        )
    for hr in range(0, 25, 4):
        gx = pad_l + (hr / 24.0) * plot_w
        lines.append(
            f'<line x1="{gx:.1f}" y1="{p1_y}" x2="{gx:.1f}" y2="{p1_y + p1_h}" class="grid" />'
        )
        lines.append(
            f'<text x="{gx:.1f}" y="{p1_y + p1_h + 16}" text-anchor="middle" '
            f'class="muted mono">{hr:02d}:00</text>'
        )

    # 98 C IEC rated reference line
    y98 = p1_y + p1_h - ((98.0 - t_min) / (t_max - t_min)) * p1_h
    lines.append(
        f'<line x1="{pad_l}" y1="{y98:.1f}" x2="{pad_l + plot_w}" y2="{y98:.1f}" class="ref" />'
    )
    lines.append(
        f'<text x="{pad_l + plot_w - 4}" y="{y98 - 4:.1f}" text-anchor="end" '
        'class="muted mono">98 C (IEC V=1)</text>'
    )

    series_p1 = [
        ("Ambient", ambient_c, "#71717a", "1.6", "4 3"),
        ("IEC Top-Oil", iec_oil, "#0284c7", "2.0", ""),
        ("IEEE Top-Oil", ieee_oil, "#38bdf8", "1.6", "5 3"),
        ("IEC Hot-Spot", iec_hot, "#dc2626", "2.4", ""),
        ("IEEE Hot-Spot", ieee_hot, "#f97316", "1.8", "5 3"),
    ]
    for _lbl, vals, color, sw, dash in series_p1:
        pts = _polyline(hours, vals, pad_l, p1_y, plot_w, p1_h, 0.0, 24.0, t_min, t_max)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"'
            f'{dash_attr} points="{pts}" />'
        )

    # Legend for Panel 1
    lx = pad_l + 10
    ly = p1_y + 16
    for lbl, _vals, color, sw, dash in series_p1:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" '
            f'stroke="{color}" stroke-width="{sw}"{dash_attr} />'
        )
        lines.append(f'<text x="{lx + 24}" y="{ly}" class="muted">{lbl}</text>')
        lx += 112

    lines.append(
        f'<rect x="{pad_l}" y="{p1_y}" width="{plot_w}" height="{p1_h}" fill="none" class="axis" />'
    )

    # --- Panel 2 Left: Per-unit Load K ---
    lines.append(
        f'<text x="{p2l_x}" y="{p2_y - 10}" class="panel-title">'
        "Per-Unit Load: Balanced Mean vs Imbalance K_eff</text>"
    )
    for tick in [0.0, 0.4, 0.8, 1.2, 1.6]:
        if tick > k_max:
            continue
        gy = p2_y + p2_h - ((tick - k_min) / (k_max - k_min)) * p2_h
        lines.append(
            f'<line x1="{p2l_x}" y1="{gy:.1f}" x2="{p2l_x + half_w}" y2="{gy:.1f}" class="grid" />'
        )
        lines.append(
            f'<text x="{p2l_x - 8}" y="{gy + 4:.1f}" text-anchor="end" '
            f'class="muted mono">{tick:.1f}</text>'
        )
    for hr in range(0, 25, 6):
        gx = p2l_x + (hr / 24.0) * half_w
        lines.append(
            f'<text x="{gx:.1f}" y="{p2_y + p2_h + 16}" text-anchor="middle" '
            f'class="muted mono">{hr:02d}:00</text>'
        )

    pts_kbal = _polyline(hours, k_balanced, p2l_x, p2_y, half_w, p2_h, 0.0, 24.0, k_min, k_max)
    pts_keff = _polyline(hours, k_eff, p2l_x, p2_y, half_w, p2_h, 0.0, 24.0, k_min, k_max)
    lines.append(
        f'<polyline fill="none" stroke="#71717a" stroke-width="1.8" stroke-dasharray="4 3" '
        f'points="{pts_kbal}" />'
    )
    lines.append(
        f'<polyline fill="none" stroke="#18181b" stroke-width="2.2" points="{pts_keff}" />'
    )
    lines.append(
        f'<text x="{p2l_x + 10}" y="{p2_y + 16}" class="muted">'
        "Solid: K_eff (worst phase + gamma*I_n) | Dashed: 3-phase mean K</text>"
    )
    lines.append(
        f'<rect x="{p2l_x}" y="{p2_y}" width="{half_w}" height="{p2_h}" fill="none" class="axis" />'
    )

    # --- Panel 2 Right: Relative Ageing Rate ---
    lines.append(
        f'<text x="{p2r_x}" y="{p2_y - 10}" class="panel-title">'
        "Relative Ageing Rate (V IEC kraft vs F_AA IEEE upgraded)</text>"
    )
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        val = frac * v_max
        gy = p2_y + p2_h - frac * p2_h
        lines.append(
            f'<line x1="{p2r_x}" y1="{gy:.1f}" x2="{p2r_x + half_w}" y2="{gy:.1f}" class="grid" />'
        )
        lines.append(
            f'<text x="{p2r_x - 8}" y="{gy + 4:.1f}" text-anchor="end" '
            f'class="muted mono">{val:.0f}x</text>'
        )
    for hr in range(0, 25, 6):
        gx = p2r_x + (hr / 24.0) * half_w
        lines.append(
            f'<text x="{gx:.1f}" y="{p2_y + p2_h + 16}" text-anchor="middle" '
            f'class="muted mono">{hr:02d}:00</text>'
        )

    pts_viec = _polyline(hours, iec_ageing, p2r_x, p2_y, half_w, p2_h, 0.0, 24.0, 0.0, v_max)
    pts_vieee = _polyline(hours, ieee_ageing, p2r_x, p2_y, half_w, p2_h, 0.0, 24.0, 0.0, v_max)
    lines.append(
        f'<polyline fill="none" stroke="#dc2626" stroke-width="2.2" points="{pts_viec}" />'
    )
    lines.append(
        f'<polyline fill="none" stroke="#f97316" stroke-width="1.8" stroke-dasharray="5 3" '
        f'points="{pts_vieee}" />'
    )
    lines.append(
        f'<text x="{p2r_x + 10}" y="{p2_y + 16}" class="muted">'
        "Red: IEC V (98 C kraft) | Orange: IEEE F_AA (110 C upgraded)</text>"
    )
    lines.append(
        f'<rect x="{p2r_x}" y="{p2_y}" width="{half_w}" height="{p2_h}" fill="none" class="axis" />'
    )

    # Provenance footer
    footer = (
        f"MEASURED simulation on SCENARIO heatwave | git={meta['git_hash']} | "
        f"seed={meta['seed']} | IEC eq-ageing={meta['iec_equiv_ageing_hours']:.1f}h/24h | "
        f"IEEE eq-ageing={meta['ieee_equiv_ageing_hours']:.1f}h/24h | "
        f"1000-unit bench={meta['fleet_1000_iec_ms']:.1f} ms"
    )
    lines.append(f'<text x="{pad_l}" y="{height - 18}" class="muted mono">{footer}</text>')
    lines.append("</svg>\n")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1 heatwave sanity check and save SVG")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-svg", type=Path, default=Path("results/physics_sanity.svg"))
    parser.add_argument("--out-json", type=Path, default=Path("results/physics_sanity.json"))
    args = parser.parse_args(argv)

    dt_min = 15.0
    n_steps = 96
    hours = np.arange(n_steps, dtype=np.float64) * (dt_min / 60.0)

    # SCENARIO: North-Indian May heatwave (31 C overnight low -> 45 C 15:00 peak)
    ambient_c = 38.0 + 7.0 * np.sin((hours - 9.0) * math.pi / 12.0)

    # SCENARIO: 100 kVA DTR at 415 V with evening residential AC peak + phase imbalance
    params = ThermalParams(rated_kva=100.0, rated_v_ll=415.0, gamma_neutral=0.5)
    i_rated = float(rated_lv_current_amps(100.0, 415.0))

    diurnal = (
        0.55
        + 0.35 * np.exp(-0.5 * ((hours - 15.0) / 3.2) ** 2)
        + 0.45 * np.exp(-0.5 * ((hours - 21.0) / 2.2) ** 2)
    )
    i_a = diurnal * i_rated * 1.16  # Heavily loaded phase
    i_b = diurnal * i_rated * 0.96
    i_c = diurnal * i_rated * 0.88
    k_balanced = ((i_a + i_b + i_c) / 3.0) / i_rated
    k_eff = effective_load_pu(
        i_a, i_b, i_c, i_rated, i_neutral=None, gamma=float(params.gamma_neutral)
    )

    iec = IEC60076ThermalModel(params)
    ieee = IEEEC5791ThermalModel(params)
    traj_iec = iec.simulate(k_eff, ambient_c, dt_min=dt_min)
    traj_ieee = ieee.simulate(k_eff, ambient_c, dt_min=dt_min)

    # Measure vectorised 1,000-transformer speed (deterministic seed)
    rng = np.random.default_rng(args.seed)
    k_fleet = np.clip(k_eff[:, np.newaxis] * rng.uniform(0.75, 1.25, size=(1, 1000)), 0.1, 1.6)
    t0 = time.perf_counter()
    iec.simulate(k_fleet, ambient_c, dt_min=dt_min)
    iec_1000_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    ieee.simulate(k_fleet, ambient_c, dt_min=dt_min)
    ieee_1000_ms = (time.perf_counter() - t1) * 1000.0

    meta: dict[str, str | float | int] = {
        "provenance": "MEASURED_ON_SCENARIO_FORCING",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_hash": _git_hash(),
        "seed": args.seed,
        "rated_kva": 100.0,
        "rated_lv_current_a": round(i_rated, 3),
        "peak_ambient_c": round(float(ambient_c.max()), 2),
        "peak_k_balanced": round(float(k_balanced.max()), 3),
        "peak_k_eff": round(float(k_eff.max()), 3),
        "iec_peak_top_oil_c": round(float(traj_iec.theta_o_c.max()), 2),
        "iec_peak_hotspot_c": round(float(traj_iec.theta_h_c.max()), 2),
        "ieee_peak_top_oil_c": round(float(traj_ieee.theta_o_c.max()), 2),
        "ieee_peak_hotspot_c": round(float(traj_ieee.theta_h_c.max()), 2),
        "iec_equiv_ageing_hours": round(float(traj_iec.ageing.cum_equiv_hours[-1]), 2),
        "ieee_equiv_ageing_hours": round(float(traj_ieee.ageing.cum_equiv_hours[-1]), 2),
        "fleet_1000_iec_ms": round(iec_1000_ms, 2),
        "fleet_1000_ieee_ms": round(ieee_1000_ms, 2),
    }

    svg = render_sanity_svg(
        hours=hours,
        ambient_c=ambient_c,
        k_balanced=k_balanced,
        k_eff=k_eff,
        iec_oil=traj_iec.theta_o_c,
        iec_hot=traj_iec.theta_h_c,
        ieee_oil=traj_ieee.theta_o_c,
        ieee_hot=traj_ieee.theta_h_c,
        iec_ageing=traj_iec.ageing.ageing_rate,
        ieee_ageing=traj_ieee.ageing.ageing_rate,
        meta=meta,
    )

    args.out_svg.parent.mkdir(parents=True, exist_ok=True)
    args.out_svg.write_text(svg, encoding="utf-8")
    args.out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print("=== PHASE 1 PHYSICS SANITY SUMMARY ===")
    for k, v in meta.items():
        print(f"  {k}: {v}")
    print(f"Saved: {args.out_svg} and {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
