"""Phase 3 Tier-A zero-sensor thermal twin validation & ablation script.

Generates:
    - results/twin_validation.json (provenance=MEASURED, git_hash, seed, limits, losses)
    - results/twin_validation.svg  (pure-Python SVG: masked test trajectory + shift ablation bars)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from engine.twin import (
    LightGBMOnlyThermalModel,
    ZeroSensorPersistenceModel,
    ZeroSensorThermalTwin,
    evaluate_interval_metrics,
    load_tier_a_dataset,
    make_time_blocked_split,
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


def _compute_shift_mask(
    train_inputs,
    test_inputs,
    has_ambient_sensor: bool,
) -> tuple[np.ndarray, str]:
    """Identify hot-afternoon / upper-tail shift steps in test not well covered in training."""
    secs = test_inputs.timestamps_utc.astype("datetime64[s]").astype(np.int64)
    hours = (secs % 86_400) / 3600.0
    afternoon = (hours >= 12.0) & (hours <= 18.0)

    if has_ambient_sensor:
        amb_p90_tr = float(np.nanpercentile(train_inputs.ambient_c, 90.0))
        mask = afternoon & (test_inputs.ambient_c >= amb_p90_tr)
        if int(np.sum(mask)) >= 15:
            return mask, f"hot_afternoon_ambient >= train_p90 ({amb_p90_tr:.2f} C)"
        # Fallback to top 15% test ambient afternoons if test window is cooler
        amb_p85_te = float(np.nanpercentile(test_inputs.ambient_c, 85.0))
        mask = afternoon & (test_inputs.ambient_c >= amb_p85_te)
        return mask, f"top_15pct_test_afternoon_ambient (>= {amb_p85_te:.2f} C)"

    # ETTm1 lacks ambient sensor: use upper-tail afternoon load shift
    tr_load = np.maximum.reduce([train_inputs.i_r_a, train_inputs.i_y_a, train_inputs.i_b_a])
    te_load = np.maximum.reduce([test_inputs.i_r_a, test_inputs.i_y_a, test_inputs.i_b_a])
    p90_tr = float(np.nanpercentile(tr_load, 90.0))
    mask = afternoon & (te_load >= p90_tr)
    if int(np.sum(mask)) >= 15:
        return mask, f"afternoon_high_load >= train_p90 ({p90_tr:.1f} A proxy)"
    p85_te = float(np.nanpercentile(te_load, 85.0))
    return te_load >= p85_te, f"top_15pct_test_load (>= {p85_te:.1f} A proxy)"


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
    pts = []
    denom_x = max(x_max - x_min, 1e-9)
    denom_y = max(y_max - y_min, 1e-9)
    for x, y in zip(xs, ys, strict=True):
        if not np.isfinite(y):
            continue
        px = x0 + ((float(x) - x_min) / denom_x) * w
        py = y0 + h - ((float(y) - y_min) / denom_y) * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def render_validation_svg(
    oil_true: np.ndarray,
    preds: dict[str, Any],
    summary: dict[str, Any],
) -> str:
    """Render standalone SVG showing masked test predictions + overall/shift RMSE comparison."""
    width, height = 980, 620
    pad_l, pad_r = 72, 36
    plot_w = width - pad_l - pad_r

    # Plot up to last 384 steps (~4 days) of held-out test set for crisp legibility
    win = min(len(oil_true), 384)
    sl = slice(len(oil_true) - win, len(oil_true))
    xs = np.arange(win, dtype=np.float64)
    yt = oil_true[sl]
    yh_hyb = preds["physics_plus_residual"].theta_o_hat_c[sl]
    ylo = preds["physics_plus_residual"].theta_o_lo_c[sl]
    yhi = preds["physics_plus_residual"].theta_o_hi_c[sl]
    yh_phy = preds["physics_only"].theta_o_hat_c[sl]
    yh_lgb = preds["lightgbm_only"].theta_o_hat_c[sl]

    all_vals = np.concatenate([yt[np.isfinite(yt)], ylo, yhi, yh_lgb])
    y_min = float(np.floor(np.min(all_vals) / 5.0) * 5.0)
    y_max = float(np.ceil(np.max(all_vals) / 5.0) * 5.0)

    p1_y, p1_h = 74, 240
    p2_y, p2_h = 376, 172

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
            "HOTSPOT (CausalTwin) — Phase 3 Zero-Sensor Thermal Twin Validation</text>"
        ),
        (
            f'<text x="{pad_l}" y="49" class="muted">'
            f"Dataset: {summary['dataset_id']} | Test-time oil &amp; winding sensors MASKED | "
            f"Shift slice: {summary['shift_slice_definition']}"
            "</text>"
        ),
        (
            f'<text x="{pad_l}" y="{p1_y - 10}" class="panel">'
            f"Held-Out Test Top-Oil Temperature (°C, last {win} steps) with "
            "90% Split-Conformal Band</text>"
        ),
    ]

    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        val = y_min + frac * (y_max - y_min)
        gy = p1_y + p1_h - frac * p1_h
        lines.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" y2="{gy:.1f}" class="grid" />'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" '
            f'class="muted mono">{val:.0f}</text>'
        )

    # Conformal shaded polygon for physics_plus_residual
    upper_pts = _polyline(xs, yhi, pad_l, p1_y, plot_w, p1_h, 0.0, float(win - 1), y_min, y_max)
    lower_pts = _polyline(
        xs[::-1], ylo[::-1], pad_l, p1_y, plot_w, p1_h, 0.0, float(win - 1), y_min, y_max
    )
    lines.append(f'<polygon fill="#dbeafe" opacity="0.65" points="{upper_pts} {lower_pts}" />')

    series = [
        ("True Masked Oil", yt, "#18181b", "2.1", ""),
        ("Physics + Residual", yh_hyb, "#2563eb", "2.0", ""),
        ("Physics Only", yh_phy, "#059669", "1.5", "5 3"),
        ("LightGBM Only", yh_lgb, "#d97706", "1.5", "3 3"),
    ]
    for _lbl, arr, col, sw, dash in series:
        pts = _polyline(xs, arr, pad_l, p1_y, plot_w, p1_h, 0.0, float(win - 1), y_min, y_max)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{da} points="{pts}" />'
        )

    lx = pad_l + 10
    for lbl, _arr, col, sw, dash in series:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<line x1="{lx}" y1="{p1_y + 13}" x2="{lx + 18}" y2="{p1_y + 13}" '
            f'stroke="{col}" stroke-width="{sw}"{da} />'
        )
        lines.append(f'<text x="{lx + 24}" y="{p1_y + 17}" class="muted">{lbl}</text>')
        lx += 145
    lines.append(
        f'<rect x="{pad_l}" y="{p1_y}" width="{plot_w}" height="{p1_h}" fill="none" class="axis" />'
    )

    # Panel 2: Grouped bar chart of Overall vs Shift RMSE across the 4 ablations
    lines.append(
        f'<text x="{pad_l}" y="{p2_y - 10}" class="panel">'
        "Ablation RMSE (°C): Overall Test (dark) vs Hot-Afternoon Shift Slice (coral)</text>"
    )
    models = ["persistence", "lightgbm_only", "physics_only", "physics_plus_residual"]
    abl = summary["ablations"]
    max_rmse = max(
        1.0,
        max(
            max(abl[m]["overall_oil"]["rmse_c"], abl[m]["shift_oil"]["rmse_c"])
            for m in models
            if np.isfinite(abl[m]["overall_oil"]["rmse_c"])
        ),
    )
    max_rmse = float(np.ceil(max_rmse * 1.15))

    for frac in [0.0, 0.5, 1.0]:
        gy = p2_y + p2_h - frac * p2_h
        lines.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" y2="{gy:.1f}" class="grid" />'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" '
            f'class="muted mono">{frac * max_rmse:.1f}</text>'
        )

    group_w = plot_w / len(models)
    bar_w = min(46.0, group_w * 0.28)
    for idx, m in enumerate(models):
        cx = pad_l + idx * group_w + group_w * 0.5
        r_ov = float(abl[m]["overall_oil"]["rmse_c"])
        r_sh = float(abl[m]["shift_oil"]["rmse_c"])
        h_ov = (r_ov / max_rmse) * p2_h
        h_sh = (r_sh / max_rmse) * p2_h

        x1 = cx - bar_w - 4
        x2 = cx + 4
        lines.append(
            f'<rect x="{x1:.1f}" y="{p2_y + p2_h - h_ov:.1f}" width="{bar_w:.1f}" '
            f'height="{h_ov:.1f}" fill="#18181b" rx="2" />'
        )
        lines.append(
            f'<text x="{x1 + bar_w / 2:.1f}" y="{p2_y + p2_h - h_ov - 4:.1f}" '
            f'text-anchor="middle" class="muted mono">{r_ov:.2f}</text>'
        )
        lines.append(
            f'<rect x="{x2:.1f}" y="{p2_y + p2_h - h_sh:.1f}" width="{bar_w:.1f}" '
            f'height="{h_sh:.1f}" fill="#dc2626" rx="2" />'
        )
        lines.append(
            f'<text x="{x2 + bar_w / 2:.1f}" y="{p2_y + p2_h - h_sh - 4:.1f}" '
            f'text-anchor="middle" class="muted mono">{r_sh:.2f}</text>'
        )
        lines.append(
            f'<text x="{cx:.1f}" y="{p2_y + p2_h + 18}" text-anchor="middle" '
            f'class="muted mono">{m}</text>'
        )

    lines.append(
        f'<rect x="{pad_l}" y="{p2_y}" width="{plot_w}" height="{p2_h}" fill="none" class="axis" />'
    )

    hyb = abl["physics_plus_residual"]["overall_oil"]
    footer = (
        f"MEASURED single-transformer Tier-A | git={summary['git_hash']} | "
        f"seed={summary['seed']} | hybrid RMSE={hyb['rmse_c']:.2f} C | "
        f"cov90={hyb['coverage']:.3f} | width={hyb['mean_width_c']:.2f} C"
    )
    lines.append(f'<text x="{pad_l}" y="{height - 16}" class="muted mono">{footer}</text>')
    lines.append("</svg>\n")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate Phase 3 Zero-Sensor Thermal Twin on Tier-A data"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--prefer", choices=["auto", "kaggle", "ettm1"], default="auto")
    parser.add_argument("--residual-kind", choices=["ridge", "lightgbm"], default="ridge")
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=Path("results/twin_validation.json"))
    parser.add_argument("--out-svg", type=Path, default=Path("results/twin_validation.svg"))
    args = parser.parse_args(argv)

    ds = load_tier_a_dataset(data_dir=args.data_dir, prefer=args.prefer)
    split = make_time_blocked_split(len(ds.meter_inputs), train_frac=0.60, cal_frac=0.20)

    tr_in = ds.meter_inputs.slice(split.train_slice.start, split.train_slice.stop)
    cal_in = ds.meter_inputs.slice(split.cal_slice.start, split.cal_slice.stop)
    te_in = ds.meter_inputs.slice(split.test_slice.start, split.test_slice.stop)

    tr_oil = ds.oil_temp_c[split.train_slice]
    cal_oil = ds.oil_temp_c[split.cal_slice]
    te_oil = ds.oil_temp_c[split.test_slice]

    tr_hot = ds.hotspot_temp_c[split.train_slice] if ds.hotspot_temp_c is not None else None
    cal_hot = ds.hotspot_temp_c[split.cal_slice] if ds.hotspot_temp_c is not None else None
    te_hot = ds.hotspot_temp_c[split.test_slice] if ds.hotspot_temp_c is not None else None

    shift_mask, shift_desc = _compute_shift_mask(
        tr_in, te_in, has_ambient_sensor=ds.has_ambient_sensor
    )

    # Fit all 4 ablations on the EXACT same time-blocked split
    m_pers = ZeroSensorPersistenceModel(alpha=args.alpha).fit(tr_oil, cal_oil)
    m_lgb = LightGBMOnlyThermalModel(alpha=args.alpha, seed=args.seed).fit(
        tr_in, tr_oil, cal_in, cal_oil, tr_hot, cal_hot
    )
    m_phys = ZeroSensorThermalTwin(residual_kind="none", alpha=args.alpha, seed=args.seed).fit(
        tr_in, tr_oil, cal_in, cal_oil, tr_hot, cal_hot
    )
    m_hyb = ZeroSensorThermalTwin(
        residual_kind=args.residual_kind, alpha=args.alpha, seed=args.seed
    ).fit(tr_in, tr_oil, cal_in, cal_oil, tr_hot, cal_hot)

    # Predict strictly on masked test MeterInputs (ZERO test temperature inputs).
    # Seed physics ODE initial oil at boundary from physics' own last cal prediction.
    cal_pred_phys = m_phys.predict(cal_in)
    cal_pred_hyb = m_hyb.predict(cal_in)

    preds = {
        "persistence": m_pers.predict(te_in),
        "lightgbm_only": m_lgb.predict(te_in),
        "physics_only": m_phys.predict(
            te_in, initial_oil_c=float(cal_pred_phys.physics_theta_o_c[-1])
        ),
        "physics_plus_residual": m_hyb.predict(
            te_in, initial_oil_c=float(cal_pred_hyb.physics_theta_o_c[-1])
        ),
    }

    # Evaluate rolling conformal recalibration option (daily 96-step audit cadence)
    rolling_pred = m_hyb.predict_with_rolling_recalibration(
        te_in,
        delayed_oil_audit_c=te_oil,
        recalibration_stride=96,
        initial_oil_c=float(cal_pred_hyb.physics_theta_o_c[-1]),
    )
    rolling_metrics = evaluate_interval_metrics(
        te_oil, rolling_pred.theta_o_hat_c, rolling_pred.theta_o_lo_c, rolling_pred.theta_o_hi_c
    )

    ablations_report: dict[str, Any] = {}
    for name, pred in preds.items():
        entry: dict[str, Any] = {
            "overall_oil": evaluate_interval_metrics(
                te_oil, pred.theta_o_hat_c, pred.theta_o_lo_c, pred.theta_o_hi_c
            ),
            "shift_oil": evaluate_interval_metrics(
                te_oil[shift_mask],
                pred.theta_o_hat_c[shift_mask],
                pred.theta_o_lo_c[shift_mask],
                pred.theta_o_hi_c[shift_mask],
            ),
            "hotspot_interval_source": pred.hotspot_interval_source,
        }
        if te_hot is not None:
            entry["overall_hotspot"] = evaluate_interval_metrics(
                te_hot, pred.theta_h_hat_c, pred.theta_h_lo_c, pred.theta_h_hi_c
            )
            entry["shift_hotspot"] = evaluate_interval_metrics(
                te_hot[shift_mask],
                pred.theta_h_hat_c[shift_mask],
                pred.theta_h_lo_c[shift_mask],
                pred.theta_h_hi_c[shift_mask],
            )
        ablations_report[name] = entry

    # Truth Rule 5: explicitly detect & report every metric/slice where physics does NOT win
    losses: list[dict[str, Any]] = []
    for metric_key in ("overall_oil", "shift_oil"):
        best_model = min(
            ablations_report.keys(),
            key=lambda m: ablations_report[m][metric_key]["rmse_c"],
        )
        for phys_model in ("physics_only", "physics_plus_residual"):
            if (
                ablations_report[phys_model][metric_key]["rmse_c"]
                > ablations_report[best_model][metric_key]["rmse_c"]
            ):
                losses.append(
                    {
                        "slice": metric_key,
                        "model": phys_model,
                        "rmse_c": ablations_report[phys_model][metric_key]["rmse_c"],
                        "beaten_by": best_model,
                        "winner_rmse_c": ablations_report[best_model][metric_key]["rmse_c"],
                    }
                )

    assert m_hyb.calibration_ is not None
    cal_p = m_hyb.calibration_.params
    summary: dict[str, Any] = {
        "provenance": "MEASURED",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_hash": _git_hash(),
        "seed": args.seed,
        "dataset_id": ds.dataset_id,
        "source_files": list(ds.source_files),
        "dataset_notes": list(ds.notes),
        "split": {
            "method": "contiguous_time_blocked",
            "n_total": split.n_total,
            "n_train": split.train_slice.stop - split.train_slice.start,
            "n_cal": split.cal_slice.stop - split.cal_slice.start,
            "n_test": split.test_slice.stop - split.test_slice.start,
        },
        "target_coverage": round(1.0 - args.alpha, 4),
        "residual_kind": args.residual_kind,
        "calibrated_physics_params": {
            "tau_o_min": float(cal_p.tau_o_min),
            "delta_theta_or_k": float(cal_p.delta_theta_or_k),
            "r_loss_ratio": float(cal_p.r_loss_ratio),
            "gamma_neutral": float(cal_p.gamma_neutral),
            "h_g_r_k": float(cal_p.h_g_r_k),
            "calibrated_h_g_r": m_hyb.calibration_.calibrated_h_g_r,
            "optimizer_converged": m_hyb.calibration_.converged,
            "train_oil_rmse_c": m_hyb.calibration_.train_oil_rmse_c,
        },
        "shift_slice_definition": shift_desc,
        "ablations": ablations_report,
        "rolling_conformal_recalibration_daily_audit": rolling_metrics,
        "ablations_where_physics_does_not_win": losses,
        "limitations": [
            "Validated on a single instrumented transformer; NO claim of fleet generalisation.",
            (
                "Fleet-level intervention and cost claims rely on the Phase 2 HiddenWorld "
                "simulator (SIMULATOR ASSUMPTION)."
            ),
            (
                "Exchangeability for split conformal intervals is approximate on autocorrelated, "
                "drifting time series."
            ),
            (
                "Zero-sensor meter+weather inputs cannot detect oil moisture, bad rewinding, "
                "or non-technical theft."
            ),
        ],
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    args.out_svg.write_text(render_validation_svg(te_oil, preds, summary), encoding="utf-8")

    print("=== PHASE 3 TIER-A THERMAL TWIN VALIDATION ===")
    print(f"Dataset: {ds.dataset_id} | Split: {summary['split']}")
    for name, rep in ablations_report.items():
        ov = rep["overall_oil"]
        sh = rep["shift_oil"]
        print(
            f"  {name:22s} | overall RMSE={ov['rmse_c']:6.2f} MAE={ov['mae_c']:5.2f} "
            f"cov={ov['coverage']:.3f} w={ov['mean_width_c']:5.2f} | "
            f"shift RMSE={sh['rmse_c']:6.2f} cov={sh['coverage']:.3f}"
        )
    print(f"Losses recorded: {len(losses)} | Saved: {args.out_json}, {args.out_svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
