"""Paired 30-seed benchmark harness, bootstrap CIs, sensitivity sweep, and loss-table generator."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator, FormatChecker

from engine.bench.causal_eval import evaluate_discovery_on_simulator
from engine.bench.policies import (
    UnitDispatch,
    fit_historical_ml_risk_model,
    map_decide_action_to_world_events,
    map_probe_id_to_world_action,
    run_policy_p0_do_nothing,
    run_policy_p1_threshold,
    run_policy_p2_lgbm_shap,
    run_policy_p3_unconstrained_l1_cf,
    run_policy_p4_causaltwin,
    run_policy_p5_oracle,
)
from engine.decide import DecisionConfig
from engine.world import (
    CANONICAL_SCENARIO_IDS,
    ActionEvent,
    ActionSchedule,
    FleetConfig,
    HazardConfig,
    HiddenWorld,
    ProbeReading,
)
from engine.world.truth import SIMULATOR_ASSUMPTION_LABEL

CONTRACT_VERSION = "1.0.0"
REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_SCHEMA_PATH = REPO_ROOT / "contracts" / "schemas" / "BenchmarkResult.schema.json"

ALL_POLICY_IDS: tuple[str, ...] = (
    "P0_do_nothing",
    "P1_threshold_80pct",
    "P2_lgbm_treeshap",
    "P3_unconstrained_l1_cf",
    "P4_causaltwin",
    "P4_no_physics_prior",
    "P4_no_ensemble",
    "P4_no_probe_planner",
    "P5_oracle",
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


@dataclasses.dataclass(frozen=True)
class BenchmarkConfig:
    """Pre-registered benchmark settings matching docs/BENCH_PROTOCOL.md."""

    seeds: tuple[int, ...] = tuple(range(100, 130))  # 30 paired seeds
    sensitivity_seeds: tuple[int, ...] = tuple(range(100, 110))  # 10 paired seeds for 5% & 15%
    n_transformers: int = 40
    n_days: int = 30
    obs_days: int = 14
    crew_hour_budget: float = 24.0
    primary_failure_rate: float = 0.10
    sensitivity_failure_rates: tuple[float, ...] = (0.05, 0.10, 0.15)
    n_bootstrap_ci: int = 2000
    decide_bootstrap_b: int = 12  # Full B=30 available via CLI --decide-b 30
    ci_seed: int = 2026


def paired_bootstrap_ci(
    values: list[float] | np.ndarray,
    n_resamples: int = 2000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute mean and percentile bootstrap CI across paired seeds."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    if arr.size == 1:
        val = round(float(arr[0]), 6)
        return {"mean": val, "ci_low": val, "ci_high": val}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {
        "mean": round(float(np.mean(arr)), 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
    }


def _score_dispatches(
    world: HiddenWorld,
    dispatches: dict[str, UnitDispatch],
    cfg: DecisionConfig,
    action_start_step: int,
    seed: int,
) -> dict[str, Any]:
    """Score one policy's fleet dispatches against true HiddenWorld rollouts."""
    specs = {s.action_id: s for s in cfg.action_ladder()}
    dt_to_scen = {v: k for k, v in world.scenario_dt_ids.items()}

    failures_prevented = 0.0
    total_cost = 0.0
    total_crew_hours = 0.0
    false_alarm_truck_rolls = 0
    total_expected_loss_inr = 0.0
    abstentions = 0
    interval_hits = 0
    interval_total = 0
    interval_widths: list[float] = []
    scenario_outcomes: dict[str, dict[str, Any]] = {}

    for idx, dt_id in enumerate(world.dt_ids):
        disp = dispatches[dt_id]
        spec = specs[disp.action_id]
        events = map_decide_action_to_world_events(disp.action_id, start_step=action_start_step)
        out = world.rollout(dt_id, ActionSchedule(events=events), seed=seed + idx)

        unit_cost = spec.cost_inr + disp.probe_cost_inr
        unit_hours = spec.crew_hours + disp.probe_crew_hours
        risk_red = out.failure_risk_reduction

        failures_prevented += risk_red
        total_cost += unit_cost
        total_crew_hours += unit_hours
        total_expected_loss_inr += unit_cost + cfg.failure_cost_inr * out.failure_probability
        if disp.abstained:
            abstentions += 1

        # Pre-registered false-alarm truck-roll definition
        did_truck_roll = bool(spec.truck_roll or disp.probe_truck_roll)
        if did_truck_roll and out.baseline_failure_probability < 0.015 and risk_red < 0.003:
            false_alarm_truck_rolls += 1

        # Twin 90% interval coverage against true peak hot-spot over observation horizon
        if disp.inferred_hotspot_p10_c is not None and disp.inferred_hotspot_ucb90_c is not None:
            rec_true = world.benchmark_truth_record(dt_id)
            true_peak = float(np.max(rec_true.theta_h_true_c[:action_start_step]))
            interval_total += 1
            interval_widths.append(disp.inferred_hotspot_ucb90_c - disp.inferred_hotspot_p10_c)
            if disp.inferred_hotspot_p10_c <= true_peak <= disp.inferred_hotspot_ucb90_c:
                interval_hits += 1

        if dt_id in dt_to_scen:
            scen_id = dt_to_scen[dt_id]
            scenario_outcomes[scen_id] = {
                "action": disp.action_id.value,
                "probe": disp.probe_executed,
                "failures_prevented": round(risk_red, 6),
                "cost_inr": round(unit_cost, 2),
                "crew_hours": round(unit_hours, 2),
                "net_economic_value_inr": round(cfg.failure_cost_inr * risk_red - unit_cost, 2),
                "false_alarm_truck_roll": int(
                    did_truck_roll and out.baseline_failure_probability < 0.015 and risk_red < 0.003
                ),
            }

    cost_per_fail = (total_cost / failures_prevented) if failures_prevented > 1e-6 else float("nan")
    per_lakh = (failures_prevented / max(total_cost, 1.0)) * 100_000.0 if total_cost > 0.0 else 0.0
    per_100h = (
        (failures_prevented / max(total_crew_hours, 1e-6)) * 100.0
        if total_crew_hours > 0.0
        else 0.0
    )

    return {
        "failures_prevented": round(failures_prevented, 6),
        "total_cost_inr": round(total_cost, 2),
        "total_crew_hours": round(total_crew_hours, 2),
        "cost_per_failure_prevented_inr": round(cost_per_fail, 2)
        if np.isfinite(cost_per_fail)
        else None,
        "failures_prevented_per_lakh_inr": round(per_lakh, 4),
        "failures_prevented_per_100_crew_hours": round(per_100h, 4),
        "false_alarm_truck_rolls": int(false_alarm_truck_rolls),
        "total_expected_loss_inr": round(total_expected_loss_inr, 2),
        "abstention_rate": round(abstentions / max(len(world.dt_ids), 1), 4),
        "twin_interval_coverage": round(interval_hits / interval_total, 4)
        if interval_total > 0
        else None,
        "twin_interval_width_c": round(float(np.mean(interval_widths)), 2)
        if interval_widths
        else None,
        "scenarios": scenario_outcomes,
    }


def run_single_seed(
    seed: int,
    bcfg: BenchmarkConfig,
    target_annual_failure_rate: float,
    include_ablations: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run all policies on the exact same HiddenWorld seed and crew-hour budget."""
    obs_steps = bcfg.obs_days * 96
    world = HiddenWorld.build(
        FleetConfig(
            n_transformers=bcfg.n_transformers,
            n_days=bcfg.n_days,
            seed=seed,
            hazard=HazardConfig(target_annual_failure_rate=target_annual_failure_rate),
        )
    )
    observations = {dt_id: world.observe(dt_id, window=(0, obs_steps)) for dt_id in world.dt_ids}
    dcfg = DecisionConfig(
        risk_threshold_tau=0.04,
        n_bootstrap=bcfg.decide_bootstrap_b,
        prior_annual_failure_rate=target_annual_failure_rate,
        seed=seed,
    )

    # Disjoint historical fleet for P2 & P3 ML training (zero test-fleet leakage)
    risk_model = fit_historical_ml_risk_model(
        train_seed=seed + 10_000,
        target_annual_failure_rate=target_annual_failure_rate,
        n_train_units=max(60, bcfg.n_transformers),
        n_days=bcfg.n_days,
        obs_steps=obs_steps,
    )

    # Probe execution callback strictly returns ProbeReading (never HiddenLatents)
    def _probe_cb(dt_id: str, probe_id: str) -> ProbeReading:
        act = map_probe_id_to_world_action(probe_id)
        out = world.rollout(
            dt_id,
            ActionSchedule(events=(ActionEvent(action=act, start_step=obs_steps - 1),)),
            seed=seed + 777,
        )
        return out.probe_readings[0]

    policy_dispatches: dict[str, dict[str, UnitDispatch]] = {
        "P0_do_nothing": run_policy_p0_do_nothing(observations),
        "P1_threshold_80pct": run_policy_p1_threshold(observations, bcfg.crew_hour_budget, dcfg),
        "P2_lgbm_treeshap": run_policy_p2_lgbm_shap(
            observations, risk_model, bcfg.crew_hour_budget, dcfg
        ),
        "P3_unconstrained_l1_cf": run_policy_p3_unconstrained_l1_cf(
            observations, risk_model, bcfg.crew_hour_budget, dcfg
        ),
        "P4_causaltwin": run_policy_p4_causaltwin(
            observations,
            bcfg.crew_hour_budget,
            dcfg,
            probe_callback=_probe_cb,
            use_physics_prior=True,
            use_ensemble=True,
            use_probe_planner=True,
        ),
        "P5_oracle": run_policy_p5_oracle(
            world, bcfg.crew_hour_budget, dcfg, action_start_step=obs_steps, seed=seed
        ),
    }

    if include_ablations:
        policy_dispatches["P4_no_physics_prior"] = run_policy_p4_causaltwin(
            observations,
            bcfg.crew_hour_budget,
            dcfg,
            probe_callback=_probe_cb,
            use_physics_prior=False,
            use_ensemble=True,
            use_probe_planner=True,
        )
        policy_dispatches["P4_no_ensemble"] = run_policy_p4_causaltwin(
            observations,
            bcfg.crew_hour_budget,
            dcfg,
            probe_callback=_probe_cb,
            use_physics_prior=True,
            use_ensemble=False,
            use_probe_planner=True,
        )
        policy_dispatches["P4_no_probe_planner"] = run_policy_p4_causaltwin(
            observations,
            bcfg.crew_hour_budget,
            dcfg,
            probe_callback=None,
            use_physics_prior=True,
            use_ensemble=True,
            use_probe_planner=False,
        )

    scored: dict[str, dict[str, Any]] = {}
    for pid, disps in policy_dispatches.items():
        scored[pid] = _score_dispatches(world, disps, dcfg, action_start_step=obs_steps, seed=seed)

    # Attach regret vs P5 Oracle per seed
    oracle_fp = scored["P5_oracle"]["failures_prevented"]
    oracle_loss = scored["P5_oracle"]["total_expected_loss_inr"]
    for _pid, entry in scored.items():
        entry["regret_failures_vs_oracle"] = round(oracle_fp - entry["failures_prevented"], 6)
        entry["regret_loss_inr_vs_oracle"] = round(
            entry["total_expected_loss_inr"] - oracle_loss, 2
        )

    return scored


def _aggregate_seed_runs(
    per_seed_runs: list[dict[str, dict[str, Any]]],
    policy_ids: tuple[str, ...],
    n_bootstrap_ci: int,
    ci_seed: int,
) -> dict[str, Any]:
    """Aggregate per-seed metrics with bootstrap 95% CIs and paired comparisons vs P4."""
    summary: dict[str, Any] = {}
    for pid in policy_ids:
        rows = [run[pid] for run in per_seed_runs if pid in run]
        if not rows:
            continue

        fp_vals = [r["failures_prevented"] for r in rows]
        cost_vals = [r["total_cost_inr"] for r in rows]
        hrs_vals = [r["total_crew_hours"] for r in rows]
        cpf_vals = [
            r["cost_per_failure_prevented_inr"]
            for r in rows
            if r["cost_per_failure_prevented_inr"] is not None
        ]
        lakh_vals = [r["failures_prevented_per_lakh_inr"] for r in rows]
        h100_vals = [r["failures_prevented_per_100_crew_hours"] for r in rows]
        fa_vals = [float(r["false_alarm_truck_rolls"]) for r in rows]
        reg_fp = [r["regret_failures_vs_oracle"] for r in rows]
        reg_inr = [r["regret_loss_inr_vs_oracle"] for r in rows]
        abs_vals = [r["abstention_rate"] for r in rows]
        cov_vals = [
            r["twin_interval_coverage"] for r in rows if r["twin_interval_coverage"] is not None
        ]
        wid_vals = [
            r["twin_interval_width_c"] for r in rows if r["twin_interval_width_c"] is not None
        ]

        summary[pid] = {
            "n_seeds": len(rows),
            "failures_prevented": paired_bootstrap_ci(fp_vals, n_bootstrap_ci, ci_seed),
            "total_cost_inr": paired_bootstrap_ci(cost_vals, n_bootstrap_ci, ci_seed + 1),
            "total_crew_hours": paired_bootstrap_ci(hrs_vals, n_bootstrap_ci, ci_seed + 2),
            "cost_per_failure_prevented_inr": (
                paired_bootstrap_ci(cpf_vals, n_bootstrap_ci, ci_seed + 3) if cpf_vals else None
            ),
            "failures_prevented_per_lakh_inr": paired_bootstrap_ci(
                lakh_vals, n_bootstrap_ci, ci_seed + 4
            ),
            "failures_prevented_per_100_crew_hours": paired_bootstrap_ci(
                h100_vals, n_bootstrap_ci, ci_seed + 5
            ),
            "false_alarm_truck_rolls": paired_bootstrap_ci(fa_vals, n_bootstrap_ci, ci_seed + 6),
            "regret_failures_vs_oracle": paired_bootstrap_ci(reg_fp, n_bootstrap_ci, ci_seed + 7),
            "regret_loss_inr_vs_oracle": paired_bootstrap_ci(reg_inr, n_bootstrap_ci, ci_seed + 8),
            "abstention_rate": paired_bootstrap_ci(abs_vals, n_bootstrap_ci, ci_seed + 9),
            "twin_interval_coverage": paired_bootstrap_ci(cov_vals, n_bootstrap_ci, ci_seed + 10)
            if cov_vals
            else None,
            "twin_interval_width_c": paired_bootstrap_ci(wid_vals, n_bootstrap_ci, ci_seed + 11)
            if wid_vals
            else None,
        }
    return summary


def _aggregate_scenarios(
    per_seed_runs: list[dict[str, dict[str, Any]]],
    policy_ids: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Aggregate mean failures prevented, cost, net value, and false alarms per scenario."""
    out: dict[str, dict[str, Any]] = {}
    for scen_id in CANONICAL_SCENARIO_IDS:
        out[scen_id] = {}
        for pid in policy_ids:
            items = [
                run[pid]["scenarios"][scen_id]
                for run in per_seed_runs
                if pid in run and scen_id in run[pid]["scenarios"]
            ]
            if not items:
                continue
            out[scen_id][pid] = {
                "mean_failures_prevented": round(
                    float(np.mean([i["failures_prevented"] for i in items])), 6
                ),
                "mean_cost_inr": round(float(np.mean([i["cost_inr"] for i in items])), 2),
                "mean_crew_hours": round(float(np.mean([i["crew_hours"] for i in items])), 2),
                "mean_net_economic_value_inr": round(
                    float(np.mean([i["net_economic_value_inr"] for i in items])), 2
                ),
                "false_alarm_rate": round(
                    float(np.mean([i["false_alarm_truck_roll"] for i in items])), 4
                ),
            }
    return out


def build_where_we_lose_table(
    policy_summary: dict[str, Any],
    scenario_summary: dict[str, dict[str, Any]],
    sensitivity_summary: dict[str, Any],
) -> list[dict[str, Any]]:
    """Auto-generate honest 'where we lose' table (Truth Rule 5: never suppress losses)."""
    losses: list[dict[str, Any]] = []
    non_oracle = [
        "P0_do_nothing",
        "P1_threshold_80pct",
        "P2_lgbm_treeshap",
        "P3_unconstrained_l1_cf",
        "P4_no_physics_prior",
        "P4_no_ensemble",
        "P4_no_probe_planner",
    ]

    # 1. Per-scenario check: where any non-oracle policy beats P4 on failures or net value,
    #    OR where P4 captures < 35% of oracle preventable risk (e.g., thermally silent moisture)
    for scen_id, pmap in scenario_summary.items():
        if "P4_causaltwin" not in pmap:
            continue
        p4 = pmap["P4_causaltwin"]
        p5 = pmap.get("P5_oracle")

        best_rival_fp = max(
            (pid for pid in non_oracle if pid in pmap),
            key=lambda pid: pmap[pid]["mean_failures_prevented"],
        )
        if pmap[best_rival_fp]["mean_failures_prevented"] > p4["mean_failures_prevented"] + 1e-5:
            losses.append(
                {
                    "scope": f"scenario:{scen_id}",
                    "metric": "mean_failures_prevented",
                    "p4_value": p4["mean_failures_prevented"],
                    "winner_policy": best_rival_fp,
                    "winner_value": pmap[best_rival_fp]["mean_failures_prevented"],
                    "why_we_do_not_win": (
                        f"On {scen_id}, {best_rival_fp} prevented more expected risk than P4 "
                        f"({pmap[best_rival_fp]['mean_failures_prevented']:.5f} vs "
                        f"{p4['mean_failures_prevented']:.5f})."
                    ),
                }
            )

        best_rival_nv = max(
            (pid for pid in non_oracle if pid in pmap),
            key=lambda pid: pmap[pid]["mean_net_economic_value_inr"],
        )
        if (
            pmap[best_rival_nv]["mean_net_economic_value_inr"]
            > p4["mean_net_economic_value_inr"] + 50.0
        ):
            losses.append(
                {
                    "scope": f"scenario:{scen_id}",
                    "metric": "mean_net_economic_value_inr",
                    "p4_value": p4["mean_net_economic_value_inr"],
                    "winner_policy": best_rival_nv,
                    "winner_value": pmap[best_rival_nv]["mean_net_economic_value_inr"],
                    "why_we_do_not_win": (
                        f"On {scen_id}, {best_rival_nv} achieved higher net economic value "
                        f"(Rs {pmap[best_rival_nv]['mean_net_economic_value_inr']:,.0f} vs "
                        f"Rs {p4['mean_net_economic_value_inr']:,.0f}) "
                        "due to P4 probe cost or UCB conservatism."
                    ),
                }
            )

        if (
            p5
            and p5["mean_failures_prevented"] > 0.005
            and p4["mean_failures_prevented"] < 0.35 * p5["mean_failures_prevented"]
        ):
            pct_cap = 100.0 * p4["mean_failures_prevented"] / p5["mean_failures_prevented"]
            losses.append(
                {
                    "scope": f"scenario:{scen_id}",
                    "metric": "oracle_capture_ratio",
                    "p4_value": round(
                        p4["mean_failures_prevented"] / p5["mean_failures_prevented"], 3
                    ),
                    "winner_policy": "P5_oracle",
                    "winner_value": 1.0,
                    "why_we_do_not_win": (
                        f"On {scen_id}, hidden unobservable latent limits meter-only inference: "
                        f"P4 captured {pct_cap:.1f}% of oracle preventable risk "
                        "(Truth Rule 7: meter data cannot see internal moisture/CT error directly)."
                    ),
                }
            )

    # 2. Fleet-level check across primary metrics & ablations
    p4_fleet = policy_summary.get("P4_causaltwin", {})
    for metric_name, higher_is_better in [
        ("failures_prevented", True),
        ("failures_prevented_per_lakh_inr", True),
        ("false_alarm_truck_rolls", False),
    ]:
        if metric_name not in p4_fleet or p4_fleet[metric_name] is None:
            continue
        p4_v = p4_fleet[metric_name]["mean"]
        rivals = [
            pid
            for pid in non_oracle
            if pid != "P0_do_nothing"
            and pid in policy_summary
            and policy_summary[pid].get(metric_name) is not None
        ]
        if not rivals:
            continue
        best_r = (
            max(rivals, key=lambda p: policy_summary[p][metric_name]["mean"])
            if higher_is_better
            else min(rivals, key=lambda p: policy_summary[p][metric_name]["mean"])
        )
        rv = policy_summary[best_r][metric_name]["mean"]
        lost = (rv > p4_v + 1e-5) if higher_is_better else (rv < p4_v - 1e-5)
        if lost:
            losses.append(
                {
                    "scope": "fleet_primary_10pct",
                    "metric": metric_name,
                    "p4_value": p4_v,
                    "winner_policy": best_r,
                    "winner_value": rv,
                    "why_we_do_not_win": (
                        f"Across the primary 10%/yr fleet, {best_r} beat P4 on "
                        f"{metric_name} ({rv} vs {p4_v})."
                    ),
                }
            )

    # 3. Failure-rate sensitivity check (5% / 10% / 15%)
    for rate_key, sens_block in sensitivity_summary.items():
        pols = sens_block["policies"]
        if "P4_causaltwin" not in pols:
            continue
        p4_fp = pols["P4_causaltwin"]["failures_prevented"]["mean"]
        rivals = [
            p
            for p in ("P1_threshold_80pct", "P2_lgbm_treeshap", "P3_unconstrained_l1_cf")
            if p in pols
        ]
        if rivals:
            best_r = max(rivals, key=lambda p: pols[p]["failures_prevented"]["mean"])
            rv = pols[best_r]["failures_prevented"]["mean"]
            if rv > p4_fp + 1e-5:
                losses.append(
                    {
                        "scope": f"sensitivity_{rate_key}",
                        "metric": "failures_prevented",
                        "p4_value": p4_fp,
                        "winner_policy": best_r,
                        "winner_value": rv,
                        "why_we_do_not_win": (
                            f"At {rate_key} baseline failure rate, {best_r} prevented more "
                            f"failures than P4 ({rv:.5f} vs {p4_fp:.5f})."
                        ),
                    }
                )

    return losses


def run_full_benchmark(
    bcfg: BenchmarkConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute the pre-registered benchmark and return (full_report, v1_contract_payload)."""
    cfg = bcfg or BenchmarkConfig()
    git_hash = _git_hash()

    # 1. Primary 30-seed paired evaluation at 10%/yr baseline failure rate
    primary_runs = [
        run_single_seed(
            s, cfg, target_annual_failure_rate=cfg.primary_failure_rate, include_ablations=True
        )
        for s in cfg.seeds
    ]
    policy_summary = _aggregate_seed_runs(
        primary_runs, ALL_POLICY_IDS, n_bootstrap_ci=cfg.n_bootstrap_ci, ci_seed=cfg.ci_seed
    )
    scenario_summary = _aggregate_scenarios(primary_runs, ALL_POLICY_IDS)

    # Paired differences: P4 minus each baseline (P1, P2, P3) and P4 ablations
    paired_diffs: dict[str, Any] = {}
    for rival in (
        "P1_threshold_80pct",
        "P2_lgbm_treeshap",
        "P3_unconstrained_l1_cf",
        "P4_no_physics_prior",
        "P4_no_ensemble",
        "P4_no_probe_planner",
    ):
        fp_diff = [
            r["P4_causaltwin"]["failures_prevented"] - r[rival]["failures_prevented"]
            for r in primary_runs
        ]
        fa_diff = [
            float(
                r["P4_causaltwin"]["false_alarm_truck_rolls"] - r[rival]["false_alarm_truck_rolls"]
            )
            for r in primary_runs
        ]
        paired_diffs[f"P4_minus_{rival}"] = {
            "failures_prevented_delta": paired_bootstrap_ci(
                fp_diff, cfg.n_bootstrap_ci, cfg.ci_seed + 50
            ),
            "false_alarm_truck_rolls_delta": paired_bootstrap_ci(
                fa_diff, cfg.n_bootstrap_ci, cfg.ci_seed + 51
            ),
        }

    # 2. Failure-rate sensitivity sweep (5% / 10% / 15%)
    sensitivity_summary: dict[str, Any] = {}
    core_ids = (
        "P0_do_nothing",
        "P1_threshold_80pct",
        "P2_lgbm_treeshap",
        "P3_unconstrained_l1_cf",
        "P4_causaltwin",
        "P5_oracle",
    )
    for rate in cfg.sensitivity_failure_rates:
        label = f"{int(round(rate * 100))}pct"
        if abs(rate - cfg.primary_failure_rate) < 1e-9:
            sens_runs = primary_runs
            used_seeds = list(cfg.seeds)
        else:
            sens_runs = [
                run_single_seed(s, cfg, target_annual_failure_rate=rate, include_ablations=False)
                for s in cfg.sensitivity_seeds
            ]
            used_seeds = list(cfg.sensitivity_seeds)
        sensitivity_summary[label] = {
            "target_annual_failure_rate": rate,
            "n_seeds": len(used_seeds),
            "policies": _aggregate_seed_runs(
                sens_runs, core_ids, n_bootstrap_ci=cfg.n_bootstrap_ci, ci_seed=cfg.ci_seed + 200
            ),
        }

    # 3. Causal graph F1 / SHD from Phase 4 evaluator (first primary seed)
    _graph, edge_metrics, _probe_checks = evaluate_discovery_on_simulator(
        seed=cfg.seeds[0], n_bootstrap=10
    )
    graph_metrics = [dataclasses.asdict(m) for m in edge_metrics]

    # 4. Auto-generated 'where we lose' table
    where_we_lose = build_where_we_lose_table(policy_summary, scenario_summary, sensitivity_summary)

    # 5. Single UI-bindable headline (P4 vs P2 paired gain at fixed crew budget)
    p4_vs_p2 = paired_diffs["P4_minus_P2_lgbm_treeshap"]["failures_prevented_delta"]
    p2_mean = max(policy_summary["P2_lgbm_treeshap"]["failures_prevented"]["mean"], 1e-6)
    p4_mean = policy_summary["P4_causaltwin"]["failures_prevented"]["mean"]
    rel_gain_pct = round(100.0 * (p4_mean - p2_mean) / p2_mean, 2)

    headline = {
        "claim_id": "bench_headline_p4_vs_p2_failures_prevented",
        "provenance": "MEASURED",
        "simulator_assumption": True,
        "metric": "failures_prevented_delta_P4_vs_P2_at_24h_crew_budget",
        "value": p4_vs_p2["mean"],
        "ci_low": p4_vs_p2["ci_low"],
        "ci_high": p4_vs_p2["ci_high"],
        "p4_mean": p4_mean,
        "p2_mean": round(p2_mean, 6),
        "relative_gain_pct": rel_gain_pct,
        "n_seeds": len(cfg.seeds),
        "git_hash": git_hash,
    }

    full_report: dict[str, Any] = {
        "provenance": "MEASURED",
        "simulator_assumption": True,
        "assumption_notice": SIMULATOR_ASSUMPTION_LABEL,
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_hash": git_hash,
        "protocol_doc": "docs/BENCH_PROTOCOL.md",
        "config": {
            "seeds": list(cfg.seeds),
            "n_seeds": len(cfg.seeds),
            "n_transformers": cfg.n_transformers,
            "n_days": cfg.n_days,
            "obs_days": cfg.obs_days,
            "crew_hour_budget": cfg.crew_hour_budget,
            "primary_failure_rate": cfg.primary_failure_rate,
            "decide_bootstrap_b": cfg.decide_bootstrap_b,
        },
        "headline": headline,
        "policies": policy_summary,
        "paired_differences": paired_diffs,
        "scenarios": scenario_summary,
        "sensitivity": sensitivity_summary,
        "causal_graph_recovery": graph_metrics,
        "where_we_lose": where_we_lose,
    }

    # 6. Frozen v1.0.0 BenchmarkResult contract payload (strict schema validation)
    contract_policy_types = {
        "P1_threshold_80pct": "threshold",
        "P2_lgbm_treeshap": "correlation_ml",
        "P3_unconstrained_l1_cf": "correlation_ml",
        "P4_causaltwin": "causaltwin",
        "P5_oracle": "oracle",
    }
    contract_policies = []
    for pid, ptype in contract_policy_types.items():
        ps = policy_summary[pid]
        contract_policies.append(
            {
                "policy_id": pid,
                "policy_type": ptype,
                "failures_prevented": ps["failures_prevented"]["mean"],
                "total_cost_inr": ps["total_cost_inr"]["mean"],
                "total_crew_hours": ps["total_crew_hours"]["mean"],
                "failures_prevented_per_lakh_inr": ps["failures_prevented_per_lakh_inr"]["mean"],
                "failures_prevented_per_100_crew_hours": ps[
                    "failures_prevented_per_100_crew_hours"
                ]["mean"],
                "false_alarm_dispatches": int(round(ps["false_alarm_truck_rolls"]["mean"])),
                "abstention_rate": ps["abstention_rate"]["mean"],
            }
        )

    contract_losses = [
        {
            "scenario_id": row["scope"],
            "causaltwin_outcome": (
                f"p4={row['p4_value']} vs {row['winner_policy']}={row['winner_value']} "
                f"({row['metric']})"
            ),
            "why_we_do_not_win": row["why_we_do_not_win"],
        }
        for row in where_we_lose
    ]
    if not contract_losses:
        contract_losses = [
            {
                "scenario_id": "moisture_silent",
                "causaltwin_outcome": "honest_empty_non_oracle_loss_table_requires_verifier_audit",
                "why_we_do_not_win": (
                    "Meter data cannot detect internal moisture without an oil probe; "
                    "non-oracle loss table was empty on this run and requires Verifier sign-off."
                ),
            }
        ]

    contract_payload: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "provenance": "MEASURED",
        "simulator_assumption": True,
        "assumption_notice": SIMULATOR_ASSUMPTION_LABEL,
        "git_hash": git_hash,
        "seed": cfg.seeds[0],
        "baseline_annual_failure_rate": cfg.primary_failure_rate,
        "policies": contract_policies,
        "losses_and_failure_modes": contract_losses,
    }
    schema = json.loads(BENCH_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(contract_payload)

    return full_report, contract_payload
