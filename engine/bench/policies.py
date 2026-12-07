"""Benchmark policies P0-P5 and P4 ablations on identical data, actions, and crew budget.

Hard truth isolation:
    - P0, P1, P2, P3, P4, and P4 ablations consume ONLY ObservedWindow (plus paid
      ProbeReading callbacks for P4 when probes are budgeted).
    - ONLY P5 (Oracle) inspects true world rollouts across all candidate actions.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np
import shap
from lightgbm import LGBMRegressor
from numpy.typing import NDArray

from engine.causal import DiagnosticEvidence, infer_hypothesis_posterior
from engine.decide import (
    ActionEvaluation,
    ActionRecommendation,
    DecideActionId,
    DecisionConfig,
    allocate_fleet_greedy,
    evaluate_action_ladder,
    plan_diagnostic_probe,
)
from engine.physics import rated_lv_current_amps
from engine.twin import MeterInputs, clean_meter_inputs_causal
from engine.world import (
    ActionEvent,
    ActionSchedule,
    ActionType,
    FleetConfig,
    HazardConfig,
    HiddenWorld,
    ObservedWindow,
    ProbeReading,
)

# Observable feature names for P2 (LightGBM + TreeSHAP) and P3 (unconstrained L1 CF)
ML_FEATURE_NAMES: tuple[str, ...] = (
    "peak_pu_p99",
    "mean_pu",
    "imbalance_ratio",
    "neutral_pu_p95",
    "ambient_p95",
    "night_ambient_p90",
    "voltage_sag_slope",
    "install_year",
    "load_x_ambient",
)

# Pre-registered best reasonable mapping from top positive TreeSHAP feature -> physical lever
SHAP_FEATURE_TO_ACTION: dict[str, DecideActionId] = {
    "imbalance_ratio": DecideActionId.PHASE_REBALANCE,
    "neutral_pu_p95": DecideActionId.PHASE_REBALANCE,
    "peak_pu_p99": DecideActionId.FEEDER_LOAD_TRANSFER,
    "mean_pu": DecideActionId.FEEDER_LOAD_TRANSFER,
    "load_x_ambient": DecideActionId.FEEDER_LOAD_TRANSFER,
    "ambient_p95": DecideActionId.PARTIAL_CURTAILMENT,
    "night_ambient_p90": DecideActionId.PARTIAL_CURTAILMENT,
    "voltage_sag_slope": DecideActionId.TERMINATION_FUSE_FIX,
    "install_year": DecideActionId.TERMINATION_FUSE_FIX,
}


@dataclasses.dataclass(frozen=True)
class UnitDispatch:
    """One policy decision for a single transformer (action + optional executed probe)."""

    dt_id: str
    action_id: DecideActionId
    probe_executed: str | None = None
    probe_cost_inr: float = 0.0
    probe_crew_hours: float = 0.0
    probe_truck_roll: bool = False
    inferred_hotspot_p10_c: float | None = None
    inferred_hotspot_mean_c: float | None = None
    inferred_hotspot_ucb90_c: float | None = None
    abstained: bool = False
    reason: str = ""


def map_decide_action_to_world_events(
    action_id: DecideActionId,
    start_step: int,
) -> tuple[ActionEvent, ...]:
    """Map Phase 5 DecideActionId onto HiddenWorld counterfactual ActionEvent(s)."""
    if action_id is DecideActionId.NO_ACTION:
        return ()
    if action_id is DecideActionId.PARTIAL_CURTAILMENT:
        return (ActionEvent(ActionType.EMERGENCY_DERATE, start_step=start_step, magnitude=0.67),)
    if action_id is DecideActionId.FEEDER_LOAD_TRANSFER:
        return (ActionEvent(ActionType.LOAD_TRANSFER, start_step=start_step, magnitude=1.0),)
    if action_id is DecideActionId.PHASE_REBALANCE:
        return (ActionEvent(ActionType.PHASE_REBALANCE, start_step=start_step, magnitude=1.0),)
    if action_id is DecideActionId.TERMINATION_FUSE_FIX:
        return (ActionEvent(ActionType.COOLING_SERVICE, start_step=start_step, magnitude=0.55),)
    if action_id is DecideActionId.OIL_FILTRATION_DRYING:
        return (ActionEvent(ActionType.COOLING_SERVICE, start_step=start_step, magnitude=0.90),)
    if action_id is DecideActionId.TRANSFORMER_SWAP:
        return (
            ActionEvent(ActionType.COOLING_SERVICE, start_step=start_step, magnitude=1.0),
            ActionEvent(ActionType.LOAD_TRANSFER, start_step=start_step, magnitude=1.0),
        )
    raise ValueError(f"Unsupported action_id: {action_id}")


def map_probe_id_to_world_action(probe_id: str) -> ActionType:
    """Map Phase 5 discrete probe ID onto HiddenWorld diagnostic probe action."""
    mapping = {
        "probe_curtailment_step": ActionType.PROBE_CT_CLAMP,
        "probe_ir_scan": ActionType.PROBE_IR_THERMOGRAPHY,
        "probe_oil_bdv": ActionType.PROBE_OIL_MOISTURE,
    }
    if probe_id not in mapping:
        raise ValueError(f"Unknown probe_id: {probe_id!r}")
    return mapping[probe_id]


def obs_to_meter_inputs(obs: ObservedWindow) -> MeterInputs:
    """Convert utility ObservedWindow into zero-sensor MeterInputs."""
    return MeterInputs(
        timestamps_utc=obs.timestamps_utc,
        i_r_a=obs.i_r_a,
        i_y_a=obs.i_y_a,
        i_b_a=obs.i_b_a,
        i_n_a=obs.i_n_a,
        ambient_c=obs.ambient_c,
        rated_kva=obs.rated_kva,
        dt_min=obs.dt_min,
        rated_v_ll=obs.rated_v_ll,
    )


def extract_observable_ml_features(obs: ObservedWindow) -> NDArray[np.float64]:
    """Compute strictly observable summary features for P2 (LightGBM+SHAP) & P3 (L1 CF)."""
    meter = clean_meter_inputs_causal(obs_to_meter_inputs(obs))
    i_rated = float(rated_lv_current_amps(meter.rated_kva, meter.rated_v_ll))

    ir = meter.i_r_a
    iy = meter.i_y_a
    ib = meter.i_b_a
    inut = meter.i_n_a
    max_i = np.maximum.reduce([ir, iy, ib])
    mean_i = np.maximum((ir + iy + ib) / 3.0, 1e-3)

    peak_pu_p99 = float(np.percentile(max_i / i_rated, 99.0))
    mean_pu = float(np.mean(mean_i / i_rated))
    imbalance_ratio = float(np.median(max_i / mean_i))
    neutral_pu_p95 = float(np.percentile(inut / i_rated, 95.0))
    ambient_p95 = float(np.percentile(meter.ambient_c, 95.0))

    secs = meter.timestamps_utc.astype("datetime64[s]").astype(np.int64)
    hours = (secs % 86_400) / 3600.0
    night_mask = (hours < 6.0) | (hours >= 22.0)
    night_amb_p90 = (
        float(np.percentile(meter.ambient_c[night_mask], 90.0))
        if np.any(night_mask)
        else ambient_p95 - 5.0
    )

    # Observable voltage-sag slope d(-V)/dK_obs
    k_all = np.concatenate([obs.i_r_a, obs.i_y_a, obs.i_b_a]) / i_rated
    v_all = np.concatenate([obs.v_r_v, obs.v_y_v, obs.v_b_v])
    fin = np.isfinite(k_all) & np.isfinite(v_all)
    if int(np.sum(fin)) >= 30 and float(np.var(k_all[fin])) > 1e-4:
        sag_slope = float(np.cov(k_all[fin], -v_all[fin], ddof=0)[0, 1] / np.var(k_all[fin]))
    else:
        sag_slope = 14.0

    return np.array(
        [
            peak_pu_p99,
            mean_pu,
            imbalance_ratio,
            neutral_pu_p95,
            ambient_p95,
            night_amb_p90,
            sag_slope,
            float(obs.install_year),
            peak_pu_p99 * ambient_p95,
        ],
        dtype=np.float64,
    )


def _spec_map(cfg: DecisionConfig) -> dict[DecideActionId, Any]:
    return {s.action_id: s for s in cfg.action_ladder()}


# ---------------------------------------------------------------------------
# P0: Do Nothing
# ---------------------------------------------------------------------------
def run_policy_p0_do_nothing(
    observations: dict[str, ObservedWindow],
) -> dict[str, UnitDispatch]:
    return {
        dt_id: UnitDispatch(dt_id=dt_id, action_id=DecideActionId.NO_ACTION, reason="P0 baseline")
        for dt_id in observations
    }


# ---------------------------------------------------------------------------
# P1: Threshold Alerts (act when load > 80%)
# ---------------------------------------------------------------------------
def run_policy_p1_threshold(
    observations: dict[str, ObservedWindow],
    crew_hour_budget: float,
    cfg: DecisionConfig,
    load_threshold_pu: float = 0.80,
) -> dict[str, UnitDispatch]:
    """Act whenever 99th-pct observed load > 80%, prioritizing highest peak loading."""
    specs = _spec_map(cfg)
    candidates: list[tuple[float, str, DecideActionId]] = []

    for dt_id, obs in observations.items():
        feats = extract_observable_ml_features(obs)
        peak_pu = float(feats[0])
        imb = float(feats[2])
        if peak_pu > load_threshold_pu:
            # Reasonable threshold-rule dispatch: rebalance if unbalanced, else load transfer
            act = (
                DecideActionId.PHASE_REBALANCE
                if imb > 1.15
                else DecideActionId.FEEDER_LOAD_TRANSFER
            )
            candidates.append((peak_pu, dt_id, act))

    candidates.sort(key=lambda x: (-x[0], x[1]))
    dispatches: dict[str, UnitDispatch] = {
        dt_id: UnitDispatch(
            dt_id=dt_id, action_id=DecideActionId.NO_ACTION, reason="below 80% threshold"
        )
        for dt_id in observations
    }
    used_hours = 0.0
    for peak_pu, dt_id, act in candidates:
        hrs = specs[act].crew_hours
        if used_hours + hrs <= crew_hour_budget + 1e-9:
            used_hours += hrs
            dispatches[dt_id] = UnitDispatch(
                dt_id=dt_id,
                action_id=act,
                reason=f"P1 threshold alert: peak_pu={peak_pu:.2f} > {load_threshold_pu:.2f}",
            )
    return dispatches


# ---------------------------------------------------------------------------
# Shared Historical Risk Model for P2 (LightGBM+TreeSHAP) & P3 (Unconstrained L1 CF)
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class HistoricalRiskModel:
    """LightGBM risk model trained on a disjoint historical fleet (zero test leakage)."""

    model: LGBMRegressor
    feat_mean: NDArray[np.float64]
    feat_std: NDArray[np.float64]
    risk_threshold: float


def fit_historical_ml_risk_model(
    train_seed: int,
    target_annual_failure_rate: float = 0.10,
    n_train_units: int = 80,
    n_days: int = 30,
    obs_steps: int = 14 * 96,
) -> HistoricalRiskModel:
    """Train LightGBM on a disjoint historical fleet's observable meter data -> realized risk."""
    hist_world = HiddenWorld.build(
        FleetConfig(
            n_transformers=n_train_units,
            n_days=n_days,
            seed=train_seed,
            hazard=HazardConfig(target_annual_failure_rate=target_annual_failure_rate),
        )
    )
    x_rows = []
    y_rows = []
    for dt_id in hist_world.dt_ids:
        obs = hist_world.observe(dt_id, window=(0, obs_steps))
        x_rows.append(extract_observable_ml_features(obs))
        # Realistic DISCOM historical training label: observed historical failure risk / rate
        y_rows.append(hist_world.benchmark_truth_record(dt_id).cum_failure_prob)

    x_mat = np.vstack(x_rows)
    y_vec = np.asarray(y_rows, dtype=np.float64)

    model = LGBMRegressor(
        n_estimators=80,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=8,
        reg_lambda=1.0,
        random_state=train_seed,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    model.fit(x_mat, y_vec)
    feat_mean = np.mean(x_mat, axis=0)
    feat_std = np.maximum(np.std(x_mat, axis=0), 1e-6)
    risk_thresh = float(np.quantile(y_vec, 0.55))
    return HistoricalRiskModel(
        model=model,
        feat_mean=feat_mean,
        feat_std=feat_std,
        risk_threshold=risk_thresh,
    )


# ---------------------------------------------------------------------------
# P2: LightGBM + TreeSHAP (best reasonable feature-to-lever mapping)
# ---------------------------------------------------------------------------
def run_policy_p2_lgbm_shap(
    observations: dict[str, ObservedWindow],
    risk_model: HistoricalRiskModel,
    crew_hour_budget: float,
    cfg: DecisionConfig,
) -> dict[str, UnitDispatch]:
    """Predict risk via LightGBM, map top positive TreeSHAP driver to nearest real lever."""
    specs = _spec_map(cfg)
    dt_ids = list(observations.keys())
    x_mat = np.vstack([extract_observable_ml_features(observations[d]) for d in dt_ids])
    preds = np.clip(np.asarray(risk_model.model.predict(x_mat), dtype=np.float64), 0.0, 1.0)

    explainer = shap.TreeExplainer(risk_model.model)
    raw_shap = np.asarray(explainer.shap_values(x_mat), dtype=np.float64)
    if raw_shap.ndim == 3:
        raw_shap = raw_shap[:, :, 0]

    candidates: list[tuple[float, str, DecideActionId, str]] = []
    for idx, dt_id in enumerate(dt_ids):
        pred_r = float(preds[idx])
        if pred_r <= risk_model.risk_threshold * 0.65:
            continue
        sv = raw_shap[idx]
        top_feat_idx = int(np.argmax(sv))
        top_feat = ML_FEATURE_NAMES[top_feat_idx]
        mapped_action = SHAP_FEATURE_TO_ACTION[top_feat]
        hrs = max(specs[mapped_action].crew_hours, 0.5)
        score = pred_r / hrs
        candidates.append((score, dt_id, mapped_action, top_feat))

    candidates.sort(key=lambda x: (-x[0], x[1]))
    dispatches: dict[str, UnitDispatch] = {
        dt_id: UnitDispatch(
            dt_id=dt_id, action_id=DecideActionId.NO_ACTION, reason="P2 low predicted risk"
        )
        for dt_id in dt_ids
    }
    used_hours = 0.0
    for _score, dt_id, act, top_feat in candidates:
        hrs = specs[act].crew_hours
        if used_hours + hrs <= crew_hour_budget + 1e-9:
            used_hours += hrs
            dispatches[dt_id] = UnitDispatch(
                dt_id=dt_id,
                action_id=act,
                reason=f"P2 TreeSHAP top driver={top_feat} -> {act.value}",
            )
    return dispatches


# ---------------------------------------------------------------------------
# P3: Unconstrained Counterfactual (minimal L1 feature change, no physics)
# ---------------------------------------------------------------------------
def run_policy_p3_unconstrained_l1_cf(
    observations: dict[str, ObservedWindow],
    risk_model: HistoricalRiskModel,
    crew_hour_budget: float,
    cfg: DecisionConfig,
) -> dict[str, UnitDispatch]:
    """Minimal L1 single-feature counterfactual search on LightGBM without physics constraints.

    Because search is unconstrained, it freely tests perturbing non-actionable variables
    (ambient_p95, night_ambient_p90, install_year). Whatever feature requires the smallest
    standardized L1 delta to drop risk below threshold is selected and projected onto the
    action ladder.
    """
    specs = _spec_map(cfg)
    dt_ids = list(observations.keys())
    x_mat = np.vstack([extract_observable_ml_features(observations[d]) for d in dt_ids])
    preds = np.clip(np.asarray(risk_model.model.predict(x_mat), dtype=np.float64), 0.0, 1.0)
    target_risk = risk_model.risk_threshold * 0.65

    # Grid of standardized L1 step sizes tested across features (no physics/mutability mask)
    deltas_z = (-0.25, -0.5, -1.0, -1.5, -2.0, -3.0, 0.5, 1.0, 2.0)

    candidates: list[tuple[float, str, DecideActionId, str]] = []
    for idx, dt_id in enumerate(dt_ids):
        pred_r = float(preds[idx])
        if pred_r <= target_risk:
            continue

        x0 = x_mat[idx]
        best_l1 = float("inf")
        best_feat = "peak_pu_p99"
        best_drop = 0.0

        # Evaluate all candidate 1-feature perturbations in a single fast batch call
        batch_rows = []
        meta = []
        for f_idx, f_name in enumerate(ML_FEATURE_NAMES):
            for dz in deltas_z:
                cand = x0.copy()
                cand[f_idx] = x0[f_idx] + dz * risk_model.feat_std[f_idx]
                batch_rows.append(cand)
                meta.append((abs(dz), f_name))
        batch_preds = np.asarray(risk_model.model.predict(np.vstack(batch_rows)), dtype=np.float64)

        for (l1_cost, f_name), bp in zip(meta, batch_preds, strict=True):
            drop = pred_r - float(bp)
            if bp <= target_risk and l1_cost < best_l1:
                best_l1 = l1_cost
                best_feat = f_name
                best_drop = drop
        if best_l1 == float("inf"):
            # Pick largest risk drop per L1 unit if threshold wasn't crossed by a single feature
            scores = [
                (pred_r - float(bp)) / max(l1_c, 0.1)
                for (l1_c, _fn), bp in zip(meta, batch_preds, strict=True)
            ]
            best_i = int(np.argmax(scores))
            best_feat = meta[best_i][1]
            best_drop = max(0.0, pred_r - float(batch_preds[best_i]))

        # Project unconstrained L1 counterfactual feature onto executable action
        if best_feat in ("ambient_p95", "night_ambient_p90"):
            # Unactionable weather change projected naively to peak curtailment
            act = DecideActionId.PARTIAL_CURTAILMENT
        elif best_feat == "install_year":
            # Unactionable age change projected naively to transformer swap / service
            act = DecideActionId.TERMINATION_FUSE_FIX
        else:
            act = SHAP_FEATURE_TO_ACTION[best_feat]

        hrs = max(specs[act].crew_hours, 0.5)
        candidates.append((max(best_drop, pred_r * 0.25) / hrs, dt_id, act, best_feat))

    candidates.sort(key=lambda x: (-x[0], x[1]))
    dispatches: dict[str, UnitDispatch] = {
        dt_id: UnitDispatch(
            dt_id=dt_id, action_id=DecideActionId.NO_ACTION, reason="P3 below risk cutoff"
        )
        for dt_id in dt_ids
    }
    used_hours = 0.0
    for _score, dt_id, act, cf_feat in candidates:
        hrs = specs[act].crew_hours
        if used_hours + hrs <= crew_hour_budget + 1e-9:
            used_hours += hrs
            dispatches[dt_id] = UnitDispatch(
                dt_id=dt_id,
                action_id=act,
                reason=f"P3 minimal-L1 CF perturbed {cf_feat} -> {act.value}",
            )
    return dispatches


# ---------------------------------------------------------------------------
# P4: Hotspot / CausalTwin (+ 3 Pre-Registered Ablations)
# ---------------------------------------------------------------------------
def _evaluate_no_physics_ablation_recommendation(
    dt_id: str,
    obs: ObservedWindow,
    cfg: DecisionConfig,
) -> ActionRecommendation:
    """P4_no_physics_prior ablation: empirical thermal proxy (no ODE inertia tau_o)."""
    meter = clean_meter_inputs_causal(obs_to_meter_inputs(obs))
    ev = DiagnosticEvidence(
        install_year=obs.install_year,
        rated_kva=obs.rated_kva,
        i_r_a=obs.i_r_a,
        i_y_a=obs.i_y_a,
        i_b_a=obs.i_b_a,
        v_r_v=obs.v_r_v,
        v_y_v=obs.v_y_v,
        v_b_v=obs.v_b_v,
        rated_v_ll=obs.rated_v_ll,
    )
    post = infer_hypothesis_posterior(ev)

    # Without thermal inertia physics (tau_o -> 1 min instantaneous steady-state proxy),
    # short benign spikes look dangerously hot and ambient inertia is lost
    from engine.physics import ThermalParams

    no_inertia_params = ThermalParams(
        rated_kva=meter.rated_kva,
        rated_v_ll=meter.rated_v_ll,
        tau_o_min=1.0,  # Removes thermal inertia physics prior!
        tau_w_min=1.0,
        delta_theta_or_k=55.0,
        h_g_r_k=23.0,
    )
    return evaluate_action_ladder(
        dt_id=dt_id,
        meter_inputs=meter,
        posterior=post,
        cfg=dataclasses.replace(cfg, n_bootstrap=10),
        base_params=no_inertia_params,
    )


def run_policy_p4_causaltwin(
    observations: dict[str, ObservedWindow],
    crew_hour_budget: float,
    cfg: DecisionConfig,
    probe_callback: Callable[[str, str], ProbeReading] | None = None,
    use_physics_prior: bool = True,
    use_ensemble: bool = True,
    use_probe_planner: bool = True,
) -> dict[str, UnitDispatch]:
    """Run Hotspot / CausalTwin (or one of its 3 pre-registered ablations) within crew budget."""
    n_boot = cfg.n_bootstrap if use_ensemble else 1
    eff_cfg = dataclasses.replace(cfg, n_bootstrap=n_boot)

    recs: list[ActionRecommendation] = []
    probe_meta: dict[str, tuple[str, float, float, bool]] = {}
    abstained_map: dict[str, bool] = {}
    remaining_budget = crew_hour_budget

    # Pass 1: infer posterior & evaluate ladder; optionally run top VOI probes within budget cap
    provisional: list[
        tuple[float, str, ObservedWindow, DiagnosticEvidence, ActionRecommendation, Any]
    ] = []
    for dt_id, obs in observations.items():
        meter = obs_to_meter_inputs(obs)
        ev = DiagnosticEvidence(
            install_year=obs.install_year,
            rated_kva=obs.rated_kva,
            i_r_a=obs.i_r_a,
            i_y_a=obs.i_y_a,
            i_b_a=obs.i_b_a,
            v_r_v=obs.v_r_v,
            v_y_v=obs.v_y_v,
            v_b_v=obs.v_b_v,
            rated_v_ll=obs.rated_v_ll,
        )
        if use_physics_prior:
            post = infer_hypothesis_posterior(ev)
            rec = evaluate_action_ladder(
                dt_id=dt_id, meter_inputs=meter, posterior=post, cfg=eff_cfg
            )
        else:
            rec = _evaluate_no_physics_ablation_recommendation(dt_id, obs, eff_cfg)

        plan = plan_diagnostic_probe(rec, cfg=eff_cfg) if use_probe_planner else None
        net_voi = (
            plan.selected_probe.net_voi_inr
            if (plan and plan.propose_probe and plan.selected_probe)
            else -1.0
        )
        provisional.append((net_voi, dt_id, obs, ev, rec, plan))

    # Execute highest net-VOI probes first (reserve at least 65% of crew budget for interventions)
    probe_budget_cap = crew_hour_budget * 0.35
    probe_hours_spent = 0.0
    provisional.sort(key=lambda x: (-x[0], x[1]))

    final_rec_by_dt: dict[str, ActionRecommendation] = {}
    for net_voi, dt_id, obs, ev, rec, plan in provisional:
        abstained_map[dt_id] = bool(plan is not None and plan.propose_probe)
        if (
            use_probe_planner
            and probe_callback is not None
            and plan is not None
            and plan.propose_probe
            and plan.selected_probe is not None
            and net_voi > 0.0
        ):
            pspec = plan.selected_probe.spec
            if probe_hours_spent + pspec.crew_hours <= probe_budget_cap + 1e-9:
                reading = probe_callback(dt_id, pspec.probe_id)
                probe_hours_spent += pspec.crew_hours
                remaining_budget = max(0.0, remaining_budget - pspec.crew_hours)
                probe_meta[dt_id] = (
                    pspec.probe_id,
                    pspec.cost_inr,
                    pspec.crew_hours,
                    pspec.truck_roll,
                )

                # Update posterior with real probe reading and re-evaluate action ladder
                if pspec.probe_id == "probe_oil_bdv":
                    ev_upd = dataclasses.replace(ev, probe_moisture_pct=reading.measured_value)
                elif pspec.probe_id == "probe_curtailment_step":
                    ev_upd = dataclasses.replace(ev, probe_ct_ratio=reading.measured_value)
                else:
                    no_ev = next(
                        e for e in rec.evaluations if e.spec.action_id is DecideActionId.NO_ACTION
                    )
                    ir_res = reading.measured_value - (no_ev.peak_hotspot_mean_c - 18.0)
                    ev_upd = dataclasses.replace(ev, probe_ir_residual_c=ir_res)

                post_upd = infer_hypothesis_posterior(ev_upd)
                rec = evaluate_action_ladder(
                    dt_id=dt_id,
                    meter_inputs=obs_to_meter_inputs(obs),
                    posterior=post_upd,
                    cfg=eff_cfg,
                )
        final_rec_by_dt[dt_id] = rec
        recs.append(rec)

    # Pass 2: allocate remaining crew-hour budget via greedy net economic value per crew-hour
    alloc = allocate_fleet_greedy(
        recs,
        crew_hour_budget=remaining_budget,
        objective="net_value_per_hour",
        failure_cost_inr=eff_cfg.failure_cost_inr,
    )
    chosen_action_by_dt = {a.dt_id: a.action_id for a in alloc.assignments}

    dispatches: dict[str, UnitDispatch] = {}
    for dt_id in observations:
        rec = final_rec_by_dt[dt_id]
        no_act_ev = next(e for e in rec.evaluations if e.spec.action_id is DecideActionId.NO_ACTION)
        act = chosen_action_by_dt.get(dt_id, DecideActionId.NO_ACTION)
        p_id, p_cost, p_hrs, p_truck = probe_meta.get(dt_id, (None, 0.0, 0.0, False))

        # Approximate symmetric 90% hot-spot interval around mean using UCB90 half-width
        half_w = max(2.5, no_act_ev.peak_hotspot_ucb90_c - no_act_ev.peak_hotspot_mean_c)
        dispatches[dt_id] = UnitDispatch(
            dt_id=dt_id,
            action_id=act,
            probe_executed=p_id,
            probe_cost_inr=p_cost,
            probe_crew_hours=p_hrs,
            probe_truck_roll=p_truck,
            inferred_hotspot_p10_c=round(no_act_ev.peak_hotspot_mean_c - half_w, 2),
            inferred_hotspot_mean_c=round(no_act_ev.peak_hotspot_mean_c, 2),
            inferred_hotspot_ucb90_c=round(no_act_ev.peak_hotspot_ucb90_c, 2),
            abstained=abstained_map.get(dt_id, False),
            reason=f"P4 ({rec.selection_mode}) -> {act.value}",
        )
    return dispatches


# ---------------------------------------------------------------------------
# P5: Oracle (uses sim truth; unreachable upper bound)
# ---------------------------------------------------------------------------
def run_policy_p5_oracle(
    world: HiddenWorld,
    crew_hour_budget: float,
    cfg: DecisionConfig,
    action_start_step: int,
    seed: int,
) -> dict[str, UnitDispatch]:
    """Oracle upper bound: scores every candidate action via true world.rollout() and allocates."""
    specs = cfg.action_ladder()
    pseudo_recs: list[ActionRecommendation] = []
    from engine.causal import EpistemicStatus, Hypothesis, HypothesisPosterior

    dummy_post = HypothesisPosterior(
        status=EpistemicStatus.IDENTIFIED,
        posterior={
            Hypothesis.H_NONE: 1.0,
            Hypothesis.H_COOLING: 0.0,
            Hypothesis.H_CT: 0.0,
            Hypothesis.H_MOISTURE: 0.0,
        },
        map_hypothesis=Hypothesis.H_NONE,
        unseparable_pairs=(),
        recommended_probe=None,
        probe_cost_inr=None,
        diagnostics={},
        explanation="oracle",
    )

    for idx, dt_id in enumerate(world.dt_ids):
        evals: list[ActionEvaluation] = []
        for spec in specs:
            events = map_decide_action_to_world_events(spec.action_id, start_step=action_start_step)
            out = world.rollout(dt_id, ActionSchedule(events=events), seed=seed + idx)
            evals.append(
                ActionEvaluation(
                    spec=spec,
                    peak_hotspot_mean_c=out.peak_hotspot_c,
                    peak_hotspot_ucb90_c=out.peak_hotspot_c,
                    risk_mean=out.failure_probability,
                    risk_p10=out.failure_probability,
                    risk_ucb90=out.failure_probability,
                    risk_reduction_mean=out.failure_risk_reduction,
                    risk_reduction_ci90=(out.failure_risk_reduction, out.failure_risk_reduction),
                    risk_by_hypothesis={Hypothesis.H_NONE: out.failure_probability},
                    expected_loss_by_hypothesis_inr={
                        Hypothesis.H_NONE: spec.cost_inr
                        + cfg.failure_cost_inr * out.failure_probability
                    },
                    max_regret_inr=0.0,
                    qualifies_under_tau=True,
                    rationale="oracle true rollout",
                )
            )
        pseudo_recs.append(
            ActionRecommendation(
                dt_id=dt_id,
                risk_threshold_tau=cfg.risk_threshold_tau,
                recommended_action=DecideActionId.NO_ACTION,
                selection_mode="oracle",
                selection_reason="true rollout",
                evaluations=tuple(evals),
                posterior=dummy_post,
            )
        )

    alloc = allocate_fleet_greedy(
        pseudo_recs,
        crew_hour_budget=crew_hour_budget,
        objective="failures_per_hour",
    )
    chosen = {a.dt_id: a.action_id for a in alloc.assignments}
    return {
        dt_id: UnitDispatch(
            dt_id=dt_id,
            action_id=chosen.get(dt_id, DecideActionId.NO_ACTION),
            reason="P5 oracle optimal allocation",
        )
        for dt_id in world.dt_ids
    }
