"""Uncertainty-aware action evaluation and risk-threshold / minimax-regret selection."""

from __future__ import annotations

import dataclasses

import numpy as np
from numpy.typing import NDArray

from engine.causal import Hypothesis, HypothesisPosterior
from engine.decide.actions import ActionSpec, DecideActionId, DecisionConfig
from engine.decide.effects import (
    DECIDE_ASSUMPTION_NOTICE,
    EnsembleDrawParams,
    build_hypothesis_bootstrap_ensemble,
    simulate_action_draw,
)
from engine.physics import ThermalParams
from engine.telemetry import traced
from engine.twin import MeterInputs, clean_meter_inputs_causal

HYPOTHESIS_ORDER: tuple[Hypothesis, ...] = (
    Hypothesis.H_NONE,
    Hypothesis.H_COOLING,
    Hypothesis.H_CT,
    Hypothesis.H_MOISTURE,
)


@dataclasses.dataclass(frozen=True)
class ActionEvaluation:
    """Uncertainty-quantified evaluation of one candidate action."""

    spec: ActionSpec
    peak_hotspot_mean_c: float
    peak_hotspot_ucb90_c: float
    risk_mean: float
    risk_p10: float
    risk_ucb90: float
    risk_reduction_mean: float
    risk_reduction_ci90: tuple[float, float]
    risk_by_hypothesis: dict[Hypothesis, float]
    expected_loss_by_hypothesis_inr: dict[Hypothesis, float]
    max_regret_inr: float
    qualifies_under_tau: bool
    rationale: str


@dataclasses.dataclass(frozen=True)
class ActionRecommendation:
    """Final per-transformer action recommendation and ranked ladder."""

    dt_id: str
    risk_threshold_tau: float
    recommended_action: DecideActionId
    selection_mode: str  # "cheapest_under_tau" | "minimax_regret_fallback"
    selection_reason: str
    evaluations: tuple[ActionEvaluation, ...]  # Sorted by rank (recommended first)
    posterior: HypothesisPosterior
    provenance: str = "SCENARIO"
    simulator_assumption: bool = True
    assumption_notice: str = DECIDE_ASSUMPTION_NOTICE


def _weighted_quantile(
    values: NDArray[np.float64],
    weights: NDArray[np.float64],
    q: float,
) -> float:
    """Exact weighted empirical quantile for mixture over (bootstrap b, hypothesis h)."""
    flat_v = values.ravel()
    flat_w = weights.ravel()
    order = np.argsort(flat_v)
    v_sorted = flat_v[order]
    w_sorted = flat_w[order]
    cum_w = np.cumsum(w_sorted) / max(float(np.sum(w_sorted)), 1e-12)
    idx = int(np.searchsorted(cum_w, q, side="left"))
    idx = min(max(idx, 0), len(v_sorted) - 1)
    return float(v_sorted[idx])


def _block_bootstrap_meter_inputs(
    clean_inputs: MeterInputs,
    block_steps: int,
    rng: np.random.Generator,
) -> MeterInputs:
    """Create one contiguous 4-6h block-bootstrapped MeterInputs trajectory."""
    n = len(clean_inputs)
    b_len = max(4, min(block_steps, n))
    max_start = max(1, n - b_len + 1)
    n_blocks = int(np.ceil(n / b_len))
    starts = rng.integers(0, max_start, size=n_blocks)
    idx = np.concatenate([np.arange(s, s + b_len, dtype=np.int64) for s in starts])[:n]
    return MeterInputs(
        timestamps_utc=clean_inputs.timestamps_utc.copy(),  # Preserve diurnal clock alignment
        i_r_a=clean_inputs.i_r_a[idx],
        i_y_a=clean_inputs.i_y_a[idx],
        i_b_a=clean_inputs.i_b_a[idx],
        i_n_a=clean_inputs.i_n_a[idx],
        ambient_c=clean_inputs.ambient_c[idx],
        rated_kva=clean_inputs.rated_kva,
        dt_min=clean_inputs.dt_min,
        rated_v_ll=clean_inputs.rated_v_ll,
    )


@traced("ladder")
def evaluate_action_ladder(
    dt_id: str,
    meter_inputs: MeterInputs,
    posterior: HypothesisPosterior,
    cfg: DecisionConfig | None = None,
    base_params: ThermalParams | None = None,
    residual_std_c: float = 2.0,
) -> ActionRecommendation:
    """Run B=30 block-bootstrap x hypothesis-posterior evaluation and select optimal action."""
    dcfg = cfg or DecisionConfig()
    clean = clean_meter_inputs_causal(meter_inputs)
    params = base_params or ThermalParams(rated_kva=clean.rated_kva, rated_v_ll=clean.rated_v_ll)

    sag_slope = posterior.diagnostics.get("apparent_sag_slope_v_per_pu")
    ensemble = build_hypothesis_bootstrap_ensemble(
        base_params=params,
        cfg=dcfg,
        apparent_sag_slope_v_per_pu=sag_slope,
        residual_std_c=residual_std_c,
    )

    # Pre-generate B block-bootstrapped meter slices (b=0 is original chronological trajectory)
    rng = np.random.default_rng(dcfg.seed + 101)
    block_steps = max(4, int(round((dcfg.block_hours * 60.0) / clean.dt_min)))
    boot_inputs: list[MeterInputs] = [clean]
    for _ in range(1, dcfg.n_bootstrap):
        boot_inputs.append(_block_bootstrap_meter_inputs(clean, block_steps=block_steps, rng=rng))

    # Hypothesis posterior weights normalized over HYPOTHESIS_ORDER
    h_weights = np.array(
        [max(0.0, float(posterior.posterior.get(h, 0.0))) for h in HYPOTHESIS_ORDER],
        dtype=np.float64,
    )
    h_weights = h_weights / max(float(h_weights.sum()), 1e-12)
    sample_weights = np.broadcast_to(
        h_weights[np.newaxis, :] / float(dcfg.n_bootstrap),
        (dcfg.n_bootstrap, len(HYPOTHESIS_ORDER)),
    )

    ladder = dcfg.action_ladder()
    hot_samples: dict[DecideActionId, NDArray[np.float64]] = {}
    risk_samples: dict[DecideActionId, NDArray[np.float64]] = {}

    for spec in ladder:
        hs = np.empty((dcfg.n_bootstrap, len(HYPOTHESIS_ORDER)), dtype=np.float64)
        rs = np.empty((dcfg.n_bootstrap, len(HYPOTHESIS_ORDER)), dtype=np.float64)
        for h_idx, hyp in enumerate(HYPOTHESIS_ORDER):
            draws: tuple[EnsembleDrawParams, ...] = ensemble[hyp]
            for b_idx in range(dcfg.n_bootstrap):
                pk, fp = simulate_action_draw(
                    clean_inputs=boot_inputs[b_idx],
                    draw=draws[b_idx],
                    hypothesis=hyp,
                    action_id=spec.action_id,
                    cfg=dcfg,
                )
                hs[b_idx, h_idx] = pk
                rs[b_idx, h_idx] = fp
        hot_samples[spec.action_id] = hs
        risk_samples[spec.action_id] = rs

    base_risks = risk_samples[DecideActionId.NO_ACTION]
    window_days = max(len(clean) * clean.dt_min / 1440.0, 1.0 / 24.0)
    horizon_days = dcfg.planning_horizon_years * 365.0
    temp_days = min(horizon_days, max(window_days, dcfg.temporary_action_days))
    temporary_actions = {
        DecideActionId.PARTIAL_CURTAILMENT,
        DecideActionId.FEEDER_LOAD_TRANSFER,
    }

    # Expected lifecycle loss per (action, hypothesis):
    #   L(a, h) = cost(a) + C_fail * E[risk_horizon(a | h)]
    # Tier-0 switching/curtailment provides temporary relief (`temp_days`) before
    # baseline hazard resumes; Tier-1/2 physical fixes persist across `horizon_days`.
    base_cum_h = -np.log(np.clip(1.0 - base_risks, 1e-9, 1.0))
    loss_matrix: dict[DecideActionId, dict[Hypothesis, float]] = {}
    for spec in ladder:
        loss_matrix[spec.action_id] = {}
        act_cum_h = -np.log(np.clip(1.0 - risk_samples[spec.action_id], 1e-9, 1.0))
        if spec.action_id in temporary_actions:
            hor_cum_h = act_cum_h * (temp_days / window_days) + base_cum_h * (
                (horizon_days - temp_days) / window_days
            )
        else:
            hor_cum_h = act_cum_h * (horizon_days / window_days)
        hor_risk = 1.0 - np.exp(-hor_cum_h)
        for h_idx, hyp in enumerate(HYPOTHESIS_ORDER):
            e_risk_h = float(np.mean(hor_risk[:, h_idx]))
            loss_matrix[spec.action_id][hyp] = spec.cost_inr + dcfg.failure_cost_inr * e_risk_h

    # Regret across plausible hypotheses (P(h) >= plausible_hypothesis_min_prob, or all if none)
    plausible_hyps = [
        h
        for h in HYPOTHESIS_ORDER
        if posterior.posterior.get(h, 0.0) >= dcfg.plausible_hypothesis_min_prob
    ] or list(HYPOTHESIS_ORDER)

    min_loss_by_h = {
        h: min(loss_matrix[spec.action_id][h] for spec in ladder) for h in HYPOTHESIS_ORDER
    }

    evals: list[ActionEvaluation] = []
    for spec in ladder:
        hs = hot_samples[spec.action_id]
        rs = risk_samples[spec.action_id]
        red = base_risks - rs

        hot_mean = float(np.sum(hs * sample_weights))
        hot_ucb = _weighted_quantile(hs, sample_weights, dcfg.ucb_quantile)
        risk_mean = float(np.sum(rs * sample_weights))
        risk_p10 = _weighted_quantile(rs, sample_weights, 1.0 - dcfg.ucb_quantile)
        risk_ucb = _weighted_quantile(rs, sample_weights, dcfg.ucb_quantile)
        red_mean = float(np.sum(red * sample_weights))
        red_lo = _weighted_quantile(red, sample_weights, 0.05)
        red_hi = _weighted_quantile(red, sample_weights, 0.95)

        risk_by_h = {
            h: round(float(np.mean(rs[:, idx])), 6) for idx, h in enumerate(HYPOTHESIS_ORDER)
        }
        max_regret = max(loss_matrix[spec.action_id][h] - min_loss_by_h[h] for h in plausible_hyps)
        qualifies = bool(risk_ucb <= dcfg.risk_threshold_tau)

        rationale = (
            f"{spec.label}. Expected risk {risk_mean:.2%} (90% UCB {risk_ucb:.2%}, "
            f"peak hot-spot 90% UCB {hot_ucb:.1f} C) at SCENARIO cost Rs {spec.cost_inr:,.0f}."
        )
        evals.append(
            ActionEvaluation(
                spec=spec,
                peak_hotspot_mean_c=round(hot_mean, 2),
                peak_hotspot_ucb90_c=round(hot_ucb, 2),
                risk_mean=round(risk_mean, 6),
                risk_p10=round(risk_p10, 6),
                risk_ucb90=round(risk_ucb, 6),
                risk_reduction_mean=round(red_mean, 6),
                risk_reduction_ci90=(round(red_lo, 6), round(red_hi, 6)),
                risk_by_hypothesis=risk_by_h,
                expected_loss_by_hypothesis_inr={
                    h: round(v, 2) for h, v in loss_matrix[spec.action_id].items()
                },
                max_regret_inr=round(max_regret, 2),
                qualifies_under_tau=qualifies,
                rationale=rationale,
            )
        )

    qualifying = [e for e in evals if e.qualifies_under_tau]
    if qualifying:
        # Cheapest action with risk UCB <= tau; tie-break by crew-hours, reversibility, risk
        qualifying.sort(
            key=lambda e: (e.spec.cost_inr, e.spec.crew_hours, not e.spec.reversible, e.risk_mean)
        )
        winner = qualifying[0]
        mode = "cheapest_under_tau"
        reason = (
            f"Selected cheapest qualifying action ({winner.spec.action_id.value}, "
            f"SCENARIO cost Rs {winner.spec.cost_inr:,.0f}, {winner.spec.crew_hours:.1f} crew-h) "
            f"keeping 90% risk UCB ({winner.risk_ucb90:.2%}) <= "
            f"tau ({dcfg.risk_threshold_tau:.2%})."
        )
    else:
        # Fallback to minimax regret across plausible hypotheses; tie-break by crew-hours, cost
        ranked_regret = sorted(
            evals,
            key=lambda e: (e.max_regret_inr, e.spec.crew_hours, e.spec.cost_inr),
        )
        winner = ranked_regret[0]
        mode = "minimax_regret_fallback"
        reason = (
            f"No action achieved 90% risk UCB <= tau ({dcfg.risk_threshold_tau:.2%}); "
            f"fell back to minimax regret across plausible hypotheses "
            f"{[h.value for h in plausible_hyps]} -> selected {winner.spec.action_id.value} "
            f"(max regret Rs {winner.max_regret_inr:,.0f}, {winner.spec.crew_hours:.1f} crew-h)."
        )

    # Order ladder with winner first, then qualifying cheapest, then remaining by risk_ucb90
    rest = [e for e in evals if e.spec.action_id is not winner.spec.action_id]
    rest.sort(key=lambda e: (not e.qualifies_under_tau, e.spec.cost_inr, e.risk_ucb90))
    ordered = (winner, *rest)

    return ActionRecommendation(
        dt_id=dt_id,
        risk_threshold_tau=dcfg.risk_threshold_tau,
        recommended_action=winner.spec.action_id,
        selection_mode=mode,
        selection_reason=reason,
        evaluations=ordered,
        posterior=posterior,
    )
